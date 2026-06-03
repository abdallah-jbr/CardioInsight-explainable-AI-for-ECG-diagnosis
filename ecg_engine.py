import logging
import os
import tempfile
import warnings

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from scipy.signal import find_peaks

from Metadata_Processor import MetadataAPIProcessor
from Signal_Processor import SignalAPIProcessor

log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# 1. CUSTOM KERAS COMPONENTS
# ══════════════════════════════════════════════════════════════════════════════

def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0.3):
    """
    Transformer Encoder Block.
    Implements Self-Attention to capture long-range temporal dependencies
    and contextual relationships across the ECG signal sequence.
    """
    x = keras.layers.LayerNormalization(epsilon=1e-6)(inputs)
    x = keras.layers.MultiHeadAttention(
        key_dim=head_size, num_heads=num_heads, dropout=dropout
    )(x, x)
    x   = keras.layers.Dropout(dropout)(x)
    res = x + inputs  # Skip Connection

    x = keras.layers.LayerNormalization(epsilon=1e-6)(res)
    x = keras.layers.Conv1D(filters=ff_dim, kernel_size=1, activation="relu")(x)
    x = keras.layers.Dropout(dropout)(x)
    x = keras.layers.Conv1D(filters=inputs.shape[-1], kernel_size=1)(x)
    return x + res  # Skip Connection


def se_block(inputs, ratio=16):
    """
    Squeeze-and-Excitation (SE) Block.
    Dynamically recalibrates channel-wise feature responses by modelling
    interdependencies between channels to enhance important features.
    """
    filters = inputs.shape[-1]
    se = keras.layers.GlobalAveragePooling1D()(inputs)
    se = keras.layers.Dense(filters // ratio, activation="relu")(se)
    se = keras.layers.Dense(filters, activation="sigmoid")(se)
    se = keras.layers.Reshape((1, filters))(se)
    return keras.layers.multiply([inputs, se])


def focal_loss_v3(y_true, y_pred_logits, gamma=2.0, alpha=0.25):
    """
    Focal Loss with Label Smoothing.
    Addresses class imbalance by down-weighting well-classified examples
    and focusing on hard, misclassified medical cases (e.g., MI, HYP).
    """
    y_true = tf.cast(y_true, tf.float32)
    y_true = y_true * (1.0 - 0.1) + 0.5 * 0.1

    bce    = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=y_pred_logits)
    y_pred = tf.nn.sigmoid(y_pred_logits)
    p_t    = (y_true * y_pred) + ((1 - y_true) * (1 - y_pred))
    loss   = alpha * tf.pow((1 - p_t), gamma) * bce
    return tf.reduce_mean(loss)


CUSTOM_OBJECTS = {
    "focal_loss_v3":       focal_loss_v3,
    "se_block":            se_block,
    "transformer_encoder": transformer_encoder,
}


# ══════════════════════════════════════════════════════════════════════════════
# 2. MODEL LOADER & INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

TARGET_NAMES = ["NORM", "MI", "STTC", "CD", "HYP"]


def load_ecg_model(checkpoint_path) -> keras.Model:
    """
    Load the trained hybrid ECG model from a .keras checkpoint.

    Parameters
    ----------
    checkpoint_path : str or Path — full path to the .keras file

    Returns
    -------
    keras.Model
    """
    model = keras.models.load_model(
        str(checkpoint_path),
        custom_objects=CUSTOM_OBJECTS,
        safe_mode=False,
    )
    log.info("Model loaded from %s", checkpoint_path)
    return model


def get_prediction_integrated(model, meta_sample, signal_sample):
   
    thresholds_dict = {'NORM': 0.61, 'MI': 0.49, 'STTC': 0.44, 'CD': 0.35, 'HYP': 0.42}
    labels_list = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
    
    logits = model.predict([meta_sample, signal_sample], verbose=0)
    probabilities = tf.nn.sigmoid(logits).numpy()[0]
    
    detected_indices_raw = [i for i, p in enumerate(probabilities) if p >= thresholds_dict[labels_list[i]]]
    raw_detected_labels = [labels_list[i] for i in detected_indices_raw]
    
    has_pathology = any(lbl != 'NORM' for lbl in raw_detected_labels)
    
    final_detected_indices = []
    if has_pathology and 'NORM' in raw_detected_labels:
        final_detected_indices = [i for i in detected_indices_raw if labels_list[i] != 'NORM']
    else:
        final_detected_indices = detected_indices_raw

    predictions_for_web = []
    for i, label in enumerate(labels_list):
        prob = float(probabilities[i])
        is_positive = i in final_detected_indices
        predictions_for_web.append((label, prob, is_positive))

    if not final_detected_indices:
        best_idx = np.argmax(probabilities)
    else:
        detected_confidences = [probabilities[i] for i in final_detected_indices]
        best_idx = final_detected_indices[np.argmax(detected_confidences)]
    
    xai_focus_label = labels_list[best_idx]
    xai_focus_conf = probabilities[best_idx] * 100

    return predictions_for_web, best_idx, xai_focus_label, xai_focus_conf



# ══════════════════════════════════════════════════════════════════════════════
# 4. WFDB SIGNAL LOADING
# ══════════════════════════════════════════════════════════════════════════════
sig_proc = SignalAPIProcessor() 
meta_proc = MetadataAPIProcessor()

def get_signal_from_files(hea_bytes, hea_name, dat_bytes, dat_name, tmp_dir):
    import wfdb
    hea_path = os.path.join(tmp_dir, hea_name)
    dat_path = os.path.join(tmp_dir, dat_name)
    
    with open(hea_path, "wb") as f: f.write(hea_bytes)
    with open(dat_path, "wb") as f: f.write(dat_bytes)
    
    record_path = hea_path.replace(".hea", "")
    record = wfdb.rdrecord(record_path)
    return record.p_signal 

def full_diagnostic_pipeline(hea_bytes, hea_name, dat_bytes, dat_name, tmp_dir, age, sex, height, weight):
    
    raw_signal = get_signal_from_files(hea_bytes, hea_name, dat_bytes, dat_name, tmp_dir)
    
    final_signal = sig_proc.process_for_api(raw_signal)
    
    final_meta = meta_proc.process_metadata_for_api(age, sex, height, weight)
    
    return final_signal, final_meta



# ══════════════════════════════════════════════════════════════════════════════
# 5. HEART RATE & RHYTHM ESTIMATION
# ══════════════════════════════════════════════════════════════════════════════

def estimate_heart_rate(signal: np.ndarray, fs: float) -> int:
    """
    Estimate heart rate (bpm) from lead-0 R-peak detection.
    Uses prominence filtering to reduce false positives on noisy signals.
    Falls back to 70 bpm with a logged warning if peaks are insufficient.
    """
    lead0 = signal[:, 0]
    peaks, _ = find_peaks(lead0, distance=int(fs * 0.5), prominence=0.3)
    if len(peaks) > 1:
        rr_intervals = np.diff(peaks) / fs
        return int(60 / np.mean(rr_intervals))
    warnings.warn(
        "Insufficient R-peaks detected for heart rate estimation; defaulting to 70 bpm.",
        RuntimeWarning,
        stacklevel=2,
    )
    log.warning("Insufficient R-peaks detected; HR defaulting to 70 bpm.")
    return 70


def estimate_rhythm_regularity(signal: np.ndarray, fs: float) -> tuple[str, str]:
    """
    Estimate heart rhythm type and regularity from R-peaks.

    Returns
    -------
    (heart_rhythm: str, rhythm_regularity: str)
    """
    lead0 = signal[:, 0]
    peaks, _ = find_peaks(lead0, distance=int(fs * 0.5), prominence=0.3)

    if len(peaks) < 3:
        return "Undetermined", "Undetermined"

    rr      = np.diff(peaks) / fs
    mean_rr = np.mean(rr)
    std_rr  = np.std(rr)
    cv      = std_rr / mean_rr
    hr      = 60 / mean_rr

    # Regularity classification
    if cv < 0.05:
        regularity = "Regular"
    elif cv < 0.15:
        regularity = "Mostly Regular"
    else:
        regularity = "Irregular"

    # Rhythm type classification
    if hr < 60:
        rhythm = "Sinus Bradycardia"
    elif hr <= 100:
        rhythm = "Normal Sinus Rhythm"
    elif hr <= 150:
        rhythm = "Sinus Tachycardia"
    else:
        rhythm = "Tachycardia"

    # Override if highly irregular — likely AF
    if cv > 0.20:
        rhythm = "Possible Atrial Fibrillation"

    return rhythm, regularity


# ══════════════════════════════════════════════════════════════════════════════
# 6. VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════

_STANDARD_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF",
                   "V1", "V2", "V3", "V4", "V5", "V6"]


def plot_ecg_signal(signal: np.ndarray, fs: float = 500,
                    n_leads: int | None = None, duration_s: float = 10.0):
    """
    ECG-paper-style waveform plot.
    Renders ALL available leads by default (up to 12).
    Figure is tall — caller wraps it in a fixed-height scrollable container.

    Parameters
    ----------
    signal     : (T, n_channels) float array
    fs         : sampling frequency in Hz
    n_leads    : number of leads to plot (None = all)
    duration_s : seconds of signal to display
    """
    total_leads = signal.shape[1]
    n_leads     = total_leads if n_leads is None else min(n_leads, total_leads)
    n_samples   = min(signal.shape[0], int(fs * duration_s))
    t = np.linspace(0, n_samples / fs, n_samples)

    fig, axes = plt.subplots(n_leads, 1,
                             figsize=(14, 2.0 * n_leads),
                             facecolor="#fefcf0")
    if n_leads == 1:
        axes = [axes]

    for ax, i in zip(axes, range(n_leads)):
        ax.set_facecolor("#fefcf0")
        ax.yaxis.set_minor_locator(plt.MultipleLocator(0.1))
        ax.xaxis.set_minor_locator(plt.MultipleLocator(0.04))
        ax.grid(which="minor", color="#f4b8b8", linewidth=0.4, alpha=0.7)
        ax.grid(which="major", color="#e88888", linewidth=0.7, alpha=0.5)
        ax.set_xticks(np.arange(0, n_samples / fs + 0.2, 0.2))
        ax.set_yticks(np.arange(-2, 2.5, 0.5))
        ax.plot(t, signal[:n_samples, i], color="#1a1a2e", linewidth=0.9)
        ax.set_xlim(0, n_samples / fs)
        ax.set_ylim(-1.8, 1.8)
        lead_label = _STANDARD_LEADS[i] if i < len(_STANDARD_LEADS) else f"L{i+1}"
        ax.set_ylabel(lead_label, fontsize=8, color="#1d4ed8", fontweight="600")
        ax.tick_params(labelsize=7, colors="#888")
        for spine in ax.spines.values():
            spine.set_visible(False)

    plt.tight_layout(pad=0.4)
    return fig




from gpt_report import generate_ecg_report