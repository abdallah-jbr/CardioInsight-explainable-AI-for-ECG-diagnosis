import logging

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

LEAD_NAMES  = ["I", "II", "III", "aVR", "aVL", "aVF",
                "V1", "V2", "V3", "V4", "V5", "V6"]
CLASS_NAMES = {0: "NORM", 1: "MI", 2: "STTC", 3: "CD", 4: "HYP"}


# ── Helper: dynamically find the Grad-CAM layer ───────────────────────────────

def _find_gradcam_layer(model, preferred: str = "layer_normalization_1") -> str:
    """
    Return the name of the layer to use for Grad-CAM.
    Tries `preferred` first; falls back to the last LayerNormalization found.
    Raises ValueError if neither is available.
    """
    layer_names = {l.name for l in model.layers}
    if preferred in layer_names:
        return preferred
    for layer in reversed(model.layers):
        if "layer_normalization" in layer.name:
            log.warning(
                "Preferred Grad-CAM layer '%s' not found; falling back to '%s'.",
                preferred, layer.name,
            )
            return layer.name
    raise ValueError(
        "No suitable LayerNormalization layer found for Grad-CAM. "
        "Check model architecture."
    )


# ── Helper: focus class selection ─────────────────────────────────────────────

def get_focus_class(predictions: list) -> int:
    """
    Return the class index to focus XAI on.
    Prefers the highest-confidence positive prediction.
    Falls back to the highest overall probability if nothing is positive.
    """
    positives = [(i, prob) for i, (_, prob, is_pos) in enumerate(predictions) if is_pos]
    if positives:
        return max(positives, key=lambda x: x[1])[0]
    return max(range(len(predictions)), key=lambda i: predictions[i][1])


# ══════════════════════════════════════════════════════════════════════════════
# 1. GRAD-CAM
# ══════════════════════════════════════════════════════════════════════════════

def compute_gradcam(model, metadata_arr, signal_arr, class_index):
    """
    Compute Grad-CAM heatmap resized to signal length.

    Returns
    -------
    cam_resized    : np.ndarray (T,) — normalised activation map [0, 1]
    final_heatmaps : list of 12 np.ndarray (T,) — per-lead combined maps
    """
    layer_name = _find_gradcam_layer(model)
    grad_model = tf.keras.models.Model(
        inputs  = model.inputs,
        outputs = [model.get_layer(layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        last_conv_output, preds = grad_model([metadata_arr, signal_arr])
        class_output = preds[:, class_index]

    grads   = tape.gradient(class_output, last_conv_output)
    weights = tf.reduce_mean(grads, axis=(0, 1))
    cam     = tf.reduce_sum(tf.multiply(weights, last_conv_output[0]), axis=-1)
    cam     = tf.maximum(cam, 0)
    cam     = cam / (tf.reduce_max(cam) + 1e-10)

    input_length = signal_arr.shape[1]
    cam_resized  = np.interp(
        np.linspace(0, 1, input_length),
        np.linspace(0, 1, len(cam)),
        cam.numpy(),
    )

    final_heatmaps = []
    for i in range(12):
        lead_sig = np.abs(signal_arr[0, :, i])
        lead_sig = (lead_sig - lead_sig.min()) / (lead_sig.max() - lead_sig.min() + 1e-10)
        combined = cam_resized * (lead_sig * 0.5 + 0.5)
        final_heatmaps.append(combined)

    return cam_resized, final_heatmaps


def plot_gradcam(signal_raw, signal_arr, metadata_arr, model,
                 predictions, class_index=None):
    """
    Plot Grad-CAM heatmap overlaid on raw ECG signal for all 12 leads.

    Returns
    -------
    matplotlib Figure
    """
    if class_index is None:
        class_index = get_focus_class(predictions)

    class_label       = CLASS_NAMES.get(class_index, f"Class {class_index}")
    _, final_heatmaps = compute_gradcam(model, metadata_arr, signal_arr, class_index)

    T = signal_raw.shape[0]
    fig, axes = plt.subplots(12, 1, figsize=(18, 25), sharex=True, facecolor="#fff")
    fig.suptitle(f"Grad-CAM — Focus: {class_label}", fontsize=16,
                 fontweight="600", color="#1e3a8a", y=0.995)

    for i in range(12):
        ax      = axes[i]
        sig_raw = signal_raw[:, i]
        heatmap = final_heatmaps[i]

        if len(heatmap) != T:
            heatmap = np.interp(
                np.linspace(0, 1, T),
                np.linspace(0, 1, len(heatmap)),
                heatmap,
            )

        extent = [0, T, sig_raw.min(), sig_raw.max()]
        ax.plot(sig_raw, color="#1a1a2e", linewidth=0.9, zorder=2)
        ax.imshow(
            heatmap[np.newaxis, :], cmap="jet", aspect="auto",
            extent=extent, alpha=0.45, zorder=1,
        )
        ax.set_ylabel(LEAD_NAMES[i], rotation=0, labelpad=25,
                      fontweight="bold", fontsize=8, color="#1d4ed8")
        ax.tick_params(labelsize=7)
        ax.set_facecolor("#fff")
        for spine in ax.spines.values():
            spine.set_visible(False)

    plt.tight_layout(pad=0.4)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# 2. SALIENCY MAPS
# ══════════════════════════════════════════════════════════════════════════════

def compute_saliency(model, metadata_arr, signal_arr, class_index) -> np.ndarray:
    """
    Compute absolute saliency map.

    Returns
    -------
    saliency : np.ndarray (T, 12) normalised [0, 1]
    """
    signal_tensor = tf.convert_to_tensor(signal_arr, dtype=tf.float32)
    meta_tensor   = tf.convert_to_tensor(metadata_arr, dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(signal_tensor)
        preds        = model([meta_tensor, signal_tensor])
        target_logit = preds[:, class_index]

    grads    = tape.gradient(target_logit, signal_tensor)
    saliency = tf.abs(grads)[0].numpy()
    saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
    return saliency


def plot_saliency(signal_raw, signal_arr, metadata_arr, model,
                  predictions, class_index=None):
    """
    Plot saliency map overlaid on raw ECG for all 12 leads.

    Returns
    -------
    matplotlib Figure
    """
    if class_index is None:
        class_index = get_focus_class(predictions)

    class_label = CLASS_NAMES.get(class_index, f"Class {class_index}")
    saliency    = compute_saliency(model, metadata_arr, signal_arr, class_index)

    T = signal_raw.shape[0]
    fig, axes = plt.subplots(12, 1, figsize=(18, 25), sharex=True, facecolor="#fff")
    fig.suptitle(f"Saliency Map — Focus: {class_label}", fontsize=16,
                 fontweight="600", color="#1e3a8a", y=0.995)

    for i in range(12):
        ax      = axes[i]
        sig_raw = signal_raw[:, i]
        sal     = saliency[:, i]

        if len(sal) != T:
            sal = np.interp(
                np.linspace(0, 1, T),
                np.linspace(0, 1, len(sal)),
                sal,
            )

        ax.plot(sig_raw, color="#1a1a2e", linewidth=0.9, zorder=2)
        ax.fill_between(
            np.arange(T), sig_raw.min(), sig_raw.max(),
            where=(sal > 0.3), color="#ef4444", alpha=0.35, zorder=1,
        )
        ax.set_ylabel(LEAD_NAMES[i], rotation=0, labelpad=25,
                      fontweight="bold", fontsize=8, color="#1d4ed8")
        ax.tick_params(labelsize=7)
        ax.set_facecolor("#fff")
        for spine in ax.spines.values():
            spine.set_visible(False)

    plt.tight_layout(pad=0.4)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# 3. INTEGRATED GRADIENTS  (batched to avoid OOM)
# ══════════════════════════════════════════════════════════════════════════════

def compute_integrated_gradients(
    model, metadata_arr, signal_arr,
    class_index: int,
    n_steps: int = 50,
    batch_size: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Integrated Gradients for signal and metadata using batched
    accumulation to avoid out-of-memory errors on long signals.

    Parameters
    ----------
    n_steps    : total interpolation steps (50 = fast, 100 = more accurate)
    batch_size : steps computed per forward pass (keep ≤ 10 for safety)

    Returns
    -------
    ig_meta   : np.ndarray (4,)
    ig_signal : np.ndarray (T, 12)
    """
    meta_baseline   = np.zeros_like(metadata_arr)
    signal_baseline = np.zeros_like(signal_arr)

    grad_sum_meta   = np.zeros_like(metadata_arr[0], dtype=np.float64)
    grad_sum_signal = np.zeros_like(signal_arr[0],   dtype=np.float64)

    alphas = np.linspace(0.0, 1.0, n_steps + 1)

    for start in range(0, len(alphas), batch_size):
        batch_alphas = alphas[start : start + batch_size]

        m_batch = tf.constant(
            np.stack([meta_baseline[0] + a * (metadata_arr[0] - meta_baseline[0])
                      for a in batch_alphas], axis=0),
            dtype=tf.float32,
        )
        s_batch = tf.constant(
            np.stack([signal_baseline[0] + a * (signal_arr[0] - signal_baseline[0])
                      for a in batch_alphas], axis=0),
            dtype=tf.float32,
        )

        with tf.GradientTape() as tape:
            tape.watch(m_batch)
            tape.watch(s_batch)
            preds  = model([m_batch, s_batch])
            target = preds[:, class_index]

        grads = tape.gradient(target, [m_batch, s_batch])
        grad_sum_meta   += tf.reduce_mean(grads[0], axis=0).numpy()
        grad_sum_signal += tf.reduce_mean(grads[1], axis=0).numpy()

    # Average over all batches, then scale by (input - baseline)
    n_batches = int(np.ceil(len(alphas) / batch_size))
    ig_meta   = (metadata_arr[0] - meta_baseline[0]) * (grad_sum_meta   / n_batches)
    ig_signal = (signal_arr[0]   - signal_baseline[0]) * (grad_sum_signal / n_batches)

    return ig_meta.astype(np.float32), ig_signal.astype(np.float32)


def plot_ig_leads_final(ig_signal: np.ndarray):
    LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    lead_importance = np.mean(np.abs(ig_signal), axis=0)
    sorted_idx = np.argsort(lead_importance)
    vals = lead_importance[sorted_idx]
    names = [LEAD_NAMES[i] for i in sorted_idx]
    
    colors = plt.cm.Blues(np.linspace(0.35, 0.9, len(vals)))
    fig, ax = plt.subplots(figsize=(5.5, 3.5), facecolor="#fff")
    ax.barh(names, vals, color=colors, height=0.6)
    ax.set_title("Lead Importance (Integrated Gradients)", fontsize=9, fontweight="600")

    for spine in ["top", "right", "bottom"]: ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#ddd")
    plt.tight_layout()
    return fig

def plot_ig_metadata_final(ig_meta: list):
    feature_names = ["Age", "Sex", "Height", "Weight"]
    colors = ["#1d4ed8", "#2563eb", "#3b82f6", "#60a5fa"]
    fig, ax = plt.subplots(figsize=(5.5, 2.8), facecolor="#fff")
    ax.barh(feature_names, ig_meta, color=colors, height=0.5)
    ax.axvline(0, color='black', linewidth=0.8, alpha=0.3)
    ax.set_title("Metadata Impact (Integrated Gradients)", fontsize=9, fontweight="600")
    for spine in ["top", "right", "bottom"]: ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#ddd")
    plt.tight_layout()
    return fig

def plot_ig_signal(signal_raw: np.ndarray, ig_signal: np.ndarray):
    """
    Plot IG attribution overlaid on raw ECG for all 12 leads.

    Returns
    -------
    matplotlib Figure
    """
    ig_norm = np.abs(ig_signal)
    ig_norm = (ig_norm - ig_norm.min()) / (ig_norm.max() - ig_norm.min() + 1e-10)

    T = signal_raw.shape[0]
    fig, axes = plt.subplots(12, 1, figsize=(18, 25), sharex=True, facecolor="#fff")
    fig.suptitle("Integrated Gradients — Signal Attribution", fontsize=16,
                 fontweight="600", color="#1e3a8a", y=0.995)

    for i in range(12):
        ax      = axes[i]
        sig_raw = signal_raw[:, i]
        ig      = ig_norm[:, i]

        if len(ig) != T:
            ig = np.interp(
                np.linspace(0, 1, T),
                np.linspace(0, 1, len(ig)),
                ig,
            )

        ax.plot(sig_raw, color="#1a1a2e", linewidth=0.9, zorder=2)
        ax.fill_between(
            np.arange(T), sig_raw.min(), sig_raw.max(),
            where=(ig > 0.2), color="#22c55e", alpha=0.35, zorder=1,
        )
        ax.set_ylabel(LEAD_NAMES[i], rotation=0, labelpad=25,
                      fontweight="bold", fontsize=8, color="#1d4ed8")
        ax.tick_params(labelsize=7)
        ax.set_facecolor("#fff")
        for spine in ax.spines.values():
            spine.set_visible(False)

    # Attach x-label to bottom axes only (not module-level plt.xlabel)
    axes[-1].set_xlabel("Time (samples)", fontsize=8, color="#555")
    plt.tight_layout(pad=0.4)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# 4. MAIN ENTRY POINT — called by app.py
# ══════════════════════════════════════════════════════════════════════════════

def run_xai(method: str, model, signal_raw, signal_arr,
            metadata_arr, predictions) -> dict:
    """
    Run the selected XAI method and return a dict of figures.

    Parameters
    ----------
    method       : "Grad-CAM" | "Saliency Maps" | "Integrated Grads (IG)"
    model        : loaded Keras model
    signal_raw   : (T, 12) full-length normalised signal
    signal_arr   : (1, 1000, 12) model input
    metadata_arr : (1, 4)
    predictions  : list of (name, prob, is_positive)

    Returns
    -------
    dict of { figure_title: matplotlib.Figure }
    """
    class_index = get_focus_class(predictions)
    class_label = CLASS_NAMES.get(class_index, f"Class {class_index}")
    figures     = {}

    if method == "Grad-CAM":
        figures[f"Grad-CAM ({class_label})"] = plot_gradcam(
            signal_raw, signal_arr, metadata_arr, model, predictions, class_index
        )

    elif method == "Saliency Maps":
        figures[f"Saliency Map ({class_label})"] = plot_saliency(
            signal_raw, signal_arr, metadata_arr, model, predictions, class_index
        )

    elif method == "Integrated Grads (IG)":
        ig_meta, ig_signal = compute_integrated_gradients(
            model, metadata_arr, signal_arr, class_index
        )

        figures[f"IG — Signal ({class_label})"]   = plot_ig_signal(signal_raw, ig_signal)

    return figures