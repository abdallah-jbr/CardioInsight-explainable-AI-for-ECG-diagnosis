import tempfile
import threading
import numpy as np
import tensorflow as tf
import os

from Metadata_Processor import MetadataAPIProcessor
from Signal_Processor import SignalAPIProcessor
from settings import (
    MODEL_PATH, BEST_THRESHOLDS,
    OPENAI_API_KEY, FINE_TUNED_MODEL, REPORT_TEMPERATURE,
)

from ecg_engine import (
    load_ecg_model, 
    get_signal_from_files,                     
    estimate_heart_rate, estimate_rhythm_regularity,
    generate_ecg_report,
)
# ── Thread-safe model singleton ────────────────────────────────────────────────
_MODEL      = None
_MODEL_LOCK = threading.Lock()

SIG_PROC  = SignalAPIProcessor() 
META_PROC = MetadataAPIProcessor()

def _get_model():
    global _MODEL
    with _MODEL_LOCK:
        if _MODEL is None:
            _MODEL = load_ecg_model(MODEL_PATH)
    return _MODEL

def get_model():
   
    return _get_model()

# ── Full pipeline (The Updated Version) ────────────────────────────────────────

def run_full_pipeline(
    hea_bytes: bytes, hea_name: str,
    dat_bytes: bytes, dat_name: str,
    age: int,
    sex: str,
    height: float | None = None,
    weight: float | None = None,
) -> dict:
    
    with tempfile.TemporaryDirectory() as tmp_dir:
        signal_raw_data = get_signal_from_files(hea_bytes, hea_name, dat_bytes, dat_name, tmp_dir)
        
        import wfdb
        record_info = wfdb.rdheader(os.path.join(tmp_dir, hea_name).replace(".hea",""))
        fs = record_info.fs

        signal_arr = SIG_PROC.process_for_api(signal_raw_data) 
        
    sex_num = 0 if str(sex).lower() in ["male", "0", "0.0"] else 1
    metadata_arr = META_PROC.process_metadata_for_api(age, sex_num, height, weight)

    model = _get_model()
    logits = model.predict([metadata_arr, signal_arr], verbose=0)
    probabilities = tf.nn.sigmoid(logits).numpy()[0]
    
    thresholds_dict = {'NORM': 0.61, 'MI': 0.49, 'STTC': 0.44, 'CD': 0.35, 'HYP': 0.42}
    labels_list = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
    
    detected_indices_raw = [i for i, p in enumerate(probabilities) if p >= thresholds_dict[labels_list[i]]]
    raw_detected_labels = [labels_list[i] for i in detected_indices_raw]
    
    has_pathology = any(lbl != 'NORM' for lbl in raw_detected_labels)
    
    final_detected_indices = []
    if has_pathology and 'NORM' in raw_detected_labels:
        final_detected_indices = [i for i in detected_indices_raw if labels_list[i] != 'NORM']
    else:
        final_detected_indices = detected_indices_raw

    predictions = []
    for i, label in enumerate(labels_list):
        prob = float(probabilities[i])
        is_positive = i in final_detected_indices
        predictions.append((label, prob, is_positive))

    if not final_detected_indices:
        best_idx = np.argmax(probabilities)
    else:
        det_probs = [probabilities[i] for i in final_detected_indices]
        best_idx = final_detected_indices[np.argmax(det_probs)]

    hr = estimate_heart_rate(signal_arr[0], fs)
    heart_rhythm, rhythm_reg = estimate_rhythm_regularity(signal_arr[0], fs)

    report = generate_ecg_report(
        predictions=predictions,
        api_key=OPENAI_API_KEY,
        model_id=FINE_TUNED_MODEL,
        temperature=REPORT_TEMPERATURE,
    )


    from xai_engine import compute_integrated_gradients 
    
    try:
        ig_meta, ig_signal = compute_integrated_gradients(
            model, metadata_arr, signal_arr, class_index=best_idx, n_steps=50
        )
        lead_importance = np.mean(np.abs(ig_signal), axis=0).tolist() 
        meta_importance = ig_meta.tolist()
    except Exception as e:
        print(f"Error computing IG for importance: {e}")
        lead_importance = [0.0] * 12
        meta_importance = [0.0] * 4

    return {
        "predictions":  predictions,
        "report":       report,
        "signal":       signal_arr[0], 
        "signal_arr":   signal_arr,
        "metadata_arr": metadata_arr,
        "fs":           fs,
        "ig_signal":    ig_signal, 
        "meta": {
            "age":                age,
            "sex":                sex,
            "height":             height,
            "weight":             weight,
            "hr":                 hr,
            "heart_rhythm":       heart_rhythm,
            "rhythm_regularity":  rhythm_reg,
            "best_idx":           int(best_idx),
            "lead_importance":    lead_importance, 
            "meta_importance":    meta_importance 
        },
    }