import csv
import io
import json
import os
import platform
import queue
import threading
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime

import cv2
import numpy as np
import sounddevice as sd
from flask import Flask, Response, jsonify, render_template, request, send_file
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, balanced_accuracy_score

# === HARDWARE & SENSOR CONFIG ===
DEFAULT_CAMERA_INDEX = 0
DEFAULT_SAMPLE_RATE = 44100
CHUNK_SIZE = 1024          # ~23 ms at 44.1 kHz
BASE_IMPACT_THRESHOLD = 0.012       # Lower absolute floor for quiet built-in microphones
MAX_ADAPTIVE_IMPACT_THRESHOLD = 0.060
NOISE_MULTIPLIER = 3.5
NOISE_FLOOR_ALPHA = 0.025           # Slow EMA so a single tap does not raise the gate
CAPTURE_CHUNKS = 4         # 4096 samples; ~92.9 ms at 44.1 kHz
COOLDOWN_SEC = 0.25
MAX_VISUAL_AGE_SEC = 0.50  # Require a recent camera frame at the impact trigger
MIN_AUDIO_RMS = 0.0015
MAX_CLIPPED_AUDIO_PCT = 3.0
MIN_VISUAL_SHARPNESS = 1.5
MIN_VISUAL_CONTRAST = 1.0
MIN_VISUAL_BRIGHTNESS = 5.0
MAX_VISUAL_BRIGHTNESS = 250.0
BRIGHT_OBJECT_THRESHOLD = 85.0  # Visible-luminance heuristic; not an NIR measurement
MIN_OBJECTS_PER_CLASS = 3    # Leave at least two physical objects in training and one for holdout
# Transparent heuristic decision gates. These are development parameters, not
# empirically calibrated probabilities; revise only against independent labels.
FUSION_AGREEMENT_MIN_TOP = 38.0
FUSION_AGREEMENT_MIN_MARGIN = 8.0
FUSION_SINGLE_MIN_TOP = 34.0
FUSION_SINGLE_MIN_MARGIN = 8.0
FUSION_DOMINANT_MIN_WEIGHT = 0.62
FUSION_DOMINANT_MIN_TOP = 36.0
FUSION_DOMINANT_MIN_MARGIN = 8.0
# A provisional suggestion is explicitly not calibrated confidence. It is shown
# when a usable channel or the weighted fused map has a unique, non-trivial lead.
FUSION_PROVISIONAL_MIN_TOP = 30.0
FUSION_PROVISIONAL_MIN_MARGIN = 1.0

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CSV_PATH = os.path.join(DATA_DIR, "calibration.csv")
AUDIT_CSV_PATH = os.path.join(DATA_DIR, "audit_history.csv")
VERIFIED_CSV_PATH = os.path.join(DATA_DIR, "verified_samples.csv")
BENCHMARK_STATE_PATH = os.path.join(DATA_DIR, "benchmark_state.json")

APP_VERSION = "4.3.2"
app = Flask(__name__)

# === MATERIAL INTELLIGENCE MAP ===
MATERIAL_PROFILES = {
    "black_plastic": {
        "display": "Suspected Dark Plastic / NIR-Risk",
        "bin": "HOLD FOR NIR / MANUAL VERIFICATION",
        "chute": "reject",
        "status": "danger",
        "value_usd": 0.0,
        "suspected_dark_risk": True,
        "note": "Dark visible-light appearance and sensor signature flagged. RGB imaging cannot confirm carbon-black pigment or NIR response.",
    },
    "needs_review": {
        "display": "Manual Review — Weak / Conflicting Sensor Evidence",
        "bin": "HOLD — MANUAL VERIFICATION",
        "chute": "reject",
        "status": "warning",
        "value_usd": 0.0,
        "suspected_dark_risk": False,
        "note": "Sensor quality was insufficient or the feature evidence was ambiguous. This item was not automatically classified.",
    },
    "metal": {
        "display": "Aluminum / Metal",
        "bin": "HIGH-VALUE RECYCLABLE (METAL BIN)",
        "chute": "metal",
        "status": "success",
        "value_usd": 0.12,
        "suspected_dark_risk": False,
        "note": "High-frequency harmonic pattern and visible specular reflection are consistent with metal; verify against a labelled sample.",
    },
    "plastic": {
        "display": "Rigid Polymer (PET / HDPE)",
        "bin": "STANDARD RECYCLABLE (POLYMER BIN)",
        "chute": "plastic",
        "status": "info",
        "value_usd": 0.05,
        "suspected_dark_risk": False,
        "note": "Mid-low hollow acoustic resonance and visible gloss are consistent with rigid polymer.",
    },
    "cardboard": {
        "display": "Fiber / Cardboard",
        "bin": "FIBER RECYCLABLE (PAPER BIN)",
        "chute": "cardboard",
        "status": "warning",
        "value_usd": 0.03,
        "suspected_dark_risk": False,
        "note": "Damped low-frequency thud and matte visible surface are consistent with fiber/cardboard.",
    },
    "paper": {
        "display": "Paper / Pulp",
        "bin": "FIBER RECYCLABLE (PAPER BIN)",
        "chute": "cardboard",
        "status": "warning",
        "value_usd": 0.02,
        "suspected_dark_risk": False,
        "note": "Rapid acoustic decay and diffuse visible-light profile are consistent with paper/pulp.",
    },
}

# === SHARED RUNTIME STATE ===
state_lock = threading.Lock()
calibration_file_lock = threading.Lock()
audit_file_lock = threading.Lock()
verified_file_lock = threading.Lock()
benchmark_state_lock = threading.Lock()
latest_frame_jpeg = None
latest_visual = {
    "glare_ratio": 0.0, "edge_density": 0.0, "mean_brightness": 0.0,
    "sharpness": 0.0, "contrast": 0.0,
}
latest_visual_timestamp = 0.0
latest_visual_frame_id = 0
latest_event_id = 0
latest_scan = None
scan_history = []              # Recent rows sent to the dashboard (max 25)
batch_history = []             # Complete in-memory history for the active batch
current_batch_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
audit_queue = queue.Queue()
# PortAudio callbacks only detect impacts and enqueue immutable capture packets.
# Feature extraction, classification and disk writes happen outside the callback.
capture_processing_queue = queue.Queue(maxsize=24)
runtime_stats = {
    "captures_enqueued": 0,
    "captures_processed": 0,
    "captures_dropped": 0,
    "processing_errors": 0,
    "last_processing_ms": None,
    "last_queue_wait_ms": None,
    "max_queue_depth": 0,
    "last_error": "",
    "last_scan_at": None,
    "processing_worker_started": False,
    "audio_callback_blocks": 0,
    "last_audio_callback_at": None,
    "audio_block_peak": 0.0,
    "audio_block_rms": 0.0,
    "audio_noise_floor_rms": 0.002,
    "audio_trigger_threshold": BASE_IMPACT_THRESHOLD,
    "audio_last_trigger_at": None,
    "audio_last_trigger_peak": 0.0,
    "audio_trigger_count": 0,
}
session_stats = {
    "total_scans": 0,
    "dark_risk_flags": 0,
    "review_required": 0,
    "value_recovered": 0.0,  # Illustrative per-item value proxy, not weighed commodity value
    "counts": {"metal": 0, "plastic": 0, "cardboard": 0, "black_plastic": 0, "review": 0},
}

hardware_state = {
    "camera_index": DEFAULT_CAMERA_INDEX,
    "camera_status": "Initializing...",
    "mic_index": None,
    "mic_name": "System Default",
    "mic_status": "Initializing...",
}
cam_switch_event = threading.Event()
mic_switch_event = threading.Event()

app_mode = {
    "mode": "audit",
    "cal_label": "metal",
    "cal_object_id": "",
    "cal_saved_count": 0,
    "cal_saved_counts": {},
    "cal_skipped_count": 0,
}

model_info = {
    "pipeline": None,
    "mode": "Smart Rules (ML Optional)",
    "classes": [],
    "sample_count": 0,
    "legacy_samples_ignored": 0,
    "validation": {
        "status": "ML validation not run — Smart Rules mode is active",
        "method": "Object-level holdout",
        "accuracy": None,
        "precision_weighted": None,
        "recall_weighted": None,
        "f1_weighted": None,
        "balanced_accuracy": None,
        "class_labels": [],
        "confusion_matrix": [],
        "class_metrics": [],
        "test_samples": 0,
        "test_objects": 0,
    },
}


def audio_trigger_threshold(noise_floor_rms):
    """Return an adaptive peak threshold in normalized float audio units.

    Quiet microphones start near 0.012 instead of the old fixed 0.045 gate.
    In noisier rooms the threshold rises with the measured background level,
    capped to avoid an unreachable threshold.
    """
    try:
        noise = max(0.0, float(noise_floor_rms))
    except (TypeError, ValueError):
        noise = 0.0
    return float(min(MAX_ADAPTIVE_IMPACT_THRESHOLD,
                     max(BASE_IMPACT_THRESHOLD, noise * NOISE_MULTIPLIER)))


def audio_block_metrics(samples):
    """Calculate lightweight peak/RMS diagnostics for one microphone block."""
    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    if values.size == 0:
        return 0.0, 0.0
    return float(np.max(np.abs(values))), float(np.sqrt(np.mean(values * values)))


def should_trigger_impact(peak, noise_floor_rms):
    """Test the peak against the current adaptive impact threshold."""
    return float(peak) >= audio_trigger_threshold(noise_floor_rms)


def calibration_fieldnames():
    return [
        "label", "object_id", "dominant_freq", "spectral_centroid", "decay_ratio",
        "glare_ratio", "edge_density", "mean_brightness", "audio_rms", "audio_peak",
        "audio_clipped_pct", "visual_sharpness", "visual_contrast", "visual_age_ms",
        "acoustic_reliability", "optical_reliability",
    ]


def init_csv():
    """Create/upgrade calibration schema while preserving existing labelled rows."""
    os.makedirs(DATA_DIR, exist_ok=True)
    expected = calibration_fieldnames()
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, mode="w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(expected)
        return

    with calibration_file_lock:
        try:
            with open(CSV_PATH, mode="r", newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                old_fields = reader.fieldnames or []
                rows = list(reader)
            if old_fields != expected:
                temp_path = CSV_PATH + ".tmp"
                with open(temp_path, mode="w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=expected)
                    writer.writeheader()
                    for row in rows:
                        writer.writerow({key: row.get(key, "") for key in expected})
                os.replace(temp_path, CSV_PATH)
        except (OSError, csv.Error) as exc:
            print(f"[WARN] Calibration file could not be inspected/upgraded: {exc}")


def _object_id_in_calibration(object_id):
    """Return whether this physical ID already appears in the model-calibration dataset."""
    object_id = str(object_id or "").strip()
    if not object_id or not os.path.exists(CSV_PATH):
        return False
    with calibration_file_lock:
        try:
            with open(CSV_PATH, "r", newline="", encoding="utf-8-sig") as handle:
                return any(str(row.get("object_id", "")).strip() == object_id for row in csv.DictReader(handle))
        except (OSError, csv.Error) as exc:
            raise RuntimeError(f"Calibration data could not be checked for holdout leakage: {exc}") from exc


def _object_id_in_locked_holdout(object_id):
    """Check the verified set before accepting a calibration tap."""
    object_id = str(object_id or "").strip()
    if not object_id or not os.path.exists(VERIFIED_CSV_PATH):
        return False
    with verified_file_lock:
        try:
            with open(VERIFIED_CSV_PATH, "r", newline="", encoding="utf-8-sig") as handle:
                return any(
                    str(row.get("object_id", "")).strip() == object_id
                    and str(row.get("benchmark_split") or "development").strip().lower() == "locked_holdout"
                    for row in csv.DictReader(handle)
                )
        except (OSError, csv.Error) as exc:
            raise RuntimeError(f"Verified benchmark data could not be checked for holdout leakage: {exc}") from exc


def append_calibration_row(label, audio_f, vis_f, object_id, audio_quality=None, visual_age_ms=None, sensor_quality=None):
    init_csv()
    if _object_id_in_locked_holdout(object_id):
        print(f"[CAL BLOCKED] {object_id} belongs to the locked final holdout and cannot enter calibration.")
        return False
    quality = sensor_quality or {}
    audio_quality = audio_quality or {}
    row = {
        "label": label,
        "object_id": object_id.strip()[:80],
        "dominant_freq": audio_f["dominant_freq"],
        "spectral_centroid": audio_f["spectral_centroid"],
        "decay_ratio": audio_f["decay_ratio"],
        "glare_ratio": vis_f["glare_ratio"],
        "edge_density": vis_f["edge_density"],
        "mean_brightness": vis_f["mean_brightness"],
        "audio_rms": audio_quality.get("rms", ""),
        "audio_peak": audio_quality.get("peak", ""),
        "audio_clipped_pct": audio_quality.get("clipped_pct", ""),
        "visual_sharpness": vis_f.get("sharpness", ""),
        "visual_contrast": vis_f.get("contrast", ""),
        "visual_age_ms": visual_age_ms if visual_age_ms is not None else "",
        "acoustic_reliability": quality.get("acoustic_reliability", ""),
        "optical_reliability": quality.get("optical_reliability", ""),
    }
    with calibration_file_lock:
        with open(CSV_PATH, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=calibration_fieldnames())
            writer.writerow(row)


def _build_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=60, random_state=42, class_weight="balanced")),
    ])


def _object_level_validation(X, y, groups):
    """Evaluate on physical objects excluded from training; never split taps from one object."""
    unique_classes = sorted(set(y))
    if len(unique_classes) < 2:
        return {
            "status": "Not evaluated — collect at least 2 material classes",
            "method": "Object-level holdout",
            "accuracy": None, "precision_weighted": None, "recall_weighted": None,
            "f1_weighted": None, "balanced_accuracy": None, "class_labels": [], "confusion_matrix": [], "class_metrics": [], "test_samples": 0, "test_objects": 0,
        }
    valid_indices = [idx for idx, group_id in enumerate(groups) if group_id]
    if valid_indices:
        X = X[valid_indices]
        y = [y[idx] for idx in valid_indices]
        groups = [groups[idx] for idx in valid_indices]
    labels_by_object = {}
    for group_id, target in zip(groups, y):
        labels_by_object.setdefault(group_id, set()).add(target)
    if any(len(object_labels) != 1 for object_labels in labels_by_object.values()):
        return {
            "status": "Not evaluated — one Object ID is assigned to multiple material labels",
            "method": "Object-level holdout; Object IDs must identify one physical item",
            "accuracy": None, "precision_weighted": None, "recall_weighted": None,
            "f1_weighted": None, "balanced_accuracy": None, "class_labels": [], "confusion_matrix": [], "class_metrics": [], "test_samples": 0, "test_objects": 0,
        }
    group_counts = {label: len({g for g, target in zip(groups, y) if target == label and g}) for label in unique_classes}
    if not groups or any(group_counts[label] < MIN_OBJECTS_PER_CLASS for label in unique_classes):
        return {
            "status": f"Not evaluated — need at least {MIN_OBJECTS_PER_CLASS} distinct object IDs per class",
            "method": "Object-level holdout; repeated taps from one object stay together",
            "accuracy": None, "precision_weighted": None, "recall_weighted": None,
            "f1_weighted": None, "balanced_accuracy": None, "class_labels": [], "confusion_matrix": [], "class_metrics": [], "test_samples": 0, "test_objects": 0,
        }

    group_array = np.asarray(groups, dtype=object)
    y_array = np.asarray(y, dtype=object)
    test_size = max(0.25, min(0.50, len(unique_classes) / max(1, len(set(groups)))))
    splitter = GroupShuffleSplit(n_splits=100, test_size=test_size, random_state=42)
    chosen = None
    for train_idx, test_idx in splitter.split(X, y_array, group_array):
        if set(y_array[train_idx]) == set(unique_classes) and set(y_array[test_idx]) == set(unique_classes):
            chosen = (train_idx, test_idx)
            break
    if chosen is None:
        return {
            "status": "Not evaluated — could not form a holdout containing every class",
            "method": "Object-level holdout; collect more distinct objects per class",
            "accuracy": None, "precision_weighted": None, "recall_weighted": None,
            "f1_weighted": None, "balanced_accuracy": None, "class_labels": [], "confusion_matrix": [], "class_metrics": [], "test_samples": 0, "test_objects": 0,
        }

    train_idx, test_idx = chosen
    evaluator = _build_pipeline()
    evaluator.fit(X[train_idx], y_array[train_idx])

    # Repeated taps from one physical object are correlated. Average their class
    # probabilities first, then calculate metrics once per held-out object.
    tap_probabilities = evaluator.predict_proba(X[test_idx])
    heldout_groups = group_array[test_idx]
    heldout_labels = y_array[test_idx]
    object_true = []
    object_predicted = []
    for object_id in sorted(set(heldout_groups.tolist())):
        object_mask = heldout_groups == object_id
        object_labels = set(heldout_labels[object_mask].tolist())
        if len(object_labels) != 1:
            return {
                "status": "Not evaluated — one Object ID is assigned to multiple material labels",
                "method": "Object-level holdout; Object IDs must identify one physical item",
                "accuracy": None, "precision_weighted": None, "recall_weighted": None,
                "f1_weighted": None, "balanced_accuracy": None, "class_labels": [], "confusion_matrix": [], "class_metrics": [], "test_samples": 0, "test_objects": 0,
            }
        mean_object_probability = np.mean(tap_probabilities[object_mask], axis=0)
        object_true.append(next(iter(object_labels)))
        object_predicted.append(str(evaluator.classes_[int(np.argmax(mean_object_probability))]))

    precision, recall, f1, _ = precision_recall_fscore_support(
        object_true, object_predicted, average="weighted", zero_division=0
    )
    class_labels = sorted(set(object_true) | set(object_predicted))
    matrix = confusion_matrix(object_true, object_predicted, labels=class_labels).tolist()
    class_precision, class_recall, class_f1, class_support = precision_recall_fscore_support(
        object_true, object_predicted, labels=class_labels, average=None, zero_division=0
    )
    class_metrics = [
        {
            "label": str(label),
            "precision": round(float(class_precision[i]) * 100.0, 1),
            "recall": round(float(class_recall[i]) * 100.0, 1),
            "f1": round(float(class_f1[i]) * 100.0, 1),
            "support_objects": int(class_support[i]),
        }
        for i, label in enumerate(class_labels)
    ]
    return {
        "status": "Object-level holdout completed",
        "method": f"GroupShuffleSplit by physical Object ID (~{round(test_size * 100)}% holdout); mean tap scores per object",
        "accuracy": round(float(accuracy_score(object_true, object_predicted)) * 100, 1),
        "precision_weighted": round(float(precision) * 100.0, 1),
        "recall_weighted": round(float(recall) * 100.0, 1),
        "f1_weighted": round(float(f1) * 100.0, 1),
        "balanced_accuracy": round(float(balanced_accuracy_score(object_true, object_predicted)) * 100.0, 1),
        "class_labels": class_labels,
        "confusion_matrix": matrix,
        "class_metrics": class_metrics,
        "test_samples": int(len(test_idx)),
        "test_objects": int(len(object_true)),
    }




def evaluate_modality_comparison():
    """Compare acoustic, optical and reliability-weighted fusion on one shared object holdout."""
    init_csv()
    rows = []
    with calibration_file_lock:
        try:
            with open(CSV_PATH, "r", newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
        except (OSError, csv.Error):
            rows = []

    eligible = []
    missing_quality_rows = 0
    for row in rows:
        if not row.get("object_id") or row.get("label") not in MATERIAL_LABELS:
            continue
        try:
            # The adaptive fusion comparator must use the quality weights captured
            # at the same labelled calibration event. Do not invent missing weights.
            a_rel = float(row.get("acoustic_reliability", ""))
            o_rel = float(row.get("optical_reliability", ""))
            if a_rel <= 0.0 or o_rel <= 0.0:
                missing_quality_rows += 1
                continue
            parsed = {
                "label": row["label"],
                "object_id": row["object_id"],
                "audio": {
                    "dominant_freq": float(row["dominant_freq"]),
                    "spectral_centroid": float(row["spectral_centroid"]),
                    "decay_ratio": float(row["decay_ratio"]),
                },
                "visual": {
                    "glare_ratio": float(row["glare_ratio"]),
                    "edge_density": float(row["edge_density"]),
                    "mean_brightness": float(row["mean_brightness"]),
                },
                "acoustic_reliability": a_rel,
                "optical_reliability": o_rel,
            }
            eligible.append(parsed)
        except (TypeError, ValueError, KeyError):
            missing_quality_rows += 1

    groups_by_label = {
        label: {r["object_id"] for r in eligible if r["label"] == label}
        for label in MATERIAL_LABELS if any(r["label"] == label for r in eligible)
    }
    active_labels = sorted(groups_by_label)
    if len(active_labels) < 2 or any(len(groups_by_label[label]) < MIN_OBJECTS_PER_CLASS for label in active_labels):
        return {
            "status": f"Not evaluated — need at least {MIN_OBJECTS_PER_CLASS} distinct labelled physical Object IDs per represented class, with both sensor reliability values captured in calibration.",
            "method": "Shared object-level holdout; adaptive fusion uses per-capture acoustic/optical reliability recorded during calibration.",
            "required_classes": active_labels,
            "object_counts": {k: len(v) for k, v in groups_by_label.items()},
            "eligible_calibration_rows": len(eligible),
            "rows_missing_sensor_reliability": missing_quality_rows,
            "comparisons": {},
        }

    group_ids = np.asarray([r["object_id"] for r in eligible], dtype=object)
    labels = np.asarray([r["label"] for r in eligible], dtype=object)
    unique_classes = sorted(set(labels.tolist()))
    test_size = max(0.25, min(0.50, len(unique_classes) / max(1, len(set(group_ids.tolist())))))
    split = None
    for train_idx, test_idx in GroupShuffleSplit(n_splits=100, test_size=test_size, random_state=42).split(np.zeros(len(eligible)), labels, group_ids):
        if set(labels[train_idx]) == set(unique_classes) and set(labels[test_idx]) == set(unique_classes):
            split = (train_idx, test_idx)
            break
    if split is None:
        return {
            "status": "Not evaluated — unable to create one common holdout containing every represented class.",
            "method": "Shared object-level holdout with captured sensor reliability values.",
            "comparisons": {},
        }

    train_idx, test_idx = split
    heldout_objects = sorted(set(group_ids[test_idx].tolist()))
    true_by_object = {}
    predictions_by_method = {name: {} for name in ("acoustic_only", "optical_only", "adaptive_fusion")}

    for object_id in heldout_objects:
        object_rows = [eligible[i] for i in test_idx if group_ids[i] == object_id]
        object_labels = {r["label"] for r in object_rows}
        if len(object_labels) != 1:
            return {"status": "Not evaluated — one Object ID maps to multiple material labels.", "method": "Shared object-level holdout", "comparisons": {}}
        true_by_object[object_id] = next(iter(object_labels))
        accum = {name: [] for name in predictions_by_method}
        for row in object_rows:
            maps = modality_rule_scores(row["audio"], row["visual"])
            acq = row["acoustic_reliability"]
            opt = row["optical_reliability"]
            total_reliability = acq + opt
            a_weight = acq / total_reliability
            o_weight = opt / total_reliability
            adaptive_fused = {
                label: a_weight * maps["acoustic"][label] + o_weight * maps["optical"][label]
                for label in MATERIAL_LABELS
            }
            raw_maps = {
                "acoustic_only": maps["acoustic"],
                "optical_only": maps["optical"],
                "adaptive_fusion": adaptive_fused,
            }
            for method, score_map in raw_maps.items():
                filtered = {label: score_map[label] for label in unique_classes}
                total_score = sum(filtered.values()) or 1.0
                accum[method].append({label: value / total_score * 100.0 for label, value in filtered.items()})
        for method in predictions_by_method:
            if accum[method]:
                mean_map = {
                    label: float(np.mean([tap_map[label] for tap_map in accum[method]]))
                    for label in accum[method][0]
                }
                predictions_by_method[method][object_id] = max(mean_map, key=mean_map.get)

    common_objects = [
        obj for obj in heldout_objects
        if all(obj in predictions_by_method[method] for method in predictions_by_method)
    ]
    comparisons = {}
    for method, predictions in predictions_by_method.items():
        y_true = [true_by_object[obj] for obj in common_objects]
        y_pred = [predictions[obj] for obj in common_objects]
        if common_objects:
            class_precision, class_recall, class_f1, class_support = precision_recall_fscore_support(
                y_true, y_pred, labels=unique_classes, average=None, zero_division=0
            )
            class_metrics = [
                {
                    "label": class_label,
                    "precision_pct": round(float(class_precision[i]) * 100.0, 1),
                    "recall_pct": round(float(class_recall[i]) * 100.0, 1),
                    "f1_pct": round(float(class_f1[i]) * 100.0, 1),
                    "support_objects": int(class_support[i]),
                }
                for i, class_label in enumerate(unique_classes)
            ]
        else:
            class_metrics = []
        comparisons[method] = {
            "accuracy_pct": round(float(accuracy_score(y_true, y_pred)) * 100.0, 1) if common_objects else None,
            "balanced_accuracy_pct": round(float(balanced_accuracy_score(y_true, y_pred)) * 100.0, 1) if common_objects else None,
            "evaluated_objects": len(common_objects),
            "class_metrics": class_metrics,
            "predictions": [{"object_id": obj, "actual": true_by_object[obj], "predicted": predictions[obj]} for obj in common_objects],
        }

    return {
        "status": "Completed — all three methods used the exact same held-out physical objects." if common_objects and len(common_objects) == len(heldout_objects) else ("Partial — one common prediction-complete held-out subset was used by all methods." if common_objects else "Not evaluated — no common held-out objects could be scored by every method."),
        "method": f"Deterministic GroupShuffleSplit by physical Object ID (~{round(test_size * 100)}% holdout); repeated taps averaged per object; adaptive fusion uses recorded per-capture reliability weights; same common held-out objects and denominator for every method.",
        "train_objects": len(set(group_ids[train_idx].tolist())),
        "test_objects": len(common_objects),
        "shared_holdout_object_ids": common_objects,
        "object_counts": {k: len(v) for k, v in groups_by_label.items()},
        "eligible_calibration_rows": len(eligible),
        "rows_missing_sensor_reliability": missing_quality_rows,
        "comparisons": comparisons,
        "caution": "These are hand-designed rule-engine comparisons, not learned-model benchmarks. Use independently verified material labels and more physical objects before claiming real-world accuracy.",
    }


def train_fusion_model():
    init_csv()
    X, y, groups = [], [], []
    legacy_samples_ignored = 0
    with calibration_file_lock:
        with open(CSV_PATH, mode="r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    feats = [
                        float(row["dominant_freq"]),
                        float(row["spectral_centroid"]),
                        float(row["decay_ratio"]),
                        float(row["glare_ratio"]),
                        float(row["edge_density"]),
                        float(row["mean_brightness"]),
                    ]
                    lbl = row["label"].strip().lower()
                    object_id = (row.get("object_id") or "").strip()
                    if lbl and lbl in MATERIAL_PROFILES and lbl != "needs_review":
                        if not object_id:
                            legacy_samples_ignored += 1
                            continue
                        X.append(feats)
                        y.append(lbl)
                        groups.append(object_id)
                except (ValueError, KeyError, TypeError):
                    continue

    unique_classes = sorted(set(y))
    validation = _object_level_validation(np.asarray(X, dtype=float), y, groups) if X else {
        "status": "ML validation not run — no labelled calibration samples",
        "method": "Object-level holdout", "accuracy": None, "precision_weighted": None,
        "recall_weighted": None, "f1_weighted": None, "balanced_accuracy": None, "class_labels": [], "confusion_matrix": [], "class_metrics": [], "test_samples": 0, "test_objects": 0,
    }

    object_counts = {
        label: len({group_id for group_id, target in zip(groups, y) if group_id and target == label})
        for label in unique_classes
    }
    enough_independent_objects = len(unique_classes) >= 2 and all(count >= MIN_OBJECTS_PER_CLASS for count in object_counts.values())
    if len(unique_classes) >= 2 and len(y) >= 4 and enough_independent_objects:
        pipe = _build_pipeline()
        pipe.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=object))
        new_mode = f"ML Fusion (RF-60, {len(unique_classes)} classes, {len(y)} taps)"
    else:
        # The app remains fully usable without manual calibration. In this mode,
        # classify_material() uses its feature-based acoustic/visible-light Smart Rules.
        # Do not imply that a Random Forest is trained until the object-level
        # calibration gate is actually satisfied.
        pipe = None
        new_mode = "Smart Rules (ML Optional)"

    with state_lock:
        model_info["pipeline"] = pipe
        model_info["mode"] = new_mode
        model_info["sample_count"] = len(y)
        model_info["legacy_samples_ignored"] = legacy_samples_ignored
        model_info["classes"] = unique_classes
        model_info["validation"] = validation


def write_audit_record(record):
    """Append a complete scan record to the durable, all-batches audit log."""
    fields = [
        "batch_id", "id", "timestamp", "label", "display", "model_score_pct", "score_label",
        "score_semantics", "capture_to_classify_ms", "audio_window_ms", "visual_age_ms",
        "visual_fresh", "capture_event_id", "visual_frame_id", "fusion_sync_status", "fusion_sync_note", "processing_queue_ms", "feature_processing_ms", "decision_explanation_json", "dominant_freq_hz", "spectral_centroid_hz", "decay_ratio",
        "glare_ratio_pct", "edge_density_pct", "visible_luminance", "suspected_dark_risk_flag",
        "manual_review", "routing_recommendation", "routing_bin", "class_scores_json",
        "model_mode", "camera_index", "microphone_name", "estimated_value_proxy_usd",
        "sensor_quality_status", "sensor_quality_flags", "audio_rms", "audio_peak", "audio_clipped_pct",
        "visual_sharpness", "visual_contrast", "acoustic_reliability_pct", "optical_reliability_pct",
        "acoustic_contribution_pct", "optical_contribution_pct", "acoustic_candidate", "optical_candidate",
        "modality_agreement", "fusion_margin", "decision_path", "decision_tier", "candidate_label",
        "verification_recommended", "review_reason", "uncertainty_flags",
        "virtual_route_status", "virtual_route_destination", "physical_actuation_enabled",
        "acoustic_scores_json", "optical_scores_json", "fusion_scores_json",
    ]
    audio = record.get("audio") or {}
    visual = record.get("visual") or {}
    row = {
        "batch_id": record.get("batch_id", ""),
        "id": record.get("id", ""),
        "timestamp": record.get("timestamp", ""),
        "label": record.get("label", ""),
        "display": record.get("display", ""),
        "model_score_pct": record.get("confidence", 0),
        "score_label": record.get("score_label", "SCORE"),
        "score_semantics": record.get("score_semantics", "RF raw vote / heuristic rule-match index; not calibrated confidence"),
        "capture_to_classify_ms": record.get("latency_ms", ""),
        "audio_window_ms": record.get("audio_window_ms", ""),
        "visual_age_ms": record.get("visual_age_ms", ""),
        "visual_fresh": record.get("visual_fresh", False),
        "capture_event_id": record.get("capture_event_id", ""),
        "visual_frame_id": record.get("visual_frame_id", ""),
        "fusion_sync_status": record.get("fusion_sync_status", ""),
        "fusion_sync_note": record.get("fusion_sync_note", ""),
        "processing_queue_ms": record.get("processing_queue_ms", ""),
        "feature_processing_ms": record.get("feature_processing_ms", ""),
        "decision_explanation_json": json.dumps(record.get("decision_explanation", {}), ensure_ascii=False, sort_keys=True),
        "dominant_freq_hz": audio.get("dominant_freq", ""),
        "spectral_centroid_hz": audio.get("spectral_centroid", ""),
        "decay_ratio": audio.get("decay_ratio", ""),
        "glare_ratio_pct": visual.get("glare_ratio", ""),
        "edge_density_pct": visual.get("edge_density", ""),
        "visible_luminance": visual.get("mean_brightness", ""),
        "suspected_dark_risk_flag": record.get("suspected_dark_risk", False),
        "manual_review": record.get("manual_review", record.get("label") == "needs_review"),
        "routing_recommendation": record.get("chute", ""),
        "routing_bin": record.get("bin", ""),
        "class_scores_json": json.dumps(record.get("probs", {}), sort_keys=True),
        "model_mode": record.get("model_mode", ""),
        "camera_index": record.get("camera_index", ""),
        "microphone_name": record.get("microphone_name", ""),
        "estimated_value_proxy_usd": record.get("value_proxy_usd", 0),
        "sensor_quality_status": (record.get("sensor_quality") or {}).get("status", ""),
        "sensor_quality_flags": ";".join((record.get("sensor_quality") or {}).get("flags", [])),
        "audio_rms": ((record.get("sensor_quality") or {}).get("audio") or {}).get("rms", ""),
        "audio_peak": ((record.get("sensor_quality") or {}).get("audio") or {}).get("peak", ""),
        "audio_clipped_pct": ((record.get("sensor_quality") or {}).get("audio") or {}).get("clipped_pct", ""),
        "visual_sharpness": visual.get("sharpness", ""),
        "visual_contrast": visual.get("contrast", ""),
        "acoustic_reliability_pct": (record.get("sensor_contributions") or {}).get("acoustic_reliability_pct", ""),
        "optical_reliability_pct": (record.get("sensor_contributions") or {}).get("optical_reliability_pct", ""),
        "acoustic_contribution_pct": (record.get("sensor_contributions") or {}).get("acoustic_pct", ""),
        "optical_contribution_pct": (record.get("sensor_contributions") or {}).get("optical_pct", ""),
        "acoustic_candidate": (record.get("modality_comparison") or {}).get("acoustic_only", {}).get("label", ""),
        "optical_candidate": (record.get("modality_comparison") or {}).get("optical_only", {}).get("label", ""),
        "modality_agreement": (record.get("sensor_contributions") or {}).get("agreement", ""),
        "fusion_margin": (record.get("sensor_contributions") or {}).get("top_margin", ""),
        "decision_path": record.get("decision_path", ""),
        "decision_tier": record.get("decision_tier", ""),
        "candidate_label": record.get("candidate_label", ""),
        "verification_recommended": record.get("verification_recommended", False),
        "review_reason": record.get("review_reason", ""),
        "uncertainty_flags": ";".join((record.get("sensor_contributions") or {}).get("uncertainty_flags", [])),
        "virtual_route_status": (record.get("route_policy") or {}).get("status", ""),
        "virtual_route_destination": (record.get("route_policy") or {}).get("proposed_destination", ""),
        "physical_actuation_enabled": (record.get("route_policy") or {}).get("physical_actuation_enabled", False),
        "acoustic_scores_json": json.dumps((record.get("modality_scores") or {}).get("acoustic", {}), sort_keys=True),
        "optical_scores_json": json.dumps((record.get("modality_scores") or {}).get("optical", {}), sort_keys=True),
        "fusion_scores_json": json.dumps(record.get("fusion_scores", {}), sort_keys=True),
    }
    os.makedirs(DATA_DIR, exist_ok=True)
    with audit_file_lock:
        exists = os.path.exists(AUDIT_CSV_PATH) and os.path.getsize(AUDIT_CSV_PATH) > 0
        if exists:
            try:
                with open(AUDIT_CSV_PATH, mode="r", newline="", encoding="utf-8-sig") as source:
                    reader = csv.DictReader(source)
                    old_fields = reader.fieldnames or []
                    old_rows = list(reader) if old_fields != fields else None
                if old_rows is not None:
                    temp_path = AUDIT_CSV_PATH + ".tmp"
                    with open(temp_path, mode="w", newline="", encoding="utf-8") as target:
                        migrator = csv.DictWriter(target, fieldnames=fields)
                        migrator.writeheader()
                        for old_row in old_rows:
                            migrator.writerow({key: old_row.get(key, "") for key in fields})
                    os.replace(temp_path, AUDIT_CSV_PATH)
            except (OSError, csv.Error) as exc:
                raise RuntimeError(f"Could not upgrade audit CSV schema: {exc}") from exc
        with open(AUDIT_CSV_PATH, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if not exists:
                writer.writeheader()
            writer.writerow(row)


def audit_writer_worker():
    while True:
        record = audit_queue.get()
        try:
            if record is None:
                return
            write_audit_record(record)
        except Exception as exc:
            print(f"[WARN] Could not persist audit record: {exc}")
        finally:
            audit_queue.task_done()


def _clamp01(value):
    return float(max(0.0, min(1.0, value)))


def _ramp(value, low, high):
    if high <= low:
        return 0.0
    return _clamp01((float(value) - low) / (high - low))


def _bell(value, center, spread):
    """Smooth preference for a feature near a material's heuristic centre."""
    spread = max(float(spread), 1e-9)
    z = (float(value) - float(center)) / spread
    return float(np.exp(-0.5 * z * z))


MATERIAL_LABELS = ("metal", "plastic", "cardboard", "black_plastic")


def _normalize_scores(raw):
    clean = {key: max(0.001, float(value)) for key, value in raw.items()}
    total = sum(clean.values()) or 1.0
    return {key: round(value / total * 100.0, 2) for key, value in clean.items()}


def modality_rule_scores(audio_f, vis_f):
    """Return separate acoustic/RGB maps and a legacy equal-weight reference map.

    The live decision engine and fair modality benchmark both calculate their
    own quality-weighted fusion maps from per-capture channel reliability.
    These are hand-designed compatibility indices, not probabilities.
    """
    dom = float(audio_f.get("dominant_freq", 0.0))
    cent = float(audio_f.get("spectral_centroid", 0.0))
    decay = float(audio_f.get("decay_ratio", 0.0))
    bright = float(vis_f.get("mean_brightness", 0.0))
    glare = float(vis_f.get("glare_ratio", 0.0))
    edge = float(vis_f.get("edge_density", 0.0))

    acoustic = {
        "metal": 0.58 * _ramp(dom, 700, 5200) + 0.42 * _ramp(cent, 1000, 5200),
        "plastic": 0.45 * (1.0 - abs(_clamp01((dom - 250) / 2600) - 0.38)) + 0.35 * _ramp(cent, 450, 2600) + 0.20 * (1.0 - _ramp(decay, 0.75, 2.0)),
        "cardboard": 0.42 * (1.0 - _ramp(dom, 350, 3000)) + 0.32 * (1.0 - _ramp(cent, 700, 4000)) + 0.26 * (1.0 - _ramp(decay, 0.8, 2.2)),
        "black_plastic": 0.35 * (1.0 - _ramp(dom, 300, 2600)) + 0.35 * (1.0 - _ramp(cent, 600, 3600)) + 0.30 * _ramp(decay, 0.0, 0.7),
    }
    optical = {
        # Strong specular response is weighted more heavily for metal than for polymer.
        "metal": 0.78 * _ramp(glare, 0.8, 4.5) + 0.14 * _ramp(bright, 100, 220) + 0.08 * _ramp(edge, 10, 28),
        # Polymer is represented by a smooth/mid-gloss, relatively bright surface
        # with moderate contour/edge structure. These are heuristic RGB cues only.
        "plastic": 0.24 * _bell(glare, 1.6, 1.4) + 0.38 * _bell(bright, 155, 70) + 0.38 * _bell(edge, 12, 10),
        # Fiber is matte and often textured; do not equate every low-glare/low-detail
        # frame with cardboard, which biased the previous optical map toward fiber.
        "cardboard": 0.48 * (1.0 - _ramp(glare, 0.2, 4.0)) + 0.25 * _bell(bright, 120, 65) + 0.27 * _ramp(edge, 5, 22),
        # This is only a dark-appearance / possible NIR-risk cue, never pigment confirmation.
        "black_plastic": 0.78 * (1.0 - _ramp(bright, 35, 115)) + 0.22 * (1.0 - _ramp(glare, 0.5, 5.0)),
    }
    acoustic = _normalize_scores(acoustic)
    optical = _normalize_scores(optical)
    fused = _normalize_scores({key: 0.5 * acoustic[key] + 0.5 * optical[key] for key in MATERIAL_LABELS})
    return {"acoustic": acoustic, "optical": optical, "fused": fused}


def _ranked_candidate(score_map):
    """Return the strongest class and its separation, without applying a decision gate."""
    ranked = sorted(score_map.items(), key=lambda item: item[1], reverse=True)
    if not ranked:
        return "needs_review", 0.0, 0.0
    label, top = ranked[0]
    margin = top - ranked[1][1] if len(ranked) > 1 else top
    return label, float(top), float(margin)


def _ranked_decision(score_map, min_top=38.0, min_margin=12.0):
    label, top, margin = _ranked_candidate(score_map)
    if top < min_top or margin < min_margin:
        return "needs_review", top, margin
    return label, top, margin


def _audio_channel_reliability(audio_quality):
    """Estimate acquisition reliability (0..1), not material confidence."""
    quality = audio_quality or {}
    if not bool(quality.get("usable", True)):
        return 0.0
    # Older callers/tests may not provide the signal diagnostics; preserve a
    # neutral prior rather than interpreting missing measurements as failure.
    if not any(key in quality for key in ("rms", "peak", "clipped_pct")):
        return 0.80
    rms = max(0.0, float(quality.get("rms", 0.0) or 0.0))
    peak = max(0.0, float(quality.get("peak", 0.0) or 0.0))
    clipped = max(0.0, float(quality.get("clipped_pct", 0.0) or 0.0))
    rms_factor = 0.70 + 0.30 * _ramp(rms, MIN_AUDIO_RMS, 0.025)
    peak_factor = 1.0 - 0.35 * _ramp(peak, 0.90, 0.995)
    clipping_factor = 1.0 - 0.65 * _ramp(clipped, 0.25, MAX_CLIPPED_AUDIO_PCT)
    return round(_clamp01(rms_factor * peak_factor * clipping_factor), 4)


def _optical_channel_reliability(vis_f, visual_fresh, visual_quality_ok, visual_age_ms=None):
    """Estimate RGB acquisition reliability (0..1), not material confidence."""
    if not visual_fresh or not visual_quality_ok:
        return 0.0
    sharpness = float((vis_f or {}).get("sharpness", 20.0) or 0.0)
    contrast = float((vis_f or {}).get("contrast", 10.0) or 0.0)
    brightness = float((vis_f or {}).get("mean_brightness", 110.0) or 0.0)
    sharpness_factor = 0.55 + 0.45 * _ramp(sharpness, MIN_VISUAL_SHARPNESS, 60.0)
    contrast_factor = 0.60 + 0.40 * _ramp(contrast, MIN_VISUAL_CONTRAST, 25.0)
    if visual_age_ms is None:
        freshness_factor = 0.90
    else:
        freshness_factor = 1.0 - 0.25 * _ramp(float(visual_age_ms), 0.0, MAX_VISUAL_AGE_SEC * 1000.0)
    exposure_factor = 1.0 if 15.0 <= brightness <= 240.0 else 0.80
    return round(_clamp01(sharpness_factor * contrast_factor * freshness_factor * exposure_factor), 4)


def analyze_fusion_evidence(
    audio_f,
    vis_f,
    audio_quality=None,
    visual_fresh=True,
    visual_quality_ok=True,
    visual_age_ms=None,
    sensor_quality=None,
):
    """Return a material candidate plus an explicit decision/verification tier.

    The previous 4.1.1 policy required a >=70% reliability share to resolve
    almost every dual-sensor disagreement and a 16-point single-sensor margin.
    Those gates turned ordinary conflicts into blanket manual holds. 4.1.2
    keeps hard holds for unusable sensors and unresolved near-ties, but emits a
    clearly labelled provisional suggestion when a usable channel/fused map has
    a unique lead. All scores remain heuristic indices, never probabilities.
    """
    maps = modality_rule_scores(audio_f, vis_f)
    audio_ok = bool((audio_quality or {}).get("usable", True))
    optical_ok = bool(visual_fresh and visual_quality_ok)

    if sensor_quality:
        audio_reliability = float(sensor_quality.get("acoustic_reliability", 0.0)) if audio_ok else 0.0
        optical_reliability = float(sensor_quality.get("optical_reliability", 0.0)) if optical_ok else 0.0
    else:
        audio_reliability = _audio_channel_reliability(audio_quality)
        optical_reliability = _optical_channel_reliability(vis_f, visual_fresh, visual_quality_ok, visual_age_ms)

    reliability_total = audio_reliability + optical_reliability
    if reliability_total > 0:
        weights = {
            "acoustic": audio_reliability / reliability_total,
            "optical": optical_reliability / reliability_total,
        }
    else:
        weights = {"acoustic": 0.0, "optical": 0.0}

    if reliability_total > 0:
        fused = _normalize_scores({
            key: weights["acoustic"] * maps["acoustic"][key] + weights["optical"] * maps["optical"][key]
            for key in MATERIAL_LABELS
        })
    else:
        fused = {key: 0.0 for key in MATERIAL_LABELS}

    a_label, a_top, a_margin = _ranked_candidate(maps["acoustic"])
    o_label, o_top, o_margin = _ranked_candidate(maps["optical"])
    fused_candidate, top, margin = _ranked_candidate(fused)
    agreement = bool(audio_ok and optical_ok and a_label == o_label)

    label = "needs_review"
    candidate_label = fused_candidate if reliability_total > 0 else None
    decision_path = "manual_review"
    decision_tier = "MANUAL_HOLD"
    review_reason = "insufficient_sensor_evidence"
    dominant_channel = None
    verification_recommended = False

    if not audio_ok and not optical_ok:
        review_reason = "both_sensor_channels_unusable"
        decision_path = "quality_guardrail_hold"
        decision_tier = "MANUAL_HOLD"
        candidate_label = None
        verification_recommended = True
    elif audio_ok and optical_ok:
        if agreement:
            # Strong agreement remains the clean automatic suggestion path.
            if top >= FUSION_AGREEMENT_MIN_TOP and margin >= FUSION_AGREEMENT_MIN_MARGIN:
                label = fused_candidate
                decision_path = "dual_sensor_consensus"
                decision_tier = "CONSENSUS_SUGGESTION"
                review_reason = ""
            # When both modalities independently put the same class first, keep
            # the candidate visible even if the score separation is modest.
            elif (top >= FUSION_PROVISIONAL_MIN_TOP
                  and margin >= FUSION_PROVISIONAL_MIN_MARGIN
                  and min(a_top, o_top) >= FUSION_PROVISIONAL_MIN_TOP):
                label = a_label
                decision_path = "dual_sensor_consensus_provisional"
                decision_tier = "PROVISIONAL_CONSENSUS"
                review_reason = "low_margin_consensus_verify_candidate"
                verification_recommended = True
            else:
                review_reason = "low_fused_support_despite_agreement"
        else:
            dominant_channel = "acoustic" if weights["acoustic"] >= weights["optical"] else "optical"
            dominant_weight = weights[dominant_channel]
            dominant_label, dominant_top, dominant_margin = (
                (a_label, a_top, a_margin) if dominant_channel == "acoustic" else (o_label, o_top, o_margin)
            )
            # Retain a stricter override when reliability clearly favours one sensor.
            if (dominant_weight >= FUSION_DOMINANT_MIN_WEIGHT
                    and dominant_top >= FUSION_DOMINANT_MIN_TOP
                    and dominant_margin >= FUSION_DOMINANT_MIN_MARGIN):
                label = dominant_label
                decision_path = f"{dominant_channel}_dominant_override"
                decision_tier = "PROVISIONAL_DOMINANT_SENSOR"
                review_reason = "sensor_disagreement_verify_dominant_candidate"
                verification_recommended = True
            # Otherwise use the reliability-weighted fused leader as a provisional
            # recommendation, instead of unconditionally abstaining on disagreement.
            elif (top >= FUSION_PROVISIONAL_MIN_TOP
                  and margin >= FUSION_PROVISIONAL_MIN_MARGIN):
                label = fused_candidate
                decision_path = "fusion_weighted_provisional_resolution"
                decision_tier = "PROVISIONAL_FUSION"
                review_reason = "sensor_disagreement_verify_fused_candidate"
                verification_recommended = True
            else:
                review_reason = "material_evidence_disagreement_unresolved"
                decision_path = "manual_review_sensor_disagreement"
    else:
        active_channel = "acoustic" if audio_ok else "optical"
        active_scores = maps[active_channel]
        active_label, active_top, active_margin = _ranked_candidate(active_scores)
        candidate_label = active_label
        if active_top >= FUSION_SINGLE_MIN_TOP and active_margin >= FUSION_SINGLE_MIN_MARGIN:
            label = active_label
            decision_path = f"single_modality_{active_channel}"
            decision_tier = "SINGLE_SENSOR_SUGGESTION"
            review_reason = f"single_{active_channel}_verify_before_physical_routing"
            verification_recommended = True
        elif (active_top >= FUSION_PROVISIONAL_MIN_TOP
              and active_margin >= FUSION_PROVISIONAL_MIN_MARGIN):
            label = active_label
            decision_path = f"single_modality_{active_channel}_provisional"
            decision_tier = "PROVISIONAL_SINGLE_SENSOR"
            review_reason = f"single_{active_channel}_provisional_candidate_verify"
            verification_recommended = True
        else:
            review_reason = f"single_{active_channel}_evidence_not_separated"
            decision_path = f"manual_review_single_{active_channel}"

    # Dark visible appearance is a safety hold only when the optical channel is
    # usable. It is never treated as confirmation of carbon-black pigment/NIR.
    dark_risk = bool(
        optical_ok
        and float(vis_f.get("mean_brightness", 255.0)) < 65.0
        and maps["optical"].get("black_plastic", 0.0) >= 20.0
    )
    if dark_risk:
        label = "black_plastic"
        candidate_label = "black_plastic"
        decision_path = "dark_appearance_safety_hold"
        decision_tier = "NIR_RISK_HOLD"
        review_reason = "dark_appearance_requires_nir_or_manual_verification"
        verification_recommended = True

    chosen_label = label if label != "needs_review" else (candidate_label or fused_candidate)
    contributions = {
        "acoustic_pct": round(weights["acoustic"] * 100.0, 1),
        "optical_pct": round(weights["optical"] * 100.0, 1),
        "acoustic_reliability_pct": round(audio_reliability * 100.0, 1),
        "optical_reliability_pct": round(optical_reliability * 100.0, 1),
        "acoustic_top_class": a_label if audio_ok else None,
        "optical_top_class": o_label if optical_ok else None,
        "acoustic_top_index": round(a_top, 1) if audio_ok else None,
        "optical_top_index": round(o_top, 1) if optical_ok else None,
        "agreement": agreement,
        "dominant_channel": dominant_channel,
        "top_margin": round(margin, 1),
        "winning_class_components": {
            "label": chosen_label,
            "acoustic_weighted_index": round(weights["acoustic"] * maps["acoustic"].get(chosen_label, 0.0), 2),
            "optical_weighted_index": round(weights["optical"] * maps["optical"].get(chosen_label, 0.0), 2),
        },
        "decision_path": decision_path,
        "decision_tier": decision_tier,
        "review_reason": review_reason,
        "verification_recommended": verification_recommended,
        "uncertainty_flags": [],
        "interpretation": "Channel percentages are acquisition-quality weights in the heuristic rule-fusion path, not probabilities or per-feature attribution. Provisional suggestions require verification before physical routing.",
    }
    if not audio_ok:
        contributions["uncertainty_flags"].append("acoustic_channel_unusable")
    if not optical_ok:
        contributions["uncertainty_flags"].append("optical_channel_unavailable_or_unusable")
    if audio_ok and optical_ok and not agreement:
        contributions["uncertainty_flags"].append("modality_disagreement")
        if label != "needs_review" and not dark_risk:
            contributions["uncertainty_flags"].append("provisional_fusion_candidate_requires_verification")
            if decision_path.endswith("dominant_override"):
                contributions["uncertainty_flags"].append("weaker_modality_disagreement_retained")
    if agreement:
        contributions["uncertainty_flags"].append("cross_modal_consensus")
    if label == "needs_review":
        if top < FUSION_PROVISIONAL_MIN_TOP:
            contributions["uncertainty_flags"].append("low_fused_support")
        if margin < FUSION_PROVISIONAL_MIN_MARGIN:
            contributions["uncertainty_flags"].append("near_tied_fusion_scores")
    if verification_recommended:
        contributions["uncertainty_flags"].append("verify_before_physical_routing")
    if dark_risk:
        contributions["uncertainty_flags"].append("dark_appearance_nir_risk_hold")

    return {
        "scores": maps,
        "fusion_scores": fused,
        "label": label,
        "candidate_label": candidate_label,
        "decision_tier": decision_tier,
        "verification_recommended": verification_recommended,
        "rule_match_index": round(float(top), 1),
        "margin": round(float(margin), 1),
        "review_reason": review_reason,
        "decision_path": decision_path,
        "contributions": contributions,
        "modality_comparison": {
            "acoustic_only": {"label": a_label if audio_ok else "unavailable", "rule_match_index": round(a_top, 1) if audio_ok else None, "margin": round(a_margin, 1) if audio_ok else None},
            "optical_only": {"label": o_label if optical_ok else "unavailable", "rule_match_index": round(o_top, 1) if optical_ok else None, "margin": round(o_margin, 1) if optical_ok else None},
            "fused": {"label": label, "candidate_label": candidate_label, "rule_match_index": round(float(top), 1), "margin": round(float(margin), 1)},
        },
        "score_semantics": "Hand-designed, reliability-weighted modality compatibility index; not probability, calibrated confidence, or measured accuracy.",
    }

def classify_material(audio_f, vis_f, force_rules=False):
    """Return a material suggestion and a score whose meaning is explicit.

    In ML mode the score is the Random Forest's raw, uncalibrated vote share.
    In Smart Rules mode it is a normalized heuristic match index, not a probability.
    """
    feat_vec = np.array([[
        audio_f["dominant_freq"], audio_f["spectral_centroid"], audio_f["decay_ratio"],
        vis_f["glare_ratio"], vis_f["edge_density"], vis_f["mean_brightness"],
    ]])

    with state_lock:
        pipe = None if force_rules else model_info["pipeline"]

    if pipe is not None:
        probs = pipe.predict_proba(feat_vec)[0].copy()
        classes = list(pipe.classes_)
        if vis_f["mean_brightness"] > BRIGHT_OBJECT_THRESHOLD and "black_plastic" in classes:
            bp_idx = classes.index("black_plastic")
            transferred = probs[bp_idx]
            probs[bp_idx] = 0.0
            alternatives = [i for i, class_name in enumerate(classes) if class_name != "black_plastic"]
            if alternatives:
                target_idx = classes.index("plastic") if "plastic" in classes else max(alternatives, key=lambda i: probs[i])
                probs[target_idx] += transferred
        probability_total = float(np.sum(probs))
        if probability_total > 0:
            probs = probs / probability_total
        score_map = {str(c): round(float(p) * 100.0, 1) for c, p in zip(classes, probs)}
        ordered_votes = np.sort(probs)[::-1]
        best_idx = int(np.argmax(probs))
        top_vote = float(ordered_votes[0])
        vote_margin = top_vote - float(ordered_votes[1]) if len(ordered_votes) > 1 else top_vote
        if top_vote < 0.45 or vote_margin < 0.10:
            return "needs_review", round(top_vote * 100.0, 1), score_map
        return str(classes[best_idx]), round(top_vote * 100.0, 1), score_map

    fusion = analyze_fusion_evidence(audio_f, vis_f)
    return fusion["label"], fusion["rule_match_index"], fusion["fusion_scores"]


def assess_audio_quality(signal):
    """Summarize capture quality without treating loudness as material identity."""
    data = np.asarray(signal, dtype=float).reshape(-1)
    if data.size == 0 or not np.all(np.isfinite(data)):
        return {"rms": 0.0, "peak": 0.0, "clipped_pct": 0.0, "usable": False, "flags": ["invalid_audio_buffer"]}
    peak = float(np.max(np.abs(data)))
    rms = float(np.sqrt(np.mean(np.square(data))))
    clipped_pct = float(np.mean(np.abs(data) >= 0.995) * 100.0)
    flags = []
    if rms < MIN_AUDIO_RMS:
        flags.append("audio_too_quiet")
    if clipped_pct > MAX_CLIPPED_AUDIO_PCT:
        flags.append("audio_clipping")
    if peak <= 0.0:
        flags.append("no_audio_signal")
    return {
        "rms": round(rms, 5), "peak": round(peak, 5),
        "clipped_pct": round(clipped_pct, 2), "usable": not flags, "flags": flags,
    }


def assess_sensor_quality(audio_quality, vis_f, visual_fresh, visual_age_ms=None):
    """Assess each channel independently so one usable sensor can still help.

    A single-channel fallback is not automatically accepted: the fusion engine
    applies a stricter evidence-separation gate to that path.
    """
    audio_quality = dict(audio_quality or {})
    flags = list(audio_quality.get("flags", []))
    visual_flags = []
    if not visual_fresh:
        visual_flags.append("stale_or_missing_camera_frame")
    sharpness = float((vis_f or {}).get("sharpness", 0.0))
    contrast = float((vis_f or {}).get("contrast", 0.0))
    brightness = float((vis_f or {}).get("mean_brightness", 0.0))
    if sharpness < MIN_VISUAL_SHARPNESS:
        visual_flags.append("camera_image_very_blurry_or_static")
    if contrast < MIN_VISUAL_CONTRAST:
        visual_flags.append("camera_image_has_very_low_detail")
    if brightness < MIN_VISUAL_BRIGHTNESS:
        visual_flags.append("camera_image_underexposed")
    elif brightness > MAX_VISUAL_BRIGHTNESS:
        visual_flags.append("camera_image_overexposed")
    flags.extend(visual_flags)

    acoustic_usable = bool(audio_quality.get("usable", False))
    optical_usable = not visual_flags
    acoustic_reliability = _audio_channel_reliability(audio_quality) if acoustic_usable else 0.0
    optical_reliability = _optical_channel_reliability(vis_f, visual_fresh, optical_usable, visual_age_ms) if optical_usable else 0.0
    usable_for_auto_decision = acoustic_usable or optical_usable
    if not usable_for_auto_decision:
        status = "REVIEW"
    elif acoustic_usable and optical_usable and not flags:
        status = "GOOD"
    else:
        status = "DEGRADED"

    return {
        "status": status,
        "usable_for_auto_decision": usable_for_auto_decision,
        "acoustic_usable": acoustic_usable,
        "optical_usable": optical_usable,
        "acoustic_reliability": acoustic_reliability,
        "optical_reliability": optical_reliability,
        "flags": flags,
        "audio": audio_quality,
        "visual": {
            "sharpness": round(sharpness, 2),
            "contrast": round(contrast, 2),
            "brightness": round(brightness, 1),
            "age_ms": visual_age_ms,
        },
    }


def extract_acoustic_features(signal, sr=DEFAULT_SAMPLE_RATE):
    signal = signal - np.mean(signal)
    max_amp = np.max(np.abs(signal))
    if max_amp == 0:
        return None
    norm_sig = signal / max_amp

    window = np.hanning(len(norm_sig))
    fft_vals = np.abs(np.fft.rfft(norm_sig * window))
    freqs = np.fft.rfftfreq(len(norm_sig), d=1.0 / sr)

    mask = (freqs >= 80) & (freqs <= 8000)
    if not np.any(mask):
        return None
    fft_band = fft_vals[mask]
    freqs_band = freqs[mask]

    dominant_freq = freqs_band[np.argmax(fft_band)]
    spectral_centroid = np.sum(freqs_band * fft_band) / (np.sum(fft_band) + 1e-9)

    n = len(norm_sig)
    early_energy = np.mean(norm_sig[: n // 4] ** 2) + 1e-9
    late_energy = np.mean(norm_sig[n // 2 :] ** 2)
    decay_ratio = late_energy / early_energy

    bins = np.array_split(fft_band, 32)
    spectrum_bars = [float(np.mean(b)) for b in bins]
    max_bar = max(spectrum_bars) if max(spectrum_bars) > 0 else 1.0
    spectrum_norm = [round((v / max_bar) * 100.0, 1) for v in spectrum_bars]

    return {
        "dominant_freq": round(float(dominant_freq), 1),
        "spectral_centroid": round(float(spectral_centroid), 1),
        "decay_ratio": round(float(decay_ratio), 4),
        "spectrum": spectrum_norm,
    }


def analyze_optical_roi(frame, roi_coords):
    """Extracts adaptive specular glare, edges, luminance, and returns live masks for HUD overlay."""
    x1, y1, x2, y2 = roi_coords
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return {"glare_ratio": 0.0, "edge_density": 0.0, "mean_brightness": 0.0,
                "sharpness": 0.0, "contrast": 0.0}, None, None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    v_chan = hsv[:, :, 2]
    s_chan = hsv[:, :, 1]

    mean_v = float(np.mean(v_chan))
    glare_thresh = max(175, min(220, int(mean_v + 48)))
    glare_mask = (v_chan > glare_thresh) & (s_chan < 80)
    glare_ratio = float(np.mean(glare_mask)) * 100.0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray))
    edges = cv2.Canny(gray, 45, 130)
    edge_density = float(np.mean(edges > 0)) * 100.0
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(np.std(gray))

    vis_f = {
        "glare_ratio": round(glare_ratio, 3),
        "edge_density": round(edge_density, 3),
        "mean_brightness": round(mean_brightness, 1),
        "sharpness": round(sharpness, 2),
        "contrast": round(contrast, 2),
    }
    return vis_f, glare_mask, edges


def get_optical_prescan(vis_f):
    """Real-time optical surface classification shown directly on the live camera feed."""
    lum = vis_f["mean_brightness"]
    glare = vis_f["glare_ratio"]

    if lum < 65:
        return "OPTICAL: DARK-OBJECT FLAG / NIR-RISK REVIEW", (60, 70, 255)
    if glare >= 3.0:
        return "OPTICAL: HIGH-GLARE (METAL / GLOSSY)", (255, 220, 0)
    if glare >= 0.8:
        return "OPTICAL: SEMI-GLOSS (POLYMER)", (0, 220, 140)
    return "OPTICAL: MATTE SURFACE (FIBER / PAPER)", (0, 190, 255)


def make_placeholder_frame(message):
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:] = (16, 12, 8)
    cv2.putText(img, "SPECECHO OPTICAL FEED", (185, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 220, 0), 2, cv2.LINE_AA)
    cv2.putText(img, message, (110, 255), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 195, 220), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else None


def draw_hud_overlay(frame, x1, y1, x2, y2, vis_f, glare_mask, edges, cam_idx):
    """Draws live specular glare overlay, edge contours, reticle, and portrait-safe HUD banners."""
    if glare_mask is not None and edges is not None:
        roi_view = frame[y1:y2, x1:x2]
        roi_view[glare_mask] = (255, 235, 0)
        edge_mask = (edges > 0) & (~glare_mask)
        roi_view[edge_mask] = (80, 220, 110)

    prescan_text, prescan_color = get_optical_prescan(vis_f)
    h, w = frame.shape[:2]
    font_scale = 0.38 if w < 520 else 0.48
    corner = 24
    t = 2

    cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 90, 110), 1)
    cv2.line(frame, (x1, y1), (x1 + corner, y1), prescan_color, t)
    cv2.line(frame, (x1, y1), (x1, y1 + corner), prescan_color, t)
    cv2.line(frame, (x2, y1), (x2 - corner, y1), prescan_color, t)
    cv2.line(frame, (x2, y1), (x2, y1 + corner), prescan_color, t)
    cv2.line(frame, (x1, y2), (x1 + corner, y2), prescan_color, t)
    cv2.line(frame, (x1, y2), (x1, y2 - corner), prescan_color, t)
    cv2.line(frame, (x2, y2), (x2 - corner, y2), prescan_color, t)
    cv2.line(frame, (x2, y2), (x2, y2 - corner), prescan_color, t)

    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.line(frame, (cx - 10, cy), (cx + 10, cy), prescan_color, 1)
    cv2.line(frame, (cx, cy - 10), (cx, cy + 10), prescan_color, 1)

    cv2.rectangle(frame, (0, 0), (w, 30), (12, 18, 28), -1)
    hud_text = (
        f"CAM{cam_idx} | GLARE:{vis_f['glare_ratio']:.1f}% | "
        f"EDGE:{vis_f['edge_density']:.1f}% | LUM:{vis_f['mean_brightness']:.0f}"
    )
    cv2.putText(frame, hud_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (230, 240, 255), 1, cv2.LINE_AA)

    cv2.rectangle(frame, (0, h - 32), (w, h), (12, 18, 28), -1)
    cv2.putText(frame, prescan_text + " [TAP]", (10, h - 11),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, prescan_color, 1, cv2.LINE_AA)
    return frame


def list_input_mics():
    mics = [{"index": None, "name": "System Default Microphone"}]
    try:
        devices = sd.query_devices()
        seen_names = set()
        for idx, dev in enumerate(devices):
            if dev.get("max_input_channels", 0) > 0:
                name = str(dev.get("name", f"Mic {idx}")).strip()
                if name not in seen_names:
                    seen_names.add(name)
                    mics.append({"index": idx, "name": f"[{idx}] {name}"})
    except Exception as e:
        print(f"[WARN] Could not enumerate microphones: {e}")
    return mics


def open_camera(index):
    """Try platform-specific backends, then OpenCV's automatic backend."""
    backends = []
    if os.name == "nt":
        backends.extend([cv2.CAP_DSHOW, cv2.CAP_MSMF])
    backends.append(cv2.CAP_ANY)
    tried = set()
    for backend in backends:
        if backend in tried:
            continue
        tried.add(backend)
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            # A small buffer reduces the age of frames used for fusion.
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            ret, _ = cap.read()
            if ret:
                return cap
        cap.release()
    return None


def camera_worker():
    global latest_frame_jpeg, latest_visual, latest_visual_timestamp, latest_visual_frame_id

    while True:
        cam_switch_event.clear()
        with state_lock:
            cam_idx = hardware_state["camera_index"]
            hardware_state["camera_status"] = f"Connecting Cam {cam_idx}..."
            latest_frame_jpeg = make_placeholder_frame(f"Switching to Camera Index {cam_idx}...")
            latest_visual_timestamp = 0.0
            latest_visual = {
                "glare_ratio": 0.0, "edge_density": 0.0, "mean_brightness": 0.0,
                "sharpness": 0.0, "contrast": 0.0,
            }

        cap = open_camera(cam_idx)
        if cap is None:
            print(f"[WARN] Camera Index {cam_idx} unavailable.")
            with state_lock:
                hardware_state["camera_status"] = f"Cam {cam_idx} Unavailable"
                latest_frame_jpeg = make_placeholder_frame(f"Camera Index {cam_idx} unavailable. Pick another index.")
            while not cam_switch_event.is_set():
                time.sleep(0.1)
            continue

        print(f"[CAMERA] Active on Index {cam_idx}")
        with state_lock:
            hardware_state["camera_status"] = f"Live (Index {cam_idx})"

        while not cam_switch_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            h, w, _ = frame.shape
            box = min(220, h - 80, w - 24)
            x1, y1 = (w - box) // 2, (h - box) // 2
            x2, y2 = x1 + box, y1 + box

            vis_f, glare_mask, edges = analyze_optical_roi(frame, (x1, y1, x2, y2))
            annotated = draw_hud_overlay(frame, x1, y1, x2, y2, vis_f, glare_mask, edges, cam_idx)
            ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])

            if ok:
                frame_timestamp = time.time()
                with state_lock:
                    latest_visual = dict(vis_f)
                    latest_visual_timestamp = frame_timestamp
                    latest_visual_frame_id += 1
                    latest_frame_jpeg = buf.tobytes()

            time.sleep(0.025)

        cap.release()
        time.sleep(0.1)


def build_decision_explanation(label, audio_f, visual_f, score_map, sensor_quality, score_label):
    """Create a concise evidence trace without pretending scores are probabilities."""
    evidence = [
        {"name": "Acoustic peak", "value": f"{audio_f.get('dominant_freq', 0):.1f} Hz", "source": "microphone FFT"},
        {"name": "Spectral centroid", "value": f"{audio_f.get('spectral_centroid', 0):.1f} Hz", "source": "microphone FFT"},
        {"name": "Decay ratio", "value": f"{audio_f.get('decay_ratio', 0):.3f}", "source": "impact envelope"},
        {"name": "Visible glare", "value": f"{visual_f.get('glare_ratio', 0):.2f}%", "source": "RGB camera"},
        {"name": "Visible luminance", "value": f"{visual_f.get('mean_brightness', 0):.1f}/255", "source": "RGB camera"},
        {"name": "Edge density", "value": f"{visual_f.get('edge_density', 0):.2f}%", "source": "RGB camera"},
    ]
    flags = list((sensor_quality or {}).get("flags", []))
    if not (sensor_quality or {}).get("usable_for_auto_decision", False):
        summary = "Automatic classification was withheld because one or more sensor quality checks failed."
        reasons = [f"Quality guardrail: {flag.replace('_', ' ')}" for flag in flags]
        reasons.append("Hold this item for manual verification; do not use the score as a material claim.")
    elif label == "needs_review":
        summary = "Sensor evidence was mixed or too weak to support a single material route."
        reasons = ["The decision gate selected Manual Review instead of forcing a material label."]
        ranked = sorted((score_map or {}).items(), key=lambda item: item[1], reverse=True)[:2]
        if ranked:
            reasons.append("Closest candidates: " + " / ".join(f"{key} ({value:.1f})" for key, value in ranked) + ".")
    elif label == "black_plastic":
        summary = "A dark-object / possible NIR-risk flag was raised from visible-light appearance and acoustic features."
        reasons = ["RGB luminance cannot confirm carbon-black pigment or actual NIR response.", "Hold for NIR-capable or manual verification."]
    elif label == "metal":
        summary = "The available sensor evidence is most compatible with the metal rule/model class."
        reasons = []
        if (sensor_quality or {}).get("acoustic_usable", True):
            reasons.append("A higher-frequency impact signature contributed to this route suggestion.")
        if (sensor_quality or {}).get("optical_usable", True):
            reasons.append("Visible specular reflection / brightness contributed to this route suggestion.")
    elif label == "plastic":
        summary = "The available sensor evidence is most compatible with the rigid-polymer rule/model class."
        reasons = []
        if (sensor_quality or {}).get("acoustic_usable", True):
            reasons.append("Acoustic resonance contributed to this route suggestion.")
        if (sensor_quality or {}).get("optical_usable", True):
            reasons.append("Visible gloss / brightness contributed to this route suggestion.")
    elif label in ("cardboard", "paper"):
        summary = "The available sensor evidence is most compatible with the fiber/paper rule/model class."
        reasons = []
        if (sensor_quality or {}).get("acoustic_usable", True):
            reasons.append("A damped impact signature contributed to this route suggestion.")
        if (sensor_quality or {}).get("optical_usable", True):
            reasons.append("A diffuse visible surface contributed to this route suggestion.")
    else:
        summary = "A material suggestion was produced; verify it against labelled physical samples."
        reasons = []

    if flags and (sensor_quality or {}).get("usable_for_auto_decision", False):
        reasons.append("Non-blocking quality flags: " + ", ".join(flag.replace("_", " ") for flag in flags) + ".")
    if score_label == "RF RAW VOTE":
        score_note = "Raw Random Forest vote share; not calibrated confidence."
    else:
        score_note = "Normalized quality-weighted hand-designed Rule Match Index; not a probability or measured accuracy."
    return {
        "summary": summary,
        "reasons": reasons,
        "evidence": evidence,
        "score_note": score_note,
        "quality_flags": flags,
        "sensor_pairing_limit": (
            "The optical channel was unavailable or failed quality checks; this decision used the acoustic-only fallback."
            if not (sensor_quality or {}).get("optical_usable", True)
            else "A recent camera frame was timestamped at the impact trigger; physical same-object identity is not proven."
        ),
    }


def build_batch_report(records, batch_id):
    """Aggregate operational batch facts, never mass purity or verified recovery yield."""
    counts = {"metal": 0, "plastic": 0, "cardboard": 0, "paper": 0, "black_plastic": 0, "needs_review": 0}
    modes = {}
    latencies = []
    sync_fresh = 0
    qa_flagged = 0
    value_proxy = 0.0
    review_reasons = {}
    decision_paths = {}
    route_policy_counts = Counter()
    for record in records:
        label = record.get("label", "needs_review")
        counts[label] = counts.get(label, 0) + 1
        mode = record.get("model_mode", "Unknown")
        modes[mode] = modes.get(mode, 0) + 1
        if record.get("latency_ms") is not None:
            try:
                latencies.append(float(record["latency_ms"]))
            except (TypeError, ValueError):
                pass
        sync_fresh += int(record.get("fusion_sync_status") == "FRESH_FRAME_AT_IMPACT")
        qa_flagged += int(bool((record.get("sensor_quality") or {}).get("flags")))
        try:
            value_proxy += float(record.get("value_proxy_usd", 0.0))
        except (TypeError, ValueError):
            pass
        reason = str(record.get("review_reason") or "").strip()
        if reason:
            review_reasons[reason] = review_reasons.get(reason, 0) + 1
        path = str(record.get("decision_path") or "").strip()
        if path:
            decision_paths[path] = decision_paths.get(path, 0) + 1
        policy = record.get("route_policy") or {}
        if not policy:
            quality = record.get("sensor_quality") or {}
            policy = build_virtual_route_policy(
                record.get("label", "needs_review"), record.get("decision_tier", "MANUAL_HOLD"),
                bool(quality.get("acoustic_usable")), bool(quality.get("optical_usable")),
                bool(record.get("verification_recommended", False)),
            )
        route_policy_counts[policy.get("status", "NOT_AVAILABLE")] += 1
    total = len(records)
    material_labels = ("metal", "plastic", "cardboard", "paper")
    class_suggestions = sum(counts.get(k, 0) for k in material_labels)
    auto_route = sum(1 for item in records if item.get("label") in material_labels and not item.get("verification_recommended", False))
    review = counts.get("needs_review", 0) + counts.get("black_plastic", 0)
    provisional_tiers = {"PROVISIONAL_CONSENSUS", "PROVISIONAL_DOMINANT_SENSOR", "PROVISIONAL_FUSION", "PROVISIONAL_SINGLE_SENSOR", "SINGLE_SENSOR_SUGGESTION", "MODEL_SUGGESTION"}
    provisional = sum(1 for item in records if item.get("decision_tier") in provisional_tiers)
    verification = sum(1 for item in records if bool(item.get("verification_recommended")))
    return {
        "batch_id": batch_id,
        "total_items": total,
        "class_counts": counts,
        "material_suggestions": class_suggestions,
        "auto_route_suggestions": auto_route,
        "hold_or_review_items": review,
        "manual_review_items": counts.get("needs_review", 0),
        "provisional_suggestions": provisional,
        "verification_recommended_items": verification,
        "verification_recommended_rate_pct": round(verification / total * 100.0, 1) if total else None,
        "suspected_dark_object_flags": counts.get("black_plastic", 0),
        "auto_route_suggestion_rate_pct": round(auto_route / total * 100.0, 1) if total else None,
        "material_suggestion_rate_pct": round(class_suggestions / total * 100.0, 1) if total else None,
        "manual_review_rate_pct": round(counts.get("needs_review", 0) / total * 100.0, 1) if total else None,
        "fresh_frame_at_impact_pct": round(sync_fresh / total * 100.0, 1) if total else None,
        "sensor_quality_flagged_items": qa_flagged,
        "review_reason_counts": review_reasons,
        "decision_path_counts": decision_paths,
        "virtual_route_policy_counts": dict(route_policy_counts),
        "physical_actuation_enabled": False,
        "median_capture_to_classify_ms": round(float(np.median(latencies)), 1) if latencies else None,
        "model_modes": modes,
        "illustrative_value_proxy_usd": round(value_proxy, 2),
        "interpretation": "Counts are item-level software suggestions. Provisional suggestions are not verified classifications and require human checking before physical routing. No mass-weighted bale purity, physical actuation or verified commodity revenue is measured.",
    }



VERIFIED_LABELS = ("metal", "plastic", "cardboard", "paper", "black_plastic")
ROUTE_LABELS = ("metal", "plastic", "cardboard", "paper")
BENCHMARK_SPLITS = ("development", "locked_holdout")
VERIFIED_CSV_FIELDS = [
    "verified_at", "scan_id", "capture_event_id", "batch_id", "object_id", "benchmark_split", "actual_label",
    "predicted_label", "candidate_label", "decision_tier", "decision_engine", "verification_recommended", "latency_ms",
    "acoustic_usable", "optical_usable", "acoustic_scores_json", "optical_scores_json",
    "fusion_scores_json", "sensor_quality_json", "score_semantics",
]


def init_verified_samples():
    """Create/upgrade local human-labelled records; legacy rows become development data."""
    os.makedirs(DATA_DIR, exist_ok=True)
    with verified_file_lock:
        if not os.path.exists(VERIFIED_CSV_PATH):
            with open(VERIFIED_CSV_PATH, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=VERIFIED_CSV_FIELDS)
                writer.writeheader()
            return
        try:
            with open(VERIFIED_CSV_PATH, "r", newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                old_fields = reader.fieldnames or []
                rows = list(reader)
            if old_fields != VERIFIED_CSV_FIELDS:
                temp_path = VERIFIED_CSV_PATH + ".tmp"
                with open(temp_path, "w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=VERIFIED_CSV_FIELDS)
                    writer.writeheader()
                    for row in rows:
                        migrated = {field: row.get(field, "") for field in VERIFIED_CSV_FIELDS}
                        split = str(row.get("benchmark_split") or "development").strip().lower()
                        migrated["benchmark_split"] = split if split in BENCHMARK_SPLITS else "development"
                        if not migrated.get("verification_recommended"):
                            migrated["verification_recommended"] = "true" if str(row.get("decision_tier", "")).startswith("PROVISIONAL") or row.get("decision_tier") in ("NIR_RISK_HOLD", "MODEL_SUGGESTION", "MODEL_ABSTENTION", "MANUAL_HOLD") else "false"
                        writer.writerow(migrated)
                os.replace(temp_path, VERIFIED_CSV_PATH)
        except (OSError, csv.Error) as exc:
            raise RuntimeError(f"Verified-sample file could not be read or upgraded: {exc}") from exc


def read_verified_samples():
    init_verified_samples()
    with verified_file_lock:
        try:
            with open(VERIFIED_CSV_PATH, "r", newline="", encoding="utf-8-sig") as handle:
                return list(csv.DictReader(handle))
        except (OSError, csv.Error) as exc:
            raise RuntimeError(f"Verified-sample file could not be read: {exc}") from exc


def _read_benchmark_state():
    """The final holdout stays sealed until an explicit, irreversible user action."""
    os.makedirs(DATA_DIR, exist_ok=True)
    with benchmark_state_lock:
        if not os.path.exists(BENCHMARK_STATE_PATH):
            return {"holdout_unsealed_at": None, "holdout_unseal_note": ""}
        try:
            with open(BENCHMARK_STATE_PATH, "r", encoding="utf-8") as handle:
                value = json.load(handle)
            if not isinstance(value, dict):
                raise ValueError("benchmark state must be a JSON object")
            return {
                "holdout_unsealed_at": value.get("holdout_unsealed_at"),
                "holdout_unseal_note": str(value.get("holdout_unseal_note") or ""),
            }
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Benchmark state could not be read: {exc}") from exc


def _unseal_locked_holdout():
    """Persist the final holdout opening; deliberately provides no reseal operation."""
    os.makedirs(DATA_DIR, exist_ok=True)
    with benchmark_state_lock:
        state = {"holdout_unsealed_at": None, "holdout_unseal_note": ""}
        if os.path.exists(BENCHMARK_STATE_PATH):
            try:
                with open(BENCHMARK_STATE_PATH, "r", encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if isinstance(loaded, dict):
                    state.update(loaded)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"Benchmark state could not be read: {exc}") from exc
        if not state.get("holdout_unsealed_at"):
            state["holdout_unsealed_at"] = datetime.now().isoformat(timespec="seconds")
            state["holdout_unseal_note"] = "Final holdout opened by explicit local user action. Do not describe it as untouched after this point."
            temp_path = BENCHMARK_STATE_PATH + ".tmp"
            with open(temp_path, "w", encoding="utf-8") as handle:
                json.dump(state, handle, ensure_ascii=False, indent=2)
            os.replace(temp_path, BENCHMARK_STATE_PATH)
        return state


def _csv_truth(value):
    return str(value).strip().lower() in ("1", "true", "yes", "y")


def _decode_score_map(raw):
    if isinstance(raw, dict):
        source = raw
    else:
        try:
            source = json.loads(raw or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}
    if not isinstance(source, dict):
        return {}
    clean = {}
    for key, value in source.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            clean[str(key)] = number
    return clean


def _mean_score_map(rows, field, required_flags=()):
    values = defaultdict(list)
    for row in rows:
        if any(not _csv_truth(row.get(flag, "")) for flag in required_flags):
            continue
        score_map = _decode_score_map(row.get(field, "{}"))
        if not score_map:
            continue
        for label, score in score_map.items():
            values[label].append(score)
    if not values:
        return {}
    return {label: float(np.mean(scores)) for label, scores in values.items() if scores}


def _score_map_winner(score_map):
    if not score_map:
        return None
    ranked = sorted(score_map.items(), key=lambda item: item[1], reverse=True)
    if not ranked or not np.isfinite(ranked[0][1]):
        return None
    return str(ranked[0][0])


def _majority_prediction(values):
    clean = [str(value).strip() for value in values if str(value).strip()]
    if not clean:
        return "needs_review"
    counts = Counter(clean)
    best_count = max(counts.values())
    winners = [label for label, count in counts.items() if count == best_count]
    return winners[0] if len(winners) == 1 else "needs_review"


def build_virtual_route_policy(label, decision_tier, acoustic_usable, optical_usable, verification_recommended=False):
    """Separate material recognition from route authorization; never commands hardware."""
    label = str(label or "needs_review").strip().lower()
    tier = str(decision_tier or "MANUAL_HOLD").strip().upper()
    both_usable = bool(acoustic_usable and optical_usable)
    profile = MATERIAL_PROFILES.get(label, MATERIAL_PROFILES["needs_review"])

    if label == "black_plastic" or tier == "NIR_RISK_HOLD":
        status = "HOLD_NIR_RISK"
        reason = "Dark appearance is only an NIR-risk flag; confirm with NIR-capable equipment or manual inspection."
        destination = "manual_nir_verification"
    elif label == "needs_review" or tier in ("MANUAL_HOLD", "MODEL_ABSTENTION") or not (acoustic_usable or optical_usable):
        status = "HOLD_SENSOR_OR_AMBIGUITY"
        reason = "Insufficient or ambiguous evidence; no material route is authorized."
        destination = "manual_review"
    elif (label in ROUTE_LABELS and tier == "CONSENSUS_SUGGESTION" and both_usable
          and not verification_recommended):
        status = "READY_FOR_VIRTUAL_ROUTE_SIMULATION"
        reason = "Both channels are usable and the rule engine reports cross-sensor consensus. This is simulation-only readiness, not physical authorization."
        destination = profile.get("chute", "reject")
    else:
        status = "HOLD_FOR_HUMAN_CONFIRMATION"
        reason = "The prediction is provisional, model-generated, single-sensor, or otherwise requires human confirmation."
        destination = "manual_confirmation"

    return {
        "status": status,
        "material_label": label,
        "proposed_destination": destination,
        "display_destination": profile.get("bin", "HOLD — MANUAL VERIFICATION") if destination not in ("manual_review", "manual_confirmation", "manual_nir_verification") else destination.replace("_", " ").upper(),
        "requires_human_confirmation": status != "READY_FOR_VIRTUAL_ROUTE_SIMULATION",
        "physical_actuation_enabled": False,
        "simulation_only": True,
        "reason": reason,
    }


def _classification_metrics(actual, predicted):
    """Object-level metrics with weighted and macro scores plus a confusion matrix."""
    if not actual or len(actual) != len(predicted):
        return {
            "sample_objects": 0, "accuracy_pct": None, "balanced_accuracy_pct": None,
            "precision_weighted_pct": None, "recall_weighted_pct": None, "f1_weighted_pct": None,
            "precision_macro_pct": None, "recall_macro_pct": None, "f1_macro_pct": None,
            "class_labels": [], "confusion_matrix": [], "class_metrics": [],
        }
    preferred = ["metal", "plastic", "cardboard", "paper", "black_plastic", "needs_review"]
    present = set(actual) | set(predicted)
    labels = [label for label in preferred if label in present]
    labels.extend(sorted(present - set(labels)))
    matrix = [[0 for _ in labels] for _ in labels]
    for true_label, pred_label in zip(actual, predicted):
        matrix[labels.index(true_label)][labels.index(pred_label)] += 1

    per_class = []
    weighted_precision = weighted_recall = weighted_f1 = 0.0
    recalls, precisions, f1s = [], [], []
    total = len(actual)
    for index, label in enumerate(labels):
        tp = matrix[index][index]
        support = sum(matrix[index])
        predicted_count = sum(row[index] for row in matrix)
        fp = predicted_count - tp
        fn = support - tp
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        if support:
            recalls.append(recall)
            precisions.append(precision)
            f1s.append(f1)
        weighted_precision += precision * support
        weighted_recall += recall * support
        weighted_f1 += f1 * support
        per_class.append({
            "label": label,
            "support_objects": support,
            "precision_pct": round(precision * 100.0, 1),
            "recall_pct": round(recall * 100.0, 1),
            "f1_pct": round(f1 * 100.0, 1),
        })
    correct = sum(1 for true_label, pred_label in zip(actual, predicted) if true_label == pred_label)
    return {
        "sample_objects": total,
        "accuracy_pct": round(correct / total * 100.0, 1),
        "balanced_accuracy_pct": round(float(np.mean(recalls)) * 100.0, 1) if recalls else None,
        "precision_weighted_pct": round(weighted_precision / total * 100.0, 1),
        "recall_weighted_pct": round(weighted_recall / total * 100.0, 1),
        "f1_weighted_pct": round(weighted_f1 / total * 100.0, 1),
        "precision_macro_pct": round(float(np.mean(precisions)) * 100.0, 1) if precisions else None,
        "recall_macro_pct": round(float(np.mean(recalls)) * 100.0, 1) if recalls else None,
        "f1_macro_pct": round(float(np.mean(f1s)) * 100.0, 1) if f1s else None,
        "class_labels": labels,
        "confusion_matrix": matrix,
        "class_metrics": per_class,
    }


def _object_group_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        object_id = str(row.get("object_id", "")).strip()
        actual_label = str(row.get("actual_label", "")).strip().lower()
        if object_id and actual_label in VERIFIED_LABELS:
            grouped[object_id].append(row)
    objects, conflicting_ids = [], 0
    for object_id, object_rows in grouped.items():
        actual_labels = {str(row.get("actual_label", "")).strip().lower() for row in object_rows}
        splits = {str(row.get("benchmark_split") or "development").strip().lower() for row in object_rows}
        if len(actual_labels) != 1 or len(splits) != 1 or not splits.issubset(set(BENCHMARK_SPLITS)):
            conflicting_ids += 1
            continue
        prediction_values = [str(row.get("predicted_label", "needs_review")).strip() or "needs_review" for row in object_rows]
        active_prediction = _majority_prediction(prediction_values)
        prediction_counts = Counter(prediction_values)
        prediction_consistency_pct = (max(prediction_counts.values()) / len(prediction_values)) * 100.0 if prediction_values else None
        latency_values = []
        for row in object_rows:
            try:
                latency = float(row.get("latency_ms", ""))
                if np.isfinite(latency) and latency >= 0:
                    latency_values.append(latency)
            except (TypeError, ValueError):
                continue
        acoustic_scores = _mean_score_map(object_rows, "acoustic_scores_json", ("acoustic_usable",))
        optical_scores = _mean_score_map(object_rows, "optical_scores_json", ("optical_usable",))
        fused_scores = _mean_score_map(object_rows, "fusion_scores_json", ("acoustic_usable", "optical_usable"))
        tier = _majority_prediction([row.get("decision_tier", "MANUAL_HOLD") for row in object_rows])
        # A single verified object remains one independent benchmark unit regardless of tap count.
        acoustic_usable = any(_csv_truth(row.get("acoustic_usable", "")) for row in object_rows)
        optical_usable = any(_csv_truth(row.get("optical_usable", "")) for row in object_rows)
        verify_flag = any(_csv_truth(row.get("verification_recommended", "")) for row in object_rows)
        route_policy = build_virtual_route_policy(active_prediction, tier, acoustic_usable, optical_usable, verify_flag)
        objects.append({
            "object_id": object_id,
            "split": next(iter(splits)),
            "actual": next(iter(actual_labels)),
            "active": active_prediction,
            "acoustic": _score_map_winner(acoustic_scores),
            "optical": _score_map_winner(optical_scores),
            "fusion": _score_map_winner(fused_scores),
            "route_policy_status": route_policy["status"],
            "scan_count": len(object_rows),
            "prediction_consistency_pct": round(prediction_consistency_pct, 1) if prediction_consistency_pct is not None else None,
            "latency_samples_ms": latency_values,
        })
    return objects, conflicting_ids


def _benchmark_split_report(objects):
    actual_all = [item["actual"] for item in objects]
    active_all = [item["active"] for item in objects]
    active_metrics = _classification_metrics(actual_all, active_all)
    suggestion_indexes = [index for index, value in enumerate(active_all) if value in ROUTE_LABELS]
    suggestion_correct = sum(1 for index in suggestion_indexes if active_all[index] == actual_all[index])
    total_objects = len(objects)
    coverage = len(suggestion_indexes) / total_objects * 100.0 if total_objects else None
    selective_accuracy = suggestion_correct / len(suggestion_indexes) * 100.0 if suggestion_indexes else None

    common = [item for item in objects if item["acoustic"] and item["optical"] and item["fusion"]]
    common_actual = [item["actual"] for item in common]
    method_metrics = {
        "active_verdict_all_objects": active_metrics,
        "active_verdict_common_objects": _classification_metrics(common_actual, [item["active"] for item in common]),
        "acoustic_only": _classification_metrics(common_actual, [item["acoustic"] for item in common]),
        "optical_only": _classification_metrics(common_actual, [item["optical"] for item in common]),
        "adaptive_fusion": _classification_metrics(common_actual, [item["fusion"] for item in common]),
    }
    class_support = Counter(actual_all)
    route_counts = Counter(item["route_policy_status"] for item in objects)
    repeated_objects = [item for item in objects if int(item.get("scan_count", 0)) > 1]
    repeated_consistency = [float(item["prediction_consistency_pct"]) for item in repeated_objects if item.get("prediction_consistency_pct") is not None]
    all_latency_samples = [value for item in objects for value in item.get("latency_samples_ms", [])]
    repeat_diagnostics = {
        "objects_with_repeated_scans": len(repeated_objects),
        "scans_within_repeated_objects": sum(int(item.get("scan_count", 0)) for item in repeated_objects),
        "mean_within_object_prediction_consistency_pct": round(float(np.mean(repeated_consistency)), 1) if repeated_consistency else None,
        "perfectly_consistent_repeated_objects": sum(1 for value in repeated_consistency if value >= 100.0),
        "perfect_consistency_rate_pct": round(sum(1 for value in repeated_consistency if value >= 100.0) / len(repeated_consistency) * 100.0, 1) if repeated_consistency else None,
    }
    latency_diagnostics = {
        "capture_to_classify_samples": len(all_latency_samples),
        "median_capture_to_classify_ms": round(float(np.median(all_latency_samples)), 1) if all_latency_samples else None,
        "p95_capture_to_classify_ms": round(float(np.percentile(all_latency_samples, 95)), 1) if all_latency_samples else None,
        "scope": "Recorded capture-to-classify latency only; excludes browser rendering and any physical actuation.",
    }
    minimum_per_class = min(class_support.values()) if class_support else 0
    if len(class_support) < 2 or minimum_per_class < 3:
        readiness = "COLLECT_MORE_VERIFIED_OBJECTS"
    elif total_objects < 30 or minimum_per_class < 5:
        readiness = "PRELIMINARY_ONLY_SMALL_OBJECT_SAMPLE"
    else:
        readiness = "INITIAL_HOLDOUT_REVIEWABLE_NOT_CERTIFIED"
    return {
        "status": readiness,
        "physical_objects": total_objects,
        "class_support_objects": dict(class_support),
        "active_decision_accuracy_pct": active_metrics.get("accuracy_pct"),
        "active_suggestion_coverage_pct": round(coverage, 1) if coverage is not None else None,
        "active_suggestion_accuracy_pct": round(selective_accuracy, 1) if selective_accuracy is not None else None,
        "active_suggestions": len(suggestion_indexes),
        "active_non_route_objects": total_objects - len(suggestion_indexes),
        "common_comparison_objects": len(common),
        "methods": method_metrics,
        "route_policy_counts": dict(route_counts),
        "repeat_scan_diagnostics": repeat_diagnostics,
        "latency_diagnostics": latency_diagnostics,
        "interpretation": (
            "Each physical Object ID contributes once. Repeated taps are aggregated within that ID. Manual Review is counted as no material suggestion in active-decision accuracy; route-suggestion accuracy is also shown separately. "
            "Acoustic-only, optical-only and adaptive-fusion comparisons use the same objects with usable paired evidence. This is a prototype benchmark, not independent industrial certification."
        ),
    }


def build_verified_validation_report(rows):
    """Development metrics remain visible; the explicitly marked holdout stays sealed until unsealed."""
    objects, conflicting_ids = _object_group_rows(rows)
    development = [item for item in objects if item["split"] == "development"]
    holdout = [item for item in objects if item["split"] == "locked_holdout"]
    dev_report = _benchmark_split_report(development)
    benchmark_state = _read_benchmark_state()
    is_unsealed = bool(benchmark_state.get("holdout_unsealed_at"))
    holdout_report = _benchmark_split_report(holdout) if is_unsealed else None

    # Preserve 4.2 API keys, but their meaning is now explicitly DEVELOPMENT-ONLY.
    return {
        "schema_version": 2,
        "status": dev_report["status"],
        "verified_scans": len(rows),
        "physical_objects": len(objects),
        "development_physical_objects": len(development),
        "holdout_physical_objects": len(holdout),
        "conflicting_object_ids_excluded": conflicting_ids,
        "class_support_objects": dev_report["class_support_objects"],
        "active_suggestion_coverage_pct": dev_report["active_suggestion_coverage_pct"],
        "active_suggestion_accuracy_pct": dev_report["active_suggestion_accuracy_pct"],
        "active_decision_accuracy_pct": dev_report["active_decision_accuracy_pct"],
        "active_suggestions": dev_report["active_suggestions"],
        "active_non_route_objects": dev_report["active_non_route_objects"],
        "common_comparison_objects": dev_report["common_comparison_objects"],
        "methods": dev_report["methods"],
        "development": dev_report,
        "holdout": {
            "sealed": not is_unsealed,
            "physical_objects": len(holdout),
            "unsealed_at": benchmark_state.get("holdout_unsealed_at"),
            "metrics": holdout_report,
            "status": "SEALED_FINAL_HOLDOUT" if not is_unsealed else (holdout_report or {}).get("status", "NO_HOLDOUT_OBJECTS"),
            "note": (
                "Holdout metrics are intentionally hidden until the model, rules and thresholds are frozen. Opening this report is irreversible; after opening, it is no longer an untouched holdout."
                if not is_unsealed else
                "Holdout opened for final evaluation. Do not tune against these results and continue to describe it as a final evaluation only for this frozen version."
            ),
        },
        "benchmark_protocol": {
            "split_unit": "physical Object ID",
            "repeated_taps": "Grouped into one object; never split across development and holdout",
            "legacy_rows": "Pre-4.3 verified samples are migrated to development",
            "holdout_visibility": "Sealed until an explicit irreversible unseal action",
            "training_policy": "Verified benchmark labels do not automatically train the live model",
            "suggested_target": "Aim for at least 30 locked objects overall and 5+ objects per represented class for an initial review; larger and more balanced samples are better. This is not a certification threshold.",
        },
        "interpretation": dev_report["interpretation"],
        "next_data_target": "Collect distinct objects across the material classes. Keep the locked holdout separate until model and decision thresholds are frozen.",
    }


def _append_verified_sample(scan, object_id, actual_label, benchmark_split="development"):
    init_verified_samples()
    sensor_quality = scan.get("sensor_quality") or {}
    modalities = scan.get("modality_scores") or {}
    row = {
        "verified_at": datetime.now().isoformat(timespec="seconds"),
        "scan_id": str(scan.get("id", "")),
        "capture_event_id": str(scan.get("capture_event_id", "")),
        "batch_id": str(scan.get("batch_id", "")),
        "object_id": object_id,
        "benchmark_split": benchmark_split,
        "actual_label": actual_label,
        "predicted_label": str(scan.get("label", "needs_review")),
        "candidate_label": str(scan.get("candidate_label") or ""),
        "decision_tier": str(scan.get("decision_tier") or ""),
        "decision_engine": str(scan.get("decision_engine") or ""),
        "verification_recommended": bool(scan.get("verification_recommended", False)),
        "latency_ms": scan.get("latency_ms", ""),
        "acoustic_usable": bool(sensor_quality.get("acoustic_usable", False)),
        "optical_usable": bool(sensor_quality.get("optical_usable", False)),
        "acoustic_scores_json": json.dumps(modalities.get("acoustic", {}), sort_keys=True),
        "optical_scores_json": json.dumps(modalities.get("optical", {}), sort_keys=True),
        "fusion_scores_json": json.dumps(scan.get("fusion_scores", {}), sort_keys=True),
        "sensor_quality_json": json.dumps(sensor_quality, sort_keys=True),
        "score_semantics": str(scan.get("score_semantics", "")),
    }
    with verified_file_lock:
        existing = []
        if os.path.exists(VERIFIED_CSV_PATH):
            with open(VERIFIED_CSV_PATH, "r", newline="", encoding="utf-8-sig") as handle:
                existing = list(csv.DictReader(handle))
        scan_id = row["scan_id"]
        if any(str(item.get("scan_id", "")) == scan_id for item in existing):
            return False, "This scan has already been labelled."
        same_object_rows = [item for item in existing if str(item.get("object_id", "")).strip() == object_id]
        conflict = next((item for item in same_object_rows if item.get("actual_label") != actual_label), None)
        if conflict:
            return False, f"Object ID {object_id} already has a different verified material. Reuse the same ID only for the same physical object's material."
        split_conflict = next((item for item in same_object_rows if (item.get("benchmark_split") or "development") != benchmark_split), None)
        if split_conflict:
            return False, f"Object ID {object_id} is already assigned to {split_conflict.get('benchmark_split') or 'development'}. Its benchmark split is locked; use a new ID for a different physical item."
        with open(VERIFIED_CSV_PATH, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=VERIFIED_CSV_FIELDS)
            writer.writerow(row)
    return True, f"Verified sample saved to the {benchmark_split.replace('_', ' ')} benchmark. It does not automatically train the live model."

def _record_runtime_error(message):
    with state_lock:
        runtime_stats["processing_errors"] += 1
        runtime_stats["last_error"] = str(message)[:500]


def process_capture_event(event):
    """Run feature extraction and classification outside the realtime audio callback."""
    # The verdict endpoint reads this module-level reference. Without this global
    # declaration Python creates a local variable, so /api/status keeps returning
    # latest_scan=None even while scan_history and batch metrics are updated.
    global latest_scan
    started = time.time()
    queue_wait_ms = max(0.0, (started - float(event.get("queued_at", started))) * 1000.0)
    full_signal = np.asarray(event["signal"], dtype=np.float32)
    active_sr = int(event.get("sample_rate", DEFAULT_SAMPLE_RATE))
    capture_start = float(event["capture_start"])
    captured_visual = dict(event.get("visual") or {})
    captured_visual_timestamp = float(event.get("visual_timestamp") or 0.0)
    trigger_detected_at = float(event.get("trigger_detected_at") or capture_start)
    captured_visual_frame_id = int(event.get("visual_frame_id") or 0)
    capture_event_id = int(event.get("event_id") or 0)

    audio_f = extract_acoustic_features(full_signal, sr=active_sr)
    if not audio_f:
        with state_lock:
            runtime_stats["captures_dropped"] += 1
            runtime_stats["last_error"] = "Capture discarded: no usable acoustic spectrum."
        return
    audio_quality = assess_audio_quality(full_signal)
    if event.get("callback_overflow"):
        audio_quality["usable"] = False
        audio_quality["flags"].append("audio_callback_overflow_or_status")

    visual_age_ms = max(0.0, round((trigger_detected_at - captured_visual_timestamp) * 1000.0, 1)) if captured_visual_timestamp else None
    visual_fresh = visual_age_ms is not None and 0 <= visual_age_ms <= (MAX_VISUAL_AGE_SEC * 1000)
    audio_window_ms = round((len(full_signal) / float(active_sr)) * 1000.0, 1)
    mode = event.get("mode", "audit")
    cal_label = event.get("cal_label", "metal")
    cal_object_id = event.get("cal_object_id", "")

    if mode == "calibrate":
        calibration_quality = assess_sensor_quality(audio_quality, captured_visual, visual_fresh, visual_age_ms)
        if not (calibration_quality["acoustic_usable"] and calibration_quality["optical_usable"]):
            with state_lock:
                app_mode["cal_skipped_count"] += 1
            print("[CAL SKIPPED] Both acoustic and optical channels must pass quality checks for a fair modality benchmark.")
            return
        if not str(cal_object_id).strip():
            with state_lock:
                app_mode["cal_skipped_count"] += 1
            print("[CAL SKIPPED] Add a physical object ID before collecting calibration taps.")
            return
        calibration_saved = append_calibration_row(
            cal_label, audio_f, captured_visual, cal_object_id,
            audio_quality=audio_quality, visual_age_ms=visual_age_ms, sensor_quality=calibration_quality,
        )
        if not calibration_saved:
            with state_lock:
                app_mode["cal_skipped_count"] += 1
            return
        with state_lock:
            app_mode["cal_saved_counts"][cal_label] = app_mode["cal_saved_counts"].get(cal_label, 0) + 1
            app_mode["cal_saved_count"] = app_mode["cal_saved_counts"][cal_label]
        print(f"[CAL SAVED] {cal_label} | Object={cal_object_id} | Freq={audio_f['dominant_freq']}Hz")
        return

    sensor_quality = assess_sensor_quality(audio_quality, captured_visual, visual_fresh, visual_age_ms)
    visual_quality_ok = bool(sensor_quality.get("optical_usable"))
    fusion_analysis = analyze_fusion_evidence(
        audio_f, captured_visual, audio_quality, visual_fresh, visual_quality_ok,
        visual_age_ms=visual_age_ms, sensor_quality=sensor_quality,
    )
    both_channels_usable = bool(sensor_quality.get("acoustic_usable") and sensor_quality.get("optical_usable"))
    review_reason = fusion_analysis.get("review_reason", "")
    decision_path = fusion_analysis.get("decision_path", "")
    decision_tier = fusion_analysis.get("decision_tier", "MANUAL_HOLD")
    candidate_label = fusion_analysis.get("candidate_label")
    verification_recommended = bool(fusion_analysis.get("verification_recommended", False))
    model_input_reliable = (
        both_channels_usable
        and min(sensor_quality.get("acoustic_reliability", 0.0), sensor_quality.get("optical_reliability", 0.0)) >= 0.60
        and abs(sensor_quality.get("acoustic_reliability", 0.0) - sensor_quality.get("optical_reliability", 0.0)) <= 0.25
    )
    if sensor_quality["usable_for_auto_decision"]:
        if model_info.get("pipeline") is not None and model_input_reliable:
            label, confidence, score_map = classify_material(audio_f, captured_visual)
            decision_engine = "LOCAL_RANDOM_FOREST_FUSION"
            if label == "needs_review":
                review_reason = "random_forest_vote_margin_or_support_too_low"
                decision_path = "random_forest_abstention"
                decision_tier = "MODEL_ABSTENTION"
                verification_recommended = True
            else:
                candidate_label = label
                review_reason = ""
                decision_path = "local_random_forest_fusion"
                decision_tier = "MODEL_SUGGESTION"
                verification_recommended = True
        else:
            label = fusion_analysis["label"]
            confidence = fusion_analysis["rule_match_index"]
            score_map = fusion_analysis["fusion_scores"]
            decision_engine = "EXPLAINABLE_RULE_FUSION"
    else:
        label, confidence, score_map = "needs_review", 0.0, {}
        decision_engine = "QUALITY_GUARDRAIL_HOLD"
        review_reason = "both_sensor_channels_unusable"
        decision_path = "quality_guardrail_hold"
        decision_tier = "MANUAL_HOLD"
        candidate_label = None
        verification_recommended = True

    feature_processing_ms = round((time.time() - started) * 1000.0, 2)
    latency_ms = round((time.time() - capture_start) * 1000.0, 1)
    with state_lock:
        active_batch_id = current_batch_id
        active_model_mode = model_info["mode"]
        mic_display_name = event.get("microphone_name", hardware_state["mic_name"])
        camera_display_index = event.get("camera_index", hardware_state["camera_index"])
    score_label = "RF RAW VOTE" if decision_engine == "LOCAL_RANDOM_FOREST_FUSION" else "RULE MATCH INDEX"
    profile = MATERIAL_PROFILES.get(label, MATERIAL_PROFILES["needs_review"])
    decision_value_proxy = profile["value_usd"] if (label in ("metal", "plastic", "cardboard", "paper") and not verification_recommended) else 0.0
    note = profile["note"]
    if sensor_quality["flags"]:
        note += " Sensor quality: " + ", ".join(sensor_quality["flags"]) + "."
    if not sensor_quality["usable_for_auto_decision"]:
        note += " Automatic material suggestion is withheld; inspect the item and repeat the capture."
    elif label == "needs_review":
        if candidate_label and candidate_label in MATERIAL_PROFILES:
            note += f" Leading candidate: {MATERIAL_PROFILES[candidate_label]['display']}, but evidence is too weak to issue a material suggestion."
        note += " The evidence is too weak or tied; inspect the item manually rather than accepting a forced guess."
    elif verification_recommended:
        note += " PROVISIONAL SUGGESTION — verify this item before any physical routing; this is not calibrated confidence."
    explanation = build_decision_explanation(label, audio_f, captured_visual, score_map, sensor_quality, score_label)
    explanation["sensor_contributions"] = fusion_analysis["contributions"]
    explanation["modality_comparison"] = fusion_analysis["modality_comparison"]
    explanation["review_reason"] = review_reason
    explanation["decision_path"] = decision_path
    explanation["decision_tier"] = decision_tier
    explanation["candidate_label"] = candidate_label or label
    explanation["verification_recommended"] = verification_recommended
    if label == "needs_review" and candidate_label in MATERIAL_PROFILES:
        explanation.setdefault("reasons", []).append("Leading candidate only (not a verdict): " + MATERIAL_PROFILES[candidate_label]["display"] + ".")
    elif verification_recommended:
        explanation["summary"] = "Provisional material suggestion: " + profile["display"] + ". Check the item before any physical routing."
        explanation.setdefault("reasons", []).append("This is a provisional rule-engine suggestion, not calibrated confidence or verified accuracy.")
    if review_reason:
        explanation.setdefault("reasons", []).append("Review reason: " + review_reason.replace("_", " ") + ".")
    explanation.setdefault("reasons", []).append("Decision path: " + decision_path.replace("_", " ") + ".")
    route_policy = build_virtual_route_policy(
        label, decision_tier,
        bool(sensor_quality.get("acoustic_usable")),
        bool(sensor_quality.get("optical_usable")),
        verification_recommended,
    )
    explanation["route_policy"] = route_policy
    explanation["score_semantics"] = fusion_analysis["score_semantics"]
    explanation["decision_engine"] = decision_engine
    explanation["sensor_contributions"]["used_for_decision"] = decision_engine == "EXPLAINABLE_RULE_FUSION"
    explanation["sensor_contributions"]["decision_path"] = decision_path
    explanation["sensor_contributions"]["review_reason"] = review_reason
    if decision_engine == "LOCAL_RANDOM_FOREST_FUSION":
        explanation["sensor_contributions"]["interpretation"] = "Rule-fusion channel evidence is shown as a diagnostic comparator only; the active Random Forest verdict does not use these channel weights."
    fusion_fresh = visual_fresh
    queue_total_ms = round(queue_wait_ms + feature_processing_ms, 2)

    scan_record = {
        "id": int(time.time() * 1000000),
        "batch_id": active_batch_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        "label": label,
        "display": profile["display"],
        "bin": profile["bin"],
        "chute": profile.get("chute", "reject"),
        "status": profile["status"],
        "suspected_dark_risk": profile["suspected_dark_risk"],
        "manual_review": label == "needs_review",
        "candidate_label": candidate_label or (label if label != "needs_review" else None),
        "decision_tier": decision_tier,
        "verification_recommended": verification_recommended,
        "review_reason": review_reason,
        "decision_path": decision_path,
        "route_policy": route_policy,
        "note": note,
        "confidence": confidence,
        "score_label": score_label,
        "score_semantics": (
            "Random Forest raw vote share; not calibrated confidence"
            if decision_engine == "LOCAL_RANDOM_FOREST_FUSION"
            else "Normalized quality-weighted acoustic/optical compatibility index; not a probability or measured accuracy"
        ),
        "probs": score_map,
        "modality_scores": fusion_analysis["scores"],
        "fusion_scores": fusion_analysis["fusion_scores"],
        "sensor_contributions": fusion_analysis["contributions"],
        "modality_comparison": fusion_analysis["modality_comparison"],
        "decision_engine": decision_engine,
        "decision_explanation": explanation,
        "sensor_quality": sensor_quality,
        "latency_ms": latency_ms,
        "processing_queue_ms": round(queue_wait_ms, 2),
        "feature_processing_ms": feature_processing_ms,
        "audio_window_ms": audio_window_ms,
        "visual_age_ms": visual_age_ms,
        "visual_fresh": visual_fresh,
        "capture_event_id": capture_event_id,
        "visual_frame_id": captured_visual_frame_id,
        "fusion_sync_status": "FRESH_FRAME_AT_IMPACT" if fusion_fresh else "STALE_OR_MISSING_FRAME",
        "fusion_sync_note": (
            "A recent camera feature frame was timestamped at the acoustic impact trigger; same-object identity is not independently verified."
            if fusion_fresh else
            "No sufficiently recent camera feature frame was available at the acoustic impact trigger."
        ),
        "audio": audio_f,
        "visual": captured_visual,
        "model_mode": active_model_mode,
        "camera_index": camera_display_index,
        "microphone_name": mic_display_name,
        "value_proxy_usd": decision_value_proxy,
    }

    with state_lock:
        latest_scan = scan_record
        scan_history.insert(0, scan_record)
        if len(scan_history) > 25:
            scan_history.pop()
        batch_history.append(scan_record)
        session_stats["total_scans"] += 1
        if profile["suspected_dark_risk"]:
            session_stats["dark_risk_flags"] += 1
        if scan_record["manual_review"]:
            session_stats["review_required"] += 1
        session_stats["value_recovered"] = round(session_stats["value_recovered"] + decision_value_proxy, 2)
        count_key = "review" if label == "needs_review" else ("cardboard" if label == "paper" else label)
        if count_key in session_stats["counts"]:
            session_stats["counts"][count_key] += 1
        runtime_stats["captures_processed"] += 1
        runtime_stats["last_processing_ms"] = queue_total_ms
        runtime_stats["last_queue_wait_ms"] = round(queue_wait_ms, 2)
        runtime_stats["last_scan_at"] = scan_record["timestamp"]
        runtime_stats["last_error"] = ""
    audit_queue.put(dict(scan_record))
    print(
        f"[AUDIT {latency_ms}ms capture→classify | capture {audio_window_ms}ms | queue {queue_wait_ms:.1f}ms] "
        f"{profile['display']} (score={confidence} {score_label}) | visual_fresh={visual_fresh}"
    )


def capture_processing_worker():
    with state_lock:
        runtime_stats["processing_worker_started"] = True
    while True:
        event = capture_processing_queue.get()
        try:
            if event is None:
                return
            process_capture_event(event)
        except Exception as exc:
            _record_runtime_error(f"{type(exc).__name__}: {exc}")
            print("[ERROR] Capture processing failed:\n" + traceback.format_exc())
        finally:
            capture_processing_queue.task_done()


def audio_worker():
    """Realtime callback only detects threshold crossings, snapshots metadata and queues audio."""
    while True:
        mic_switch_event.clear()
        with state_lock:
            mic_idx = hardware_state["mic_index"]
            hardware_state["mic_status"] = "Connecting..."

        active_sr = DEFAULT_SAMPLE_RATE
        try:
            dev_info = sd.query_devices(mic_idx, "input")
            dev_name = str(dev_info.get("name", "Default Mic"))
            active_sr = int(dev_info.get("default_samplerate", DEFAULT_SAMPLE_RATE))
        except Exception:
            dev_name = "System Default"

        buffer = []
        capturing = False
        noise_floor_rms = 0.002
        capture_start = 0.0
        last_trigger_time = 0.0
        captured_visual = dict(latest_visual)
        captured_visual_timestamp = 0.0
        captured_visual_frame_id = 0
        capture_event_id = 0
        capture_trigger_detected_at = 0.0
        captured_mode = "audit"
        captured_cal_label = "metal"
        captured_cal_object_id = ""
        captured_camera_index = None
        callback_overflow = False

        def callback(indata, frames, time_info, status):
            nonlocal buffer, capturing, capture_start, last_trigger_time, noise_floor_rms
            nonlocal captured_visual, captured_visual_timestamp, captured_visual_frame_id, capture_event_id
            nonlocal capture_trigger_detected_at
            nonlocal captured_mode, captured_cal_label, captured_cal_object_id, captured_camera_index, callback_overflow
            global latest_event_id

            chunk = indata[:, 0].copy()
            peak, block_rms = audio_block_metrics(chunk)
            now = time.time()
            callback_overflow = callback_overflow or bool(status)
            threshold = audio_trigger_threshold(noise_floor_rms)

            # Publish genuine callback-level diagnostics, not just a "Live" stream label.
            with state_lock:
                runtime_stats["audio_callback_blocks"] += 1
                runtime_stats["last_audio_callback_at"] = now
                runtime_stats["audio_block_peak"] = round(peak, 6)
                runtime_stats["audio_block_rms"] = round(block_rms, 6)
                runtime_stats["audio_noise_floor_rms"] = round(noise_floor_rms, 6)
                runtime_stats["audio_trigger_threshold"] = round(threshold, 6)

            if not capturing:
                if peak >= threshold and (now - last_trigger_time) >= COOLDOWN_SEC:
                    capturing = True
                    # Estimate impact onset at the beginning of the triggering audio block.
                    # The input block is delivered only after its samples have been acquired.
                    capture_start = now - (float(frames) / float(active_sr))
                    capture_trigger_detected_at = now
                    buffer = [chunk]
                    callback_overflow = bool(status)
                    with state_lock:
                        latest_event_id += 1
                        capture_event_id = latest_event_id
                        captured_visual = dict(latest_visual)
                        captured_visual_timestamp = latest_visual_timestamp
                        captured_visual_frame_id = latest_visual_frame_id
                        captured_mode = app_mode["mode"]
                        captured_cal_label = app_mode["cal_label"]
                        captured_cal_object_id = app_mode["cal_object_id"]
                        captured_camera_index = hardware_state["camera_index"]
                        runtime_stats["audio_last_trigger_at"] = now
                        runtime_stats["audio_last_trigger_peak"] = round(peak, 6)
                        runtime_stats["audio_trigger_count"] += 1
                else:
                    # Track the room's baseline only on non-trigger blocks. The slow
                    # exponential average avoids learning the impact itself as noise.
                    noise_floor_rms = ((1.0 - NOISE_FLOOR_ALPHA) * noise_floor_rms
                                       + NOISE_FLOOR_ALPHA * block_rms)
                    noise_floor_rms = min(0.03, max(0.0005, noise_floor_rms))
                    with state_lock:
                        runtime_stats["audio_noise_floor_rms"] = round(noise_floor_rms, 6)
                        runtime_stats["audio_trigger_threshold"] = round(audio_trigger_threshold(noise_floor_rms), 6)
            else:
                buffer.append(chunk)
                if len(buffer) >= CAPTURE_CHUNKS:
                    last_trigger_time = time.time()
                    full_signal = np.concatenate(buffer).astype(np.float32, copy=False)
                    capturing = False
                    buffer = []
                    packet = {
                        "signal": full_signal,
                        "sample_rate": active_sr,
                        "capture_start": capture_start,
                        "trigger_detected_at": capture_trigger_detected_at,
                        "visual": dict(captured_visual),
                        "visual_timestamp": captured_visual_timestamp,
                        "visual_frame_id": captured_visual_frame_id,
                        "event_id": capture_event_id,
                        "mode": captured_mode,
                        "cal_label": captured_cal_label,
                        "cal_object_id": captured_cal_object_id,
                        "camera_index": captured_camera_index,
                        "microphone_name": dev_name,
                        "callback_overflow": callback_overflow,
                        "queued_at": time.time(),
                    }
                    try:
                        capture_processing_queue.put_nowait(packet)
                        with state_lock:
                            runtime_stats["captures_enqueued"] += 1
                            runtime_stats["max_queue_depth"] = max(
                                runtime_stats["max_queue_depth"], capture_processing_queue.qsize()
                            )
                    except queue.Full:
                        with state_lock:
                            runtime_stats["captures_dropped"] += 1
                            runtime_stats["last_error"] = "Processing queue full; an impact capture was dropped to protect audio callback timing."

        try:
            with sd.InputStream(
                device=mic_idx,
                samplerate=active_sr,
                channels=1,
                blocksize=CHUNK_SIZE,
                callback=callback,
            ):
                print(f"[MIC] Listening on: {dev_name} ({active_sr} Hz)")
                with state_lock:
                    hardware_state["mic_name"] = dev_name
                    hardware_state["mic_status"] = f"Live ({active_sr} Hz)"
                while not mic_switch_event.is_set():
                    time.sleep(0.1)
        except Exception as e:
            print(f"[WARN] Could not open mic {mic_idx}: {e}")
            with state_lock:
                hardware_state["mic_status"] = "Mic Error — Pick Another"
            while not mic_switch_event.is_set():
                time.sleep(0.1)


def generate_mjpeg():
    while True:
        with state_lock:
            frame = latest_frame_jpeg
        if frame is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )
        time.sleep(0.03)


# === FLASK ROUTES ===
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/devices")
def api_devices():
    cameras = [{"index": i, "name": f"Camera Index {i}"} for i in range(6)]
    mics = list_input_mics()
    with state_lock:
        active = dict(hardware_state)
    return jsonify({"cameras": cameras, "mics": mics, "active": active})


@app.route("/api/device/camera", methods=["POST"])
def api_switch_camera():
    data = request.get_json(force=True)
    try:
        new_idx = int(data.get("index", DEFAULT_CAMERA_INDEX))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Invalid camera index"}), 400

    if new_idx < 0 or new_idx > 15:
        return jsonify({"ok": False, "error": "Camera index must be between 0 and 15."}), 400
    with state_lock:
        hardware_state["camera_index"] = new_idx
    cam_switch_event.set()
    return jsonify({"ok": True, "camera_index": new_idx})


@app.route("/api/device/mic", methods=["POST"])
def api_switch_mic():
    data = request.get_json(force=True)
    raw_idx = data.get("index", None)
    if raw_idx in (None, "", "default"):
        new_idx = None
    else:
        try:
            new_idx = int(raw_idx)
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "Invalid mic index"}), 400
        if new_idx < 0:
            return jsonify({"ok": False, "error": "Microphone index must be non-negative."}), 400

    with state_lock:
        hardware_state["mic_index"] = new_idx
    mic_switch_event.set()
    return jsonify({"ok": True, "mic_index": new_idx})


@app.route("/api/status")
def api_status():
    with state_lock:
        total = session_stats["total_scans"]
        dark_risk_flags = session_stats["dark_risk_flags"]
        review = session_stats["review_required"]
        strict_suggestions = sum(1 for item in batch_history if item.get("label") in ("metal", "plastic", "cardboard", "paper") and not item.get("verification_recommended", False))
        pass_rate = round((strict_suggestions / total) * 100.0, 1) if total > 0 else None
        visual_age_ms = round((time.time() - latest_visual_timestamp) * 1000.0, 1) if latest_visual_timestamp else None
        latencies = [float(item.get("latency_ms", 0)) for item in batch_history if item.get("latency_ms") is not None]
        quality_reviews = sum(1 for item in batch_history if item.get("manual_review"))
        quality_flag_scans = sum(1 for item in batch_history if (item.get("sensor_quality") or {}).get("flags"))
        analytics = {
            "median_capture_to_classify_ms": round(float(np.median(latencies)), 1) if latencies else None,
            "manual_review_rate_pct": round((quality_reviews / total) * 100.0, 1) if total else None,
            "verification_recommended_items": sum(1 for item in batch_history if item.get("verification_recommended")),
            "verification_recommended_rate_pct": round((sum(1 for item in batch_history if item.get("verification_recommended")) / total) * 100.0, 1) if total else None,
            "sensor_quality_flag_scans": quality_flag_scans,
            "sensor_quality_flag_rate_pct": round((quality_flag_scans / total) * 100.0, 1) if total else None,
            "metric_note": "Operational batch diagnostics only; not model accuracy, verified bale purity, or recovery yield.",
            "fusion_sync_fresh_scans": sum(1 for item in batch_history if item.get("fusion_sync_status") == "FRESH_FRAME_AT_IMPACT"),
            "fusion_sync_unavailable_scans": sum(1 for item in batch_history if item.get("fusion_sync_status") != "FRESH_FRAME_AT_IMPACT"),
            "batch_report": build_batch_report(batch_history, current_batch_id),
        }
        runtime_snapshot = dict(runtime_stats)
        runtime_snapshot["capture_queue_depth"] = capture_processing_queue.qsize()
        runtime_snapshot["audit_queue_depth"] = audit_queue.qsize()
        return jsonify({
            "version": APP_VERSION,
            "runtime": runtime_snapshot,
            "visual": latest_visual,
            "visual_age_ms": visual_age_ms,
            "visual_fresh": visual_age_ms is not None and visual_age_ms <= MAX_VISUAL_AGE_SEC * 1000,
            "latest_scan": latest_scan,
            "history": scan_history,
            "analytics": analytics,
            "stats": {
                "total_scans": total,
                "suspected_dark_risk_flags": dark_risk_flags,
                "review_required": review,
                "auto_accept_item_rate": pass_rate,
                "item_pass_rate": pass_rate,  # Compatibility alias.
                "batch_purity": pass_rate,  # Compatibility alias; not bale purity.
            "strict_suggestion_items": strict_suggestions,
                "estimated_value_proxy_usd": session_stats["value_recovered"],
                "value_recovered": session_stats["value_recovered"],  # Compatibility alias.
                "counts": dict(session_stats["counts"]),
            },
            "model": {
                "mode": model_info["mode"],
                "classes": model_info["classes"],
                "sample_count": model_info["sample_count"],
                "legacy_samples_ignored": model_info["legacy_samples_ignored"],
                "validation": dict(model_info["validation"]),
            },
            "app_mode": dict(app_mode),
            "hardware": dict(hardware_state),
            "batch_id": current_batch_id,
        })


@app.route("/api/mode", methods=["POST"])
def api_set_mode():
    data = request.get_json(force=True)
    mode = data.get("mode", "audit")
    label = str(data.get("label", "metal")).strip().lower()
    object_id = str(data.get("object_id", "")).strip()[:80]
    with state_lock:
        previous_mode = app_mode["mode"]
        app_mode["mode"] = mode if mode in ("audit", "calibrate") else "audit"
        if label in MATERIAL_PROFILES and label != "needs_review":
            app_mode["cal_label"] = label
        app_mode["cal_object_id"] = object_id
        if mode == "calibrate" and previous_mode != "calibrate":
            app_mode["cal_saved_counts"] = {}
            app_mode["cal_saved_count"] = 0
            app_mode["cal_skipped_count"] = 0
        elif mode == "calibrate":
            app_mode["cal_saved_count"] = app_mode["cal_saved_counts"].get(app_mode["cal_label"], 0)
    if mode == "audit":
        train_fusion_model()
    return jsonify({"ok": True, "app_mode": dict(app_mode), "model_mode": model_info["mode"]})


@app.route("/api/retrain", methods=["POST"])
def api_retrain():
    train_fusion_model()
    return jsonify({"ok": True, "model_mode": model_info["mode"], "classes": model_info["classes"]})


def run_local_diagnostics():
    """Self-test local DSP/CV and rule scoring with generated fixtures, not real samples."""
    checks = []
    started = time.time()
    sample_rate = DEFAULT_SAMPLE_RATE
    t = np.arange(4096, dtype=np.float32) / float(sample_rate)
    tone = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)
    tone_features = extract_acoustic_features(tone, sr=sample_rate)
    checks.append({
        "name": "Acoustic FFT",
        "status": "PASS" if tone_features and abs(tone_features["dominant_freq"] - 1000.0) <= 25.0 else "FAIL",
        "detail": f"Synthetic 1 kHz tone peak: {tone_features['dominant_freq']:.1f} Hz" if tone_features else "No spectrum returned.",
    })
    silence_quality = assess_audio_quality(np.zeros(4096, dtype=np.float32))
    checks.append({
        "name": "Audio quality guardrail",
        "status": "PASS" if not silence_quality["usable"] and "audio_too_quiet" in silence_quality["flags"] else "FAIL",
        "detail": "Silent synthetic buffer is correctly rejected." if not silence_quality["usable"] else "Silent buffer was not rejected.",
    })
    fixture = np.zeros((260, 260, 3), dtype=np.uint8)
    fixture[55:205, 55:205] = 175
    visual_features, _, _ = analyze_optical_roi(fixture, (20, 20, 240, 240))
    visual_ok = all(key in visual_features and np.isfinite(float(visual_features[key])) for key in ("glare_ratio", "edge_density", "mean_brightness", "sharpness", "contrast"))
    checks.append({
        "name": "Visible-light feature extraction",
        "status": "PASS" if visual_ok else "FAIL",
        "detail": "Synthetic image produced finite glare, edge, luminance, sharpness and contrast features." if visual_ok else "One or more optical features are missing or invalid.",
    })
    try:
        test_audio = {"dominant_freq": 900.0, "spectral_centroid": 1500.0, "decay_ratio": 0.3}
        test_visual = {"glare_ratio": 1.0, "edge_density": 10.0, "mean_brightness": 110.0}
        label, score, score_map = classify_material(test_audio, test_visual, force_rules=True)
        normalized = bool(score_map) and abs(sum(score_map.values()) - 100.0) <= 0.25 and 0.0 <= score <= 100.0
        checks.append({
            "name": "Rule engine integrity",
            "status": "PASS" if normalized else "FAIL",
            "detail": f"Returned {label}; normalized Rule Match Index map totals {sum(score_map.values()):.1f}. Synthetic fixture only.",
        })
    except Exception as exc:
        checks.append({"name": "Rule engine integrity", "status": "FAIL", "detail": f"{type(exc).__name__}: {exc}"})
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        writable = os.access(DATA_DIR, os.W_OK)
    except OSError:
        writable = False
    checks.append({
        "name": "Local data directory",
        "status": "PASS" if writable else "FAIL",
        "detail": DATA_DIR if writable else "Data directory is not writable; audit export may fail.",
    })
    passed = sum(1 for item in checks if item["status"] == "PASS")
    return {
        "status": "PASS" if passed == len(checks) else "CHECK",
        "passed": passed,
        "total": len(checks),
        "elapsed_ms": round((time.time() - started) * 1000.0, 1),
        "checks": checks,
        "scope_note": "Generated fixtures validate software paths only. They do not measure real-material accuracy, camera/microphone health, carbon-black detection or industrial throughput.",
    }


@app.route("/api/report")
def api_batch_report():
    with state_lock:
        records = list(batch_history)
        batch_id = current_batch_id
    report = build_batch_report(records, batch_id)
    report["created_at"] = datetime.now().isoformat(timespec="seconds")
    return jsonify(report)


@app.route("/api/export/report")
def api_export_batch_report():
    with state_lock:
        records = list(batch_history)
        batch_id = current_batch_id
    report = build_batch_report(records, batch_id)
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["metric", "value"])
    for key, value in report.items():
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False, sort_keys=True)
        writer.writerow([key, value])
    payload = io.BytesIO(output.getvalue().encode("utf-8-sig"))
    return send_file(payload, mimetype="text/csv", as_attachment=True, download_name=f"spececho_batch_report_{batch_id}.csv")


@app.route("/api/modality-comparison")
def api_modality_comparison():
    return jsonify(evaluate_modality_comparison())


@app.route("/api/validation")
def api_verified_validation():
    try:
        rows = read_verified_samples()
        return jsonify(build_verified_validation_report(rows))
    except (OSError, RuntimeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/feedback", methods=["POST"])
def api_save_verified_feedback():
    payload = request.get_json(force=True) or {}
    scan_id = str(payload.get("scan_id", "")).strip()
    object_id = str(payload.get("object_id", "")).strip()
    actual_label = str(payload.get("actual_label", "")).strip().lower()
    benchmark_split = str(payload.get("benchmark_split", "development")).strip().lower()
    if benchmark_split not in BENCHMARK_SPLITS:
        return jsonify({"ok": False, "error": "Choose Development or Locked Holdout as the benchmark split."}), 400
    if not scan_id.isdigit():
        return jsonify({"ok": False, "error": "Choose a completed scan before saving its verified label."}), 400
    if not object_id or len(object_id) > 80:
        return jsonify({"ok": False, "error": "Enter a physical Object ID (1–80 characters). Reuse it for repeated taps on that same item."}), 400
    if actual_label not in VERIFIED_LABELS:
        return jsonify({"ok": False, "error": "Choose a valid actual material label."}), 400
    if benchmark_split == "locked_holdout":
        try:
            if _object_id_in_calibration(object_id):
                return jsonify({"ok": False, "error": "This Object ID already appears in calibration.csv. It cannot enter Locked Holdout; use a new, unseen physical object."}), 409
        except RuntimeError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500
    with state_lock:
        scan = next((item for item in reversed(batch_history) if str(item.get("id", "")) == scan_id), None)
        if scan is None and latest_scan is not None and str(latest_scan.get("id", "")) == scan_id:
            scan = latest_scan
        scan = dict(scan) if scan is not None else None
    if scan is None:
        return jsonify({"ok": False, "error": "That scan is no longer in the active session. Save labels soon after each scan."}), 404
    try:
        saved, message = _append_verified_sample(scan, object_id, actual_label, benchmark_split)
        if not saved:
            return jsonify({"ok": False, "error": message}), 409
        report = build_verified_validation_report(read_verified_samples())
        return jsonify({"ok": True, "message": message, "benchmark": report})
    except (OSError, RuntimeError, csv.Error) as exc:
        return jsonify({"ok": False, "error": f"Could not save verified sample: {exc}"}), 500




@app.route("/api/benchmark/unseal", methods=["POST"])
def api_unseal_benchmark_holdout():
    payload = request.get_json(silent=True) or {}
    if payload.get("confirm") != "UNSEAL_LOCKED_HOLDOUT":
        return jsonify({"ok": False, "error": "Explicit confirmation is required to open the locked final holdout."}), 400
    try:
        state = _unseal_locked_holdout()
        report = build_verified_validation_report(read_verified_samples())
        return jsonify({"ok": True, "state": state, "benchmark": report})
    except (OSError, RuntimeError, csv.Error) as exc:
        return jsonify({"ok": False, "error": f"Could not open final holdout: {exc}"}), 500


@app.route("/api/export/benchmark")
def api_export_benchmark_report():
    try:
        report = build_verified_validation_report(read_verified_samples())
        payload = io.BytesIO(json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"))
        return send_file(payload, mimetype="application/json", as_attachment=True, download_name="spececho_benchmark_report.json")
    except (OSError, RuntimeError, csv.Error) as exc:
        return jsonify({"ok": False, "error": f"Could not export benchmark report: {exc}"}), 500


@app.route("/api/export/verified")
def api_export_verified_samples():
    try:
        rows = read_verified_samples()
        if not rows:
            return jsonify({"ok": False, "error": "No verified samples have been collected yet."}), 404
        holdout_sealed = not bool(_read_benchmark_state().get("holdout_unsealed_at"))
        export_rows = [row for row in rows if not holdout_sealed or (row.get("benchmark_split") or "development") == "development"]
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=VERIFIED_CSV_FIELDS)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in VERIFIED_CSV_FIELDS} for row in export_rows)
        payload = io.BytesIO(output.getvalue().encode("utf-8-sig"))
        filename = "spececho_verified_development.csv" if holdout_sealed else "spececho_verified_all_splits.csv"
        return send_file(payload, mimetype="text/csv", as_attachment=True, download_name=filename)
    except (OSError, RuntimeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/diagnostics/run", methods=["POST"])
def api_run_diagnostics():
    return jsonify(run_local_diagnostics())


@app.route("/api/export/diagnostics")
def api_export_diagnostics():
    """Download a timestamped software self-test report with explicit scope limits."""
    report = run_local_diagnostics()
    report["app_version"] = APP_VERSION
    report["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    report["environment"] = {
        "python": platform.python_version(),
        "operating_system": platform.system(),
        "architecture": platform.machine(),
    }
    payload = io.BytesIO(json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"))
    return send_file(
        payload,
        mimetype="application/json",
        as_attachment=True,
        download_name=f"spececho_diagnostics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
    )


@app.route("/api/health")
def api_health():
    """Local runtime diagnostics; this endpoint does not estimate sorting accuracy."""
    with state_lock:
        camera_status = hardware_state.get("camera_status", "Unknown")
        mic_status = hardware_state.get("mic_status", "Unknown")
        frame_age = round((time.time() - latest_visual_timestamp) * 1000.0, 1) if latest_visual_timestamp else None
        frame_id = latest_visual_frame_id
        worker_started = runtime_stats.get("processing_worker_started", False)
        processing_errors = runtime_stats.get("processing_errors", 0)
        last_error = runtime_stats.get("last_error", "")
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        storage_writable = os.access(DATA_DIR, os.W_OK)
    except OSError:
        storage_writable = False
    checks = {
        "flask": {"status": "OK", "detail": "Local application process is responding."},
        "camera": {"status": "OK" if camera_status.startswith("Live") and frame_age is not None and frame_age <= MAX_VISUAL_AGE_SEC * 1000 else "DEGRADED", "detail": camera_status, "frame_age_ms": frame_age, "frame_id": frame_id},
        "microphone": {"status": "OK" if mic_status.startswith("Live") else "DEGRADED", "detail": mic_status},
        "processing_worker": {"status": "OK" if worker_started else "DEGRADED", "detail": "Capture processing runs outside the PortAudio callback." if worker_started else "Processing worker has not started."},
        "model": {"status": "ML_READY" if model_info.get("pipeline") is not None else "RULES_MODE", "detail": model_info.get("mode", "Unknown")},
        "network": {"status": "LOCAL_ONLY", "detail": "Dashboard binds to 127.0.0.1; cloud APIs are not used."},
        "physical_sorter": {"status": "NOT_CONNECTED", "detail": "Chute actuation is simulated; no physical diverter is implemented."},
        "data_storage": {"status": "OK" if storage_writable else "DEGRADED", "detail": "Local data directory writable." if storage_writable else "Local data directory is not writable."},
        "processing_errors": {"status": "CHECK" if processing_errors else "OK", "detail": last_error or f"{processing_errors} processing exceptions recorded."},
    }
    degraded_keys = ("camera", "microphone", "processing_worker", "data_storage")
    overall = "DEGRADED" if any(checks[key]["status"] == "DEGRADED" for key in degraded_keys) else ("CHECK" if processing_errors else "OK")
    environment = {
        "python": platform.python_version(),
        "operating_system": platform.system(),
        "architecture": platform.machine(),
    }
    return jsonify({"ok": True, "version": APP_VERSION, "overall": overall, "environment": environment, "checks": checks, "scope_note": "Runtime health is not a measure of classification accuracy or industrial readiness."})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    global latest_scan, current_batch_id
    with state_lock:
        latest_scan = None
        scan_history.clear()
        batch_history.clear()
        current_batch_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        session_stats["total_scans"] = 0
        session_stats["dark_risk_flags"] = 0
        session_stats["review_required"] = 0
        session_stats["value_recovered"] = 0.0
        session_stats["counts"] = {"metal": 0, "plastic": 0, "cardboard": 0, "black_plastic": 0, "review": 0}
    return jsonify({"ok": True, "batch_id": current_batch_id, "message": "New batch started. Earlier audit rows remain in data/audit_history.csv."})


@app.route("/api/export", methods=["GET"])
def api_export_batch():
    """Download every row in the active batch (not only the 25-row dashboard preview)."""
    with state_lock:
        records = [dict(item) for item in batch_history]
        batch_id = current_batch_id
    if not records:
        return jsonify({"ok": False, "error": "No scans in the current batch yet."}), 404

    output = io.StringIO(newline="")
    fields = [
        "batch_id", "id", "timestamp", "label", "material", "model_score_pct", "score_label",
        "score_semantics", "capture_to_classify_ms", "audio_window_ms", "visual_age_ms",
        "visual_fresh", "capture_event_id", "visual_frame_id", "fusion_sync_status", "fusion_sync_note", "processing_queue_ms", "feature_processing_ms", "decision_explanation_json", "dominant_freq_hz", "spectral_centroid_hz", "decay_ratio",
        "glare_ratio_pct", "edge_density_pct", "visible_luminance", "suspected_dark_risk_flag",
        "manual_review", "routing_recommendation", "routing_bin", "class_scores_json",
        "model_mode", "camera_index", "microphone_name", "estimated_value_proxy_usd",
        "sensor_quality_status", "sensor_quality_flags", "audio_rms", "audio_peak", "audio_clipped_pct",
        "visual_sharpness", "visual_contrast", "acoustic_reliability_pct", "optical_reliability_pct",
        "acoustic_contribution_pct", "optical_contribution_pct", "acoustic_candidate", "optical_candidate",
        "modality_agreement", "fusion_margin", "decision_path", "decision_tier", "candidate_label",
        "verification_recommended", "review_reason", "uncertainty_flags",
        "virtual_route_status", "virtual_route_destination", "physical_actuation_enabled",
        "acoustic_scores_json", "optical_scores_json", "fusion_scores_json",
    ]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for record in records:
        audio = record.get("audio") or {}
        visual = record.get("visual") or {}
        writer.writerow({
            "batch_id": record.get("batch_id", batch_id),
            "id": record.get("id", ""),
            "timestamp": record.get("timestamp", ""),
            "label": record.get("label", ""),
            "material": record.get("display", ""),
            "model_score_pct": record.get("confidence", 0),
            "score_label": record.get("score_label", "SCORE"),
            "score_semantics": record.get("score_semantics", "RF raw vote / heuristic rule-match index; not calibrated confidence"),
            "capture_to_classify_ms": record.get("latency_ms", ""),
            "audio_window_ms": record.get("audio_window_ms", ""),
            "visual_age_ms": record.get("visual_age_ms", ""),
            "visual_fresh": record.get("visual_fresh", False),
            "capture_event_id": record.get("capture_event_id", ""),
            "visual_frame_id": record.get("visual_frame_id", ""),
            "fusion_sync_status": record.get("fusion_sync_status", ""),
            "fusion_sync_note": record.get("fusion_sync_note", ""),
            "processing_queue_ms": record.get("processing_queue_ms", ""),
            "feature_processing_ms": record.get("feature_processing_ms", ""),
            "decision_explanation_json": json.dumps(record.get("decision_explanation", {}), ensure_ascii=False, sort_keys=True),
            "dominant_freq_hz": audio.get("dominant_freq", ""),
            "spectral_centroid_hz": audio.get("spectral_centroid", ""),
            "decay_ratio": audio.get("decay_ratio", ""),
            "glare_ratio_pct": visual.get("glare_ratio", ""),
            "edge_density_pct": visual.get("edge_density", ""),
            "visible_luminance": visual.get("mean_brightness", ""),
            "suspected_dark_risk_flag": record.get("suspected_dark_risk", False),
            "manual_review": record.get("manual_review", False),
            "routing_recommendation": record.get("chute", ""),
            "routing_bin": record.get("bin", ""),
            "class_scores_json": json.dumps(record.get("probs", {}), sort_keys=True),
            "model_mode": record.get("model_mode", ""),
            "camera_index": record.get("camera_index", ""),
            "microphone_name": record.get("microphone_name", ""),
            "estimated_value_proxy_usd": record.get("value_proxy_usd", 0),
            "sensor_quality_status": (record.get("sensor_quality") or {}).get("status", ""),
            "sensor_quality_flags": ";".join((record.get("sensor_quality") or {}).get("flags", [])),
            "audio_rms": ((record.get("sensor_quality") or {}).get("audio") or {}).get("rms", ""),
            "audio_peak": ((record.get("sensor_quality") or {}).get("audio") or {}).get("peak", ""),
            "audio_clipped_pct": ((record.get("sensor_quality") or {}).get("audio") or {}).get("clipped_pct", ""),
            "visual_sharpness": visual.get("sharpness", ""),
            "visual_contrast": visual.get("contrast", ""),
            "acoustic_reliability_pct": (record.get("sensor_contributions") or {}).get("acoustic_reliability_pct", ""),
            "optical_reliability_pct": (record.get("sensor_contributions") or {}).get("optical_reliability_pct", ""),
            "acoustic_contribution_pct": (record.get("sensor_contributions") or {}).get("acoustic_pct", ""),
            "optical_contribution_pct": (record.get("sensor_contributions") or {}).get("optical_pct", ""),
            "acoustic_candidate": (record.get("modality_comparison") or {}).get("acoustic_only", {}).get("label", ""),
            "optical_candidate": (record.get("modality_comparison") or {}).get("optical_only", {}).get("label", ""),
            "modality_agreement": (record.get("sensor_contributions") or {}).get("agreement", ""),
            "fusion_margin": (record.get("sensor_contributions") or {}).get("top_margin", ""),
            "decision_path": record.get("decision_path", ""),
            "decision_tier": record.get("decision_tier", ""),
            "candidate_label": record.get("candidate_label", ""),
            "verification_recommended": record.get("verification_recommended", False),
            "review_reason": record.get("review_reason", ""),
            "uncertainty_flags": ";".join((record.get("sensor_contributions") or {}).get("uncertainty_flags", [])),
            "virtual_route_status": (record.get("route_policy") or {}).get("status", ""),
            "virtual_route_destination": (record.get("route_policy") or {}).get("proposed_destination", ""),
            "physical_actuation_enabled": (record.get("route_policy") or {}).get("physical_actuation_enabled", False),
            "acoustic_scores_json": json.dumps((record.get("modality_scores") or {}).get("acoustic", {}), sort_keys=True),
            "optical_scores_json": json.dumps((record.get("modality_scores") or {}).get("optical", {}), sort_keys=True),
            "fusion_scores_json": json.dumps(record.get("fusion_scores", {}), sort_keys=True),
        })
    payload = io.BytesIO(output.getvalue().encode("utf-8-sig"))
    return send_file(
        payload,
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"spececho_batch_{batch_id}.csv",
    )


@app.route("/api/export/all", methods=["GET"])
def api_export_all_audits():
    """Download the append-only audit log across all batches after pending writes flush."""
    audit_queue.join()
    if not os.path.exists(AUDIT_CSV_PATH):
        return jsonify({"ok": False, "error": "No persisted audit records yet."}), 404
    return send_file(AUDIT_CSV_PATH, mimetype="text/csv", as_attachment=True, download_name="spececho_all_batches_audit.csv")


if __name__ == "__main__":
    train_fusion_model()
    print(f"=== SpecEcho Console Starting | Model: {model_info['mode']} ===")
    threading.Thread(target=audit_writer_worker, daemon=True, name="audit-writer").start()
    threading.Thread(target=capture_processing_worker, daemon=True, name="capture-processing-worker").start()
    threading.Thread(target=camera_worker, daemon=True, name="camera-worker").start()
    threading.Thread(target=audio_worker, daemon=True, name="audio-worker").start()
    print("Open your browser at: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True, use_reloader=False)
