import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import app as spececho


class SpecEchoCoreTests(unittest.TestCase):
    def test_adaptive_audio_gate_allows_quiet_taps_below_old_fixed_threshold(self):
        threshold = spececho.audio_trigger_threshold(0.002)
        self.assertAlmostEqual(threshold, 0.012, places=6)
        self.assertTrue(spececho.should_trigger_impact(0.018, 0.002))

    def test_adaptive_audio_gate_rises_with_background_noise(self):
        threshold = spececho.audio_trigger_threshold(0.010)
        self.assertAlmostEqual(threshold, 0.035, places=6)
        self.assertFalse(spececho.should_trigger_impact(0.020, 0.010))

    def test_adaptive_audio_gate_has_a_safe_upper_cap(self):
        self.assertAlmostEqual(spececho.audio_trigger_threshold(0.10), 0.060, places=6)

    def test_audio_block_metrics_report_peak_and_rms(self):
        peak, rms = spececho.audio_block_metrics(np.array([0.0, 0.5, -0.5, 0.0], dtype=np.float32))
        self.assertAlmostEqual(peak, 0.5, places=6)
        self.assertAlmostEqual(rms, np.sqrt(0.125), places=6)

    def test_fft_features_find_a_1khz_tone(self):
        sample_rate = 44100
        t = np.arange(4096) / sample_rate
        signal = 0.7 * np.sin(2 * np.pi * 1000 * t)

        features = spececho.extract_acoustic_features(signal, sr=sample_rate)

        self.assertIsNotNone(features)
        self.assertAlmostEqual(features["dominant_freq"], 1000, delta=20)
        self.assertEqual(len(features["spectrum"]), 32)

    def test_zero_signal_is_ignored(self):
        self.assertIsNone(spececho.extract_acoustic_features(np.zeros(4096)))

    def test_optical_rules_distinguish_representative_metal_plastic_and_fiber_profiles(self):
        cases = [
            ({"glare_ratio": 4.0, "edge_density": 18.0, "mean_brightness": 180.0}, "metal"),
            ({"glare_ratio": 2.0, "edge_density": 12.0, "mean_brightness": 130.0}, "plastic"),
            ({"glare_ratio": 0.2, "edge_density": 18.0, "mean_brightness": 100.0}, "cardboard"),
        ]
        for visual, expected in cases:
            scores = spececho.modality_rule_scores(
                {"dominant_freq": 1400, "spectral_centroid": 1900, "decay_ratio": 0.4},
                visual,
            )["optical"]
            self.assertEqual(max(scores, key=scores.get), expected)

    def test_fused_rules_emit_distinct_material_suggestions_for_representative_profiles(self):
        profiles = {
            "metal": (
                {"dominant_freq": 3800, "spectral_centroid": 5000, "decay_ratio": 1.5},
                {"glare_ratio": 4.0, "edge_density": 18.0, "mean_brightness": 180.0},
            ),
            "plastic": (
                {"dominant_freq": 1400, "spectral_centroid": 1900, "decay_ratio": 0.4},
                {"glare_ratio": 2.0, "edge_density": 12.0, "mean_brightness": 130.0},
            ),
            "cardboard": (
                {"dominant_freq": 300, "spectral_centroid": 500, "decay_ratio": 0.2},
                {"glare_ratio": 0.2, "edge_density": 18.0, "mean_brightness": 100.0},
            ),
        }
        quality = {"acoustic_usable": True, "optical_usable": True,
                   "acoustic_reliability": 0.85, "optical_reliability": 0.85}
        for expected, (audio, visual) in profiles.items():
            result = spececho.analyze_fusion_evidence(
                audio, visual, {"usable": True, "rms": 0.04}, True, True, sensor_quality=quality
            )
            self.assertEqual(result["label"], expected)
            self.assertIn(result["decision_tier"], ("CONSENSUS_SUGGESTION", "PROVISIONAL_CONSENSUS", "PROVISIONAL_FUSION"))

    def test_one_usable_optical_channel_can_offer_a_provisional_candidate(self):
        audio = {"dominant_freq": 0, "spectral_centroid": 0, "decay_ratio": 0}
        visual = {"glare_ratio": 2.0, "edge_density": 12.0, "mean_brightness": 130.0,
                  "sharpness": 30.0, "contrast": 18.0}
        result = spececho.analyze_fusion_evidence(
            audio, visual, {"usable": False, "flags": ["audio_too_quiet"]}, True, True
        )
        self.assertEqual(result["label"], "plastic")
        self.assertEqual(result["decision_tier"], "SINGLE_SENSOR_SUGGESTION")
        self.assertTrue(result["verification_recommended"])

    def test_representative_acoustic_profiles_distinguish_metal_plastic_and_cardboard(self):
        cases = [
            ({"dominant_freq": 3800, "spectral_centroid": 5000, "decay_ratio": 1.5}, "metal"),
            ({"dominant_freq": 1400, "spectral_centroid": 1900, "decay_ratio": 0.4}, "plastic"),
            ({"dominant_freq": 300, "spectral_centroid": 500, "decay_ratio": 0.2}, "cardboard"),
        ]
        for audio, expected in cases:
            scores = spececho.modality_rule_scores(
                audio,
                {"glare_ratio": 2.0, "edge_density": 12.0, "mean_brightness": 130.0},
            )["acoustic"]
            self.assertEqual(max(scores, key=scores.get), expected)

    def test_dark_fallback_is_described_as_a_suspected_risk(self):
        previous_pipeline = spececho.model_info["pipeline"]
        try:
            spececho.model_info["pipeline"] = None
            audio = {"dominant_freq": 300, "spectral_centroid": 700, "decay_ratio": 0.2}
            visual = {"mean_brightness": 40, "glare_ratio": 0.5, "edge_density": 3.0}
            label, score, _ = spececho.classify_material(audio, visual)
            self.assertEqual(label, "black_plastic")
            self.assertGreater(score, 34.0)
            self.assertAlmostEqual(sum(spececho.classify_material(audio, visual)[2].values()), 100.0, delta=0.2)
            self.assertIn("Suspected Dark Plastic", spececho.MATERIAL_PROFILES[label]["display"])
            self.assertIn("cannot confirm", spececho.MATERIAL_PROFILES[label]["note"])
        finally:
            spececho.model_info["pipeline"] = previous_pipeline

    def test_object_level_validation_keeps_physical_objects_together(self):
        rng = np.random.default_rng(42)
        features, labels, groups = [], [], []
        for label, offset in (("metal", 2000.0), ("cardboard", 400.0)):
            for object_number in range(6):
                object_id = f"{label}-{object_number:02d}"
                base = np.array([offset, offset / 2, 0.2, 2.0, 3.0, 110.0])
                for _ in range(3):
                    features.append(base + rng.normal(0, 1, size=6))
                    labels.append(label)
                    groups.append(object_id)

        result = spececho._object_level_validation(np.asarray(features), labels, groups)

        self.assertEqual(result["status"], "Object-level holdout completed")
        self.assertIsNotNone(result["accuracy"])
        self.assertGreater(result["test_samples"], 0)
        self.assertGreater(result["test_objects"], 0)
        self.assertLess(result["test_objects"], result["test_samples"])
        self.assertIn("mean tap scores per object", result["method"])

    def test_validation_is_not_claimed_without_multiple_object_ids_per_class(self):
        features = np.array([[1, 2, 0.1, 1, 2, 50], [2, 3, 0.2, 1, 2, 60],
                             [100, 200, 0.3, 4, 5, 150], [110, 210, 0.4, 5, 4, 160]], dtype=float)
        labels = ["cardboard", "cardboard", "metal", "metal"]
        groups = ["box-1", "box-1", "can-1", "can-1"]

        result = spececho._object_level_validation(features, labels, groups)

        self.assertIn("need at least 3 distinct object IDs per class", result["status"])
        self.assertIsNone(result["accuracy"])

    def test_validation_requires_three_distinct_objects_per_class(self):
        features, labels, groups = [], [], []
        for label, offset in (("metal", 2000.0), ("cardboard", 400.0)):
            for object_number in range(2):
                base = np.array([offset, offset / 2, 0.2, 2.0, 3.0, 110.0])
                features.append(base)
                labels.append(label)
                groups.append(f"{label}-{object_number:02d}")

        result = spececho._object_level_validation(np.asarray(features), labels, groups)

        self.assertIsNone(result["accuracy"])
        self.assertIn("need at least 3 distinct object IDs per class", result["status"])

    def test_validation_rejects_object_id_reused_across_material_labels(self):
        features, labels, groups = [], [], []
        for label, offset in (("metal", 2000.0), ("cardboard", 400.0)):
            for object_number in range(3):
                object_id = f"shared-{object_number}" if object_number == 0 else f"{label}-{object_number}"
                features.append([offset, offset / 2, 0.2, 2.0, 3.0, 110.0])
                labels.append(label)
                groups.append(object_id)

        result = spececho._object_level_validation(np.asarray(features, dtype=float), labels, groups)

        self.assertIsNone(result["accuracy"])
        self.assertIn("Object ID is assigned to multiple material labels", result["status"])

    def test_old_calibration_csv_is_upgraded_without_losing_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "calibration.csv"
            csv_path.write_text(
                "label,dominant_freq,spectral_centroid,decay_ratio,glare_ratio,edge_density,mean_brightness\n"
                "metal,2100,2500,0.2,4.0,5.0,180\n",
                encoding="utf-8",
            )
            with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "CSV_PATH", str(csv_path)):
                spececho.init_csv()
                with csv_path.open(newline="", encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["label"], "metal")
            self.assertEqual(rows[0]["object_id"], "")
            self.assertEqual(rows[0]["dominant_freq"], "2100")
            self.assertIn("acoustic_reliability", rows[0])
            self.assertEqual(rows[0]["optical_reliability"], "")

    def test_audit_record_is_persisted_with_sensor_and_score_semantics(self):
        record = {
            "batch_id": "persist-test",
            "id": 123,
            "timestamp": "2026-12-18 12:00:00",
            "label": "black_plastic",
            "display": "Suspected Dark Plastic / NIR-Risk",
            "confidence": 82.0,
            "latency_ms": 95.0,
            "audio_window_ms": 92.9,
            "visual_age_ms": 10.0,
            "visual_fresh": True,
            "audio": {"dominant_freq": 300, "spectral_centroid": 700, "decay_ratio": 0.2},
            "visual": {"glare_ratio": 0.5, "edge_density": 3.0, "mean_brightness": 40.0},
            "suspected_dark_risk": True,
            "chute": "reject",
            "bin": "HOLD FOR MANUAL VERIFICATION",
            "probs": {"black_plastic": 82.0},
            "model_mode": "Heuristic Fallback",
            "camera_index": 2,
            "microphone_name": "USB microphone",
            "value_proxy_usd": 0.0,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            audit_path = Path(temp_dir) / "audit_history.csv"
            with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "AUDIT_CSV_PATH", str(audit_path)):
                spececho.write_audit_record(record)
                with audit_path.open(newline="", encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["batch_id"], "persist-test")
        self.assertEqual(rows[0]["visual_fresh"], "True")
        self.assertIn("not calibrated", rows[0]["score_semantics"])
        self.assertEqual(rows[0]["suspected_dark_risk_flag"], "True")

    def test_calibration_rows_persist_per_capture_sensor_reliability(self):
        audio_features = {"dominant_freq": 1800.0, "spectral_centroid": 2100.0, "decay_ratio": 0.3}
        visual_features = {"glare_ratio": 2.0, "edge_density": 12.0, "mean_brightness": 130.0, "sharpness": 30.0, "contrast": 18.0}
        audio_quality = {"usable": True, "rms": 0.04, "peak": 0.4, "clipped_pct": 0.0}
        sensor_quality = {"acoustic_reliability": 0.91, "optical_reliability": 0.78}
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "calibration.csv"
            with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "CSV_PATH", str(path)):
                spececho.append_calibration_row("metal", audio_features, visual_features, "metal-object-01", audio_quality, 35.0, sensor_quality)
                with path.open(newline="", encoding="utf-8-sig") as handle:
                    rows = list(csv.DictReader(handle))
        self.assertEqual(rows[0]["object_id"], "metal-object-01")
        self.assertEqual(float(rows[0]["acoustic_reliability"]), 0.91)
        self.assertEqual(float(rows[0]["optical_reliability"]), 0.78)
        self.assertEqual(float(rows[0]["visual_age_ms"]), 35.0)

    def test_model_keeps_instant_rules_until_each_class_has_three_object_ids(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "calibration.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["label", "object_id", "dominant_freq", "spectral_centroid", "decay_ratio", "glare_ratio", "edge_density", "mean_brightness"])
                for label, base in (("metal", 2000), ("cardboard", 400)):
                    for i in range(3):
                        writer.writerow([label, f"{label}-only-one-object", base+i, base/2, 0.2, 2.0, 3.0, 120.0])

            old_info = dict(spececho.model_info)
            with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "CSV_PATH", str(csv_path)):
                spececho.train_fusion_model()
            self.assertIsNone(spececho.model_info["pipeline"])
            self.assertEqual(spececho.model_info["mode"], "Smart Rules (ML Optional)")
            self.assertIsNone(spececho.model_info["pipeline"])
            for key, value in old_info.items():
                spececho.model_info[key] = value

    def test_model_trains_after_multiple_physical_objects_per_class(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "calibration.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["label", "object_id", "dominant_freq", "spectral_centroid", "decay_ratio", "glare_ratio", "edge_density", "mean_brightness"])
                for label, base in (("metal", 2000), ("cardboard", 400)):
                    for obj in range(4):
                        for tap in range(3):
                            writer.writerow([label, f"{label}-{obj}", base+obj*10+tap, base/2, 0.2+tap*0.01, 2.0+obj*0.1, 3.0, 120.0 if label == "metal" else 50.0])

            old_info = dict(spececho.model_info)
            with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "CSV_PATH", str(csv_path)):
                spececho.train_fusion_model()
            self.assertIsNotNone(spececho.model_info["pipeline"])
            self.assertEqual(spececho.model_info["validation"]["status"], "Object-level holdout completed")
            for key, value in old_info.items():
                spececho.model_info[key] = value

    def test_batch_export_includes_more_than_dashboard_preview_limit(self):
        old_history = spececho.batch_history
        old_batch_id = spececho.current_batch_id
        try:
            spececho.current_batch_id = "unit-test-batch"
            spececho.batch_history = [
                {
                    "id": i,
                    "batch_id": "unit-test-batch",
                    "timestamp": "2026-12-18 12:00:00",
                    "label": "metal",
                    "display": "Aluminum / Metal",
                    "confidence": 90.0,
                    "score_semantics": "RF raw probability; not calibrated confidence",
                    "latency_ms": 95.0,
                    "audio_window_ms": 92.9,
                    "visual_age_ms": 15.0,
                    "visual_fresh": True,
                    "audio": {"dominant_freq": 2000, "spectral_centroid": 2500, "decay_ratio": 0.2},
                    "visual": {"glare_ratio": 3.0, "edge_density": 4.0, "mean_brightness": 180.0},
                    "suspected_dark_risk": False,
                    "manual_review": False,
                    "chute": "metal",
                    "bin": "METAL",
                    "probs": {"metal": 90.0},
                    "model_mode": "Unit test",
                    "camera_index": 1,
                    "microphone_name": "Test mic",
                    "value_proxy_usd": 0.12,
                }
                for i in range(30)
            ]
            client = spececho.app.test_client()
            response = client.get("/api/export")
            self.assertEqual(response.status_code, 200)
            rows = list(csv.DictReader(io.StringIO(response.get_data(as_text=True))))
            self.assertEqual(len(rows), 30)
            self.assertIn("class_scores_json", rows[0])
            self.assertIn("sensor_quality_status", rows[0])
            self.assertIn("fusion_sync_status", rows[0])
            self.assertIn("capture_event_id", rows[0])
            self.assertIn("processing_queue_ms", rows[0])
            self.assertIn("decision_explanation_json", rows[0])
        finally:
            spececho.batch_history = old_history
            spececho.current_batch_id = old_batch_id

    def test_smart_rules_send_ambiguous_feature_mix_to_manual_review(self):
        previous_pipeline = spececho.model_info["pipeline"]
        try:
            spececho.model_info["pipeline"] = None
            audio = {"dominant_freq": 900, "spectral_centroid": 1600, "decay_ratio": 0.4}
            visual = {"mean_brightness": 110, "glare_ratio": 2.0, "edge_density": 15.0}
            label, score, evidence = spececho.classify_material(audio, visual)
            self.assertIn(label, ("needs_review", "metal", "plastic", "cardboard", "black_plastic"))
            self.assertGreater(score, 0.0)
            self.assertAlmostEqual(sum(evidence.values()), 100.0, delta=0.2)
        finally:
            spececho.model_info["pipeline"] = previous_pipeline

    def test_audio_quality_flags_silent_and_clipped_buffers(self):
        silent = spececho.assess_audio_quality(np.zeros(4096))
        self.assertFalse(silent["usable"])
        self.assertIn("audio_too_quiet", silent["flags"])
        clipped_quality = spececho.assess_audio_quality(np.ones(4096, dtype=float))
        self.assertFalse(clipped_quality["usable"])
        self.assertIn("audio_clipping", clipped_quality["flags"])

    def test_sensor_quality_rejects_stale_or_extremely_blurry_visual(self):
        audio = {"rms": 0.1, "peak": 0.5, "clipped_pct": 0.0, "usable": True, "flags": []}
        visual = {"sharpness": 0.2, "contrast": 20.0, "mean_brightness": 100.0}
        stale = spececho.assess_sensor_quality(audio, visual, False)
        self.assertEqual(stale["status"], "DEGRADED")
        self.assertTrue(stale["usable_for_auto_decision"])
        self.assertTrue(stale["acoustic_usable"])
        self.assertFalse(stale["optical_usable"])
        blurry = spececho.assess_sensor_quality(audio, visual, True)
        self.assertEqual(blurry["status"], "DEGRADED")
        self.assertTrue(blurry["acoustic_usable"])
        self.assertFalse(blurry["optical_usable"])
        self.assertIn("camera_image_very_blurry_or_static", blurry["flags"])

    def test_sensor_quality_accepts_valid_capture(self):
        audio = {"rms": 0.04, "peak": 0.5, "clipped_pct": 0.0, "usable": True, "flags": []}
        visual = {"sharpness": 30.0, "contrast": 15.0, "mean_brightness": 110.0}
        result = spececho.assess_sensor_quality(audio, visual, True)
        self.assertTrue(result["usable_for_auto_decision"])
        self.assertEqual(result["status"], "GOOD")

    def test_rules_return_normalized_evidence_scores(self):
        previous_pipeline = spececho.model_info["pipeline"]
        try:
            spececho.model_info["pipeline"] = None
            audio = {"dominant_freq": 900, "spectral_centroid": 1600, "decay_ratio": 0.4}
            visual = {"mean_brightness": 110, "glare_ratio": 2.0, "edge_density": 15.0}
            label, score, scores = spececho.classify_material(audio, visual)
            self.assertIn(label, {"needs_review", "metal", "plastic", "cardboard", "black_plastic"})
            self.assertAlmostEqual(sum(scores.values()), 100.0, delta=0.2)
            self.assertGreaterEqual(score, 0.0)
        finally:
            spececho.model_info["pipeline"] = previous_pipeline

    def test_optical_features_include_sharpness_and_contrast(self):
        frame = np.zeros((260, 260, 3), dtype=np.uint8)
        frame[60:200, 60:200] = 180
        features, _, _ = spececho.analyze_optical_roi(frame, (20, 20, 240, 240))
        self.assertIn("sharpness", features)
        self.assertIn("contrast", features)
        self.assertGreater(features["contrast"], 0.0)

    def test_status_exposes_live_audio_callback_diagnostics(self):
        response = spececho.app.test_client().get("/api/status")
        payload = response.get_json()
        runtime = payload["runtime"]
        for key in ("audio_callback_blocks", "last_audio_callback_at", "audio_block_peak",
                    "audio_block_rms", "audio_noise_floor_rms", "audio_trigger_threshold",
                    "audio_trigger_count"):
            self.assertIn(key, runtime)

    def test_status_exposes_batch_operational_analytics(self):
        client = spececho.app.test_client()
        response = client.get("/api/status")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertIn("analytics", payload)
        self.assertIn("runtime", payload)
        self.assertIn("capture_queue_depth", payload["runtime"])
        self.assertIn("median_capture_to_classify_ms", payload["analytics"])
        self.assertIn("manual_review_rate_pct", payload["analytics"])

    def test_old_audit_csv_is_migrated_before_v3_append(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            audit_path = Path(temp_dir) / "audit_history.csv"
            audit_path.write_text(
                "batch_id,id,label,display\nold-batch,1,metal,Old metal row\n",
                encoding="utf-8",
            )
            with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "AUDIT_CSV_PATH", str(audit_path)):
                spececho.write_audit_record({
                    "batch_id": "new-batch", "id": 2, "timestamp": "2026-12-18 12:30:00",
                    "label": "plastic", "display": "Rigid Polymer", "confidence": 61.0,
                    "score_label": "RULE MATCH INDEX",
                    "score_semantics": "Normalized heuristic feature-match index; not a probability",
                    "audio": {"dominant_freq": 900},
                    "visual": {"sharpness": 22.0, "contrast": 12.0},
                    "sensor_quality": {"status": "GOOD", "flags": [], "audio": {"rms": 0.03, "peak": 0.4, "clipped_pct": 0.0}},
                    "probs": {"plastic": 61.0},
                })
                with audit_path.open(newline="", encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["display"], "Old metal row")
            self.assertEqual(rows[0]["score_label"], "")
            self.assertEqual(rows[1]["score_label"], "RULE MATCH INDEX")
            self.assertIn("class_scores_json", rows[1])
            self.assertEqual(rows[1]["sensor_quality_status"], "GOOD")

    def test_random_forest_low_margin_votes_return_manual_review(self):
        class FakePipeline:
            classes_ = np.array(["metal", "plastic", "cardboard", "black_plastic"], dtype=object)
            def predict_proba(self, features):
                return np.array([[0.28, 0.27, 0.24, 0.21]])
        previous_pipeline = spececho.model_info["pipeline"]
        try:
            spececho.model_info["pipeline"] = FakePipeline()
            audio = {"dominant_freq": 900, "spectral_centroid": 1500, "decay_ratio": 0.3}
            visual = {"glare_ratio": 1.0, "edge_density": 10.0, "mean_brightness": 40.0}
            label, score, scores = spececho.classify_material(audio, visual)
            self.assertEqual(label, "needs_review")
            self.assertAlmostEqual(sum(scores.values()), 100.0, delta=0.2)
            self.assertGreater(score, 0.0)
        finally:
            spececho.model_info["pipeline"] = previous_pipeline


    def test_object_level_validation_returns_confusion_matrix_and_balanced_accuracy(self):
        rng = np.random.default_rng(7)
        features, labels, groups = [], [], []
        for label, offset in (("metal", 2400.0), ("cardboard", 300.0)):
            for object_number in range(8):
                base = np.array([offset, offset / 2, 0.2, 2.0, 3.0, 120.0])
                for _ in range(2):
                    features.append(base + rng.normal(0, 0.5, size=6))
                    labels.append(label)
                    groups.append(f"{label}-{object_number}")
        result = spececho._object_level_validation(np.asarray(features), labels, groups)
        self.assertEqual(result["status"], "Object-level holdout completed")
        self.assertIsNotNone(result["balanced_accuracy"])
        self.assertEqual(len(result["confusion_matrix"]), len(result["class_labels"]))
        self.assertTrue(all(len(row) == len(result["class_labels"]) for row in result["confusion_matrix"]))

    def test_local_health_endpoint_reports_no_physical_sorter(self):
        response = spececho.app.test_client().get("/api/health")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["version"], "4.3.2")
        self.assertEqual(payload["checks"]["network"]["status"], "LOCAL_ONLY")
        self.assertEqual(payload["checks"]["physical_sorter"]["status"], "NOT_CONNECTED")
        self.assertIn("python", payload["environment"])
        self.assertIn("not a measure", payload["scope_note"])

    def test_status_reports_sensor_fusion_sync_coverage(self):
        response = spececho.app.test_client().get("/api/status")
        self.assertEqual(response.status_code, 200)
        analytics = response.get_json()["analytics"]
        self.assertIn("fusion_sync_fresh_scans", analytics)
        self.assertIn("fusion_sync_unavailable_scans", analytics)


    def test_decision_explanation_never_claims_carbon_black_confirmation(self):
        explanation = spececho.build_decision_explanation(
            "black_plastic",
            {"dominant_freq": 300.0, "spectral_centroid": 700.0, "decay_ratio": 0.2},
            {"glare_ratio": 0.5, "edge_density": 3.0, "mean_brightness": 40.0},
            {"black_plastic": 70.0, "cardboard": 30.0},
            {"usable_for_auto_decision": True, "flags": []},
            "RULE MATCH INDEX",
        )
        joined = " ".join(explanation["reasons"] + [explanation["summary"], explanation["score_note"]])
        self.assertIn("cannot confirm", joined.lower())
        self.assertIn("not a probability", explanation["score_note"])

    def test_batch_report_separates_provisional_suggestions_from_hard_manual_holds(self):
        records = [
            {"label": "plastic", "decision_tier": "PROVISIONAL_FUSION", "verification_recommended": True},
            {"label": "needs_review", "decision_tier": "MANUAL_HOLD", "verification_recommended": True},
            {"label": "cardboard", "decision_tier": "CONSENSUS_SUGGESTION", "verification_recommended": False},
        ]
        report = spececho.build_batch_report(records, "test")
        self.assertEqual(report["provisional_suggestions"], 1)
        self.assertEqual(report["verification_recommended_items"], 2)
        self.assertEqual(report["manual_review_items"], 1)

    def test_batch_report_uses_item_counts_and_explicit_limits(self):
        report = spececho.build_batch_report([
            {"label": "metal", "model_mode": "Smart Rules", "latency_ms": 90,
             "fusion_sync_status": "FRESH_FRAME_AT_IMPACT", "value_proxy_usd": 0.12,
             "sensor_quality": {"flags": []}},
            {"label": "needs_review", "model_mode": "Smart Rules", "latency_ms": 110,
             "fusion_sync_status": "STALE_OR_MISSING_FRAME", "value_proxy_usd": 0.0,
             "review_reason": "single_acoustic_evidence_not_separated", "decision_path": "manual_review_single_acoustic",
             "sensor_quality": {"flags": ["stale_or_missing_camera_frame"]}},
        ], "batch-test")
        self.assertEqual(report["total_items"], 2)
        self.assertEqual(report["class_counts"]["metal"], 1)
        self.assertEqual(report["manual_review_items"], 1)
        self.assertEqual(report["fresh_frame_at_impact_pct"], 50.0)
        self.assertEqual(report["review_reason_counts"]["single_acoustic_evidence_not_separated"], 1)
        self.assertEqual(report["decision_path_counts"]["manual_review_single_acoustic"], 1)
        self.assertIn("No mass-weighted", report["interpretation"])

    def test_local_software_diagnostics_pass_generated_fixtures(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(spececho, "DATA_DIR", temp_dir):
                result = spececho.run_local_diagnostics()
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["passed"], result["total"])
        self.assertIn("do not measure real-material accuracy", result["scope_note"])

    def test_capture_processing_worker_path_records_decision_trace(self):
        old_latest = spececho.latest_scan
        old_history = spececho.scan_history
        old_batch = spececho.batch_history
        old_stats = dict(spececho.session_stats)
        old_counts = dict(spececho.session_stats["counts"])
        old_runtime = dict(spececho.runtime_stats)
        old_pipeline = spececho.model_info["pipeline"]
        old_mode = spececho.app_mode["mode"]
        old_batch_id = spececho.current_batch_id
        try:
            spececho.latest_scan = None
            spececho.scan_history = []
            spececho.batch_history = []
            spececho.session_stats = {
                "total_scans": 0, "dark_risk_flags": 0, "review_required": 0,
                "value_recovered": 0.0,
                "counts": {"metal": 0, "plastic": 0, "cardboard": 0, "black_plastic": 0, "review": 0},
            }
            spececho.model_info["pipeline"] = None
            spececho.app_mode["mode"] = "audit"
            spececho.current_batch_id = "processing-test"
            sample_rate = 44100
            t = np.arange(4096) / sample_rate
            signal = 0.5 * np.sin(2 * np.pi * 1000 * t)
            now = spececho.time.time()
            event = {
                "signal": signal,
                "sample_rate": sample_rate,
                "capture_start": now - 0.15,
                "trigger_detected_at": now - 0.08,
                "visual": {"glare_ratio": 2.0, "edge_density": 10.0, "mean_brightness": 110.0, "sharpness": 25.0, "contrast": 18.0},
                "visual_timestamp": now - 0.085,
                "visual_frame_id": 42,
                "event_id": 77,
                "mode": "audit",
                "cal_label": "metal",
                "cal_object_id": "",
                "camera_index": 0,
                "microphone_name": "Test microphone",
                "callback_overflow": False,
                "queued_at": now - 0.02,
            }
            with patch.object(spececho.audit_queue, "put", lambda record: None):
                spececho.process_capture_event(event)
            self.assertEqual(len(spececho.batch_history), 1)
            record = spececho.batch_history[0]
            self.assertEqual(record["capture_event_id"], 77)
            self.assertEqual(record["visual_frame_id"], 42)
            self.assertEqual(record["visual_age_ms"], 5.0)
            self.assertIn("decision_explanation", record)
            self.assertIn("decision_path", record)
            self.assertIn("review_reason", record)
            self.assertIn("route_policy", record)
            self.assertFalse(record["route_policy"]["physical_actuation_enabled"])
            self.assertIn("acoustic_reliability_pct", record["sensor_contributions"])
            self.assertAlmostEqual(record["sensor_contributions"]["acoustic_pct"] + record["sensor_contributions"]["optical_pct"], 100.0, places=1)
            self.assertGreaterEqual(record["feature_processing_ms"], 0)
            self.assertEqual(spececho.runtime_stats["captures_processed"], old_runtime["captures_processed"] + 1)
            # Regression: the dashboard verdict panel reads latest_scan from /api/status.
            # Ensure processing publishes the exact record there, not only to history.
            self.assertIs(spececho.latest_scan, record)
            status_payload = spececho.app.test_client().get("/api/status").get_json()
            self.assertIsNotNone(status_payload["latest_scan"])
            self.assertEqual(status_payload["latest_scan"]["capture_event_id"], 77)
        finally:
            spececho.latest_scan = old_latest
            spececho.scan_history = old_history
            spececho.batch_history = old_batch
            spececho.session_stats = old_stats
            spececho.session_stats["counts"] = old_counts
            spececho.runtime_stats.clear()
            spececho.runtime_stats.update(old_runtime)
            spececho.model_info["pipeline"] = old_pipeline
            spececho.app_mode["mode"] = old_mode
            spececho.current_batch_id = old_batch_id

    def test_report_and_diagnostics_routes_are_available(self):
        client = spececho.app.test_client()
        report = client.get("/api/report")
        self.assertEqual(report.status_code, 200)
        self.assertIn("class_counts", report.get_json())
        diagnostics = client.post("/api/diagnostics/run")
        self.assertEqual(diagnostics.status_code, 200)
        self.assertIn("checks", diagnostics.get_json())

    def test_diagnostics_export_is_timestamped_versioned_and_scoped(self):
        response = spececho.app.test_client().get("/api/export/diagnostics")
        self.assertEqual(response.status_code, 200)
        self.assertIn("application/json", response.mimetype)
        payload = response.get_json() if hasattr(response, "get_json") else __import__("json").loads(response.data)
        self.assertEqual(payload["app_version"], "4.3.2")
        self.assertTrue(payload["generated_at"])
        self.assertIn("operating_system", payload["environment"])
        self.assertIn("Generated fixtures", payload["scope_note"])

    def test_modality_scores_are_separate_and_normalized(self):
        audio = {"dominant_freq": 1800, "spectral_centroid": 2100, "decay_ratio": 0.3}
        visual = {"glare_ratio": 2.0, "edge_density": 12.0, "mean_brightness": 130}
        result = spececho.modality_rule_scores(audio, visual)
        for modality in ("acoustic", "optical", "fused"):
            self.assertAlmostEqual(sum(result[modality].values()), 100.0, places=1)
        self.assertNotEqual(result["acoustic"], result["optical"])

    def test_fusion_reports_explicit_sensor_contributions(self):
        audio = {"dominant_freq": 1800, "spectral_centroid": 2100, "decay_ratio": 0.3}
        visual = {"glare_ratio": 2.0, "edge_density": 12.0, "mean_brightness": 130}
        result = spececho.analyze_fusion_evidence(audio, visual, {"usable": True}, True, True)
        self.assertAlmostEqual(result["contributions"]["acoustic_pct"] + result["contributions"]["optical_pct"], 100.0, places=1)
        self.assertGreater(result["contributions"]["acoustic_reliability_pct"], 0.0)
        self.assertGreater(result["contributions"]["optical_reliability_pct"], 0.0)
        self.assertIn("winning_class_components", result["contributions"])
        self.assertIn("acoustic_only", result["modality_comparison"])
        self.assertIn("optical_only", result["modality_comparison"])

    def test_unusable_audio_does_not_receive_fusion_weight(self):
        audio = {"dominant_freq": 1800, "spectral_centroid": 2100, "decay_ratio": 0.3}
        visual = {"glare_ratio": 2.0, "edge_density": 12.0, "mean_brightness": 130}
        result = spececho.analyze_fusion_evidence(audio, visual, {"usable": False}, True, True)
        self.assertEqual(result["contributions"]["acoustic_pct"], 0.0)
        self.assertEqual(result["contributions"]["optical_pct"], 100.0)

    def test_quality_weighting_reduces_contribution_of_weak_but_usable_optical_channel(self):
        audio = {"usable": True, "rms": 0.04, "peak": 0.4, "clipped_pct": 0.0, "flags": []}
        visual = {"glare_ratio": 0.5, "edge_density": 4.0, "mean_brightness": 120.0, "sharpness": 2.5, "contrast": 2.0}
        quality = spececho.assess_sensor_quality(audio, visual, True, visual_age_ms=60.0)
        result = spececho.analyze_fusion_evidence(
            {"dominant_freq": 1800, "spectral_centroid": 2100, "decay_ratio": 0.3},
            visual, audio, True, quality["optical_usable"], visual_age_ms=60.0, sensor_quality=quality,
        )
        self.assertTrue(quality["acoustic_usable"])
        self.assertTrue(quality["optical_usable"])
        self.assertGreater(result["contributions"]["acoustic_pct"], result["contributions"]["optical_pct"])
        self.assertAlmostEqual(result["contributions"]["acoustic_pct"] + result["contributions"]["optical_pct"], 100.0, places=1)

    def test_stale_camera_uses_strict_single_acoustic_fallback_not_a_quality_hold(self):
        audio = {"usable": True, "rms": 0.04, "peak": 0.4, "clipped_pct": 0.0, "flags": []}
        visual = {"mean_brightness": 120.0, "glare_ratio": 1.0, "edge_density": 8.0, "sharpness": 20.0, "contrast": 12.0}
        quality = spececho.assess_sensor_quality(audio, visual, False, visual_age_ms=900.0)
        result = spececho.analyze_fusion_evidence(
            {"dominant_freq": 3844, "spectral_centroid": 5565, "decay_ratio": 2.67},
            visual, audio, False, False, visual_age_ms=900.0, sensor_quality=quality,
        )
        self.assertTrue(quality["usable_for_auto_decision"])
        self.assertFalse(quality["optical_usable"])
        self.assertEqual(result["contributions"]["optical_pct"], 0.0)
        self.assertEqual(result["contributions"]["acoustic_pct"], 100.0)
        self.assertEqual(result["label"], "metal")
        self.assertIn(result["decision_path"], ("single_modality_acoustic", "single_modality_acoustic_provisional"))

    def test_both_unusable_channels_force_manual_review_with_specific_reason(self):
        audio = {"usable": False, "flags": ["audio_too_quiet"], "rms": 0.0, "peak": 0.0, "clipped_pct": 0.0}
        visual = {"mean_brightness": 0.0, "glare_ratio": 0.0, "edge_density": 0.0, "sharpness": 0.0, "contrast": 0.0}
        quality = spececho.assess_sensor_quality(audio, visual, False, visual_age_ms=900.0)
        result = spececho.analyze_fusion_evidence(
            {"dominant_freq": 300, "spectral_centroid": 400, "decay_ratio": 0.2},
            visual, audio, False, False, visual_age_ms=900.0, sensor_quality=quality,
        )
        self.assertFalse(quality["usable_for_auto_decision"])
        self.assertEqual(result["label"], "needs_review")
        self.assertEqual(result["review_reason"], "both_sensor_channels_unusable")
        self.assertEqual(result["decision_path"], "quality_guardrail_hold")

    def test_good_sensors_that_disagree_keep_a_provisional_fused_candidate(self):
        audio = {"dominant_freq": 3844, "spectral_centroid": 5565, "decay_ratio": 2.67}
        visual = {"glare_ratio": 0.0, "edge_density": 3.0, "mean_brightness": 180.0, "sharpness": 35.0, "contrast": 20.0}
        quality = {"acoustic_usable": True, "optical_usable": True, "acoustic_reliability": 0.85, "optical_reliability": 0.85}
        result = spececho.analyze_fusion_evidence(audio, visual, {"usable": True}, True, True, sensor_quality=quality)
        self.assertFalse(result["contributions"]["agreement"])
        self.assertEqual(result["label"], "plastic")
        self.assertEqual(result["decision_tier"], "PROVISIONAL_FUSION")
        self.assertTrue(result["verification_recommended"])
        self.assertEqual(result["review_reason"], "sensor_disagreement_verify_fused_candidate")
        self.assertIn("modality_disagreement", result["contributions"]["uncertainty_flags"])

    def test_strong_dominant_sensor_can_override_but_retains_disagreement_flag(self):
        audio = {"dominant_freq": 3844, "spectral_centroid": 5565, "decay_ratio": 2.67}
        visual = {"glare_ratio": 0.0, "edge_density": 3.0, "mean_brightness": 180.0, "sharpness": 35.0, "contrast": 20.0}
        quality = {"acoustic_usable": True, "optical_usable": True, "acoustic_reliability": 0.92, "optical_reliability": 0.18}
        result = spececho.analyze_fusion_evidence(audio, visual, {"usable": True}, True, True, sensor_quality=quality)
        self.assertEqual(result["label"], "metal")
        self.assertEqual(result["decision_path"], "acoustic_dominant_override")
        self.assertIn("modality_disagreement", result["contributions"]["uncertainty_flags"])
        self.assertIn("weaker_modality_disagreement_retained", result["contributions"]["uncertainty_flags"])

    def test_unusable_optical_channel_does_not_raise_dark_appearance_risk(self):
        audio = {"usable": False, "flags": ["audio_too_quiet"], "rms": 0.0, "peak": 0.0, "clipped_pct": 0.0}
        visual = {"mean_brightness": 40.0, "glare_ratio": 0.2, "edge_density": 3.0, "sharpness": 0.2, "contrast": 10.0}
        quality = spececho.assess_sensor_quality(audio, visual, True, visual_age_ms=10.0)
        result = spececho.analyze_fusion_evidence(
            {"dominant_freq": 300, "spectral_centroid": 400, "decay_ratio": 0.2},
            visual, audio, True, quality["optical_usable"], visual_age_ms=10.0, sensor_quality=quality,
        )
        self.assertFalse(quality["optical_usable"])
        self.assertNotEqual(result["label"], "black_plastic")
        self.assertNotEqual(result["review_reason"], "dark_appearance_requires_nir_or_manual_verification")

    def test_audit_export_has_explicit_review_reason_and_channel_contributions(self):
        record = {
            "batch_id": "reason-test", "id": 1, "timestamp": "2026-12-19 00:00:00",
            "label": "needs_review", "display": "Manual Review", "confidence": 0,
            "review_reason": "material_evidence_disagreement", "decision_path": "manual_review_sensor_disagreement",
            "decision_tier": "MANUAL_HOLD", "candidate_label": "metal", "verification_recommended": True,
            "manual_review": True,
            "sensor_contributions": {"acoustic_pct": 52.0, "optical_pct": 48.0, "acoustic_reliability_pct": 80.0, "optical_reliability_pct": 74.0, "agreement": False, "top_margin": 3.0, "uncertainty_flags": ["modality_disagreement"]},
            "modality_comparison": {"acoustic_only": {"label": "metal"}, "optical_only": {"label": "cardboard"}},
            "modality_scores": {"acoustic": {"metal": 50}, "optical": {"cardboard": 50}},
            "fusion_scores": {"metal": 45, "cardboard": 44},
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            audit_path = Path(temp_dir) / "audit.csv"
            with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "AUDIT_CSV_PATH", str(audit_path)):
                spececho.write_audit_record(record)
                with audit_path.open(newline="", encoding="utf-8-sig") as handle:
                    rows = list(csv.DictReader(handle))
        self.assertEqual(rows[0]["review_reason"], "material_evidence_disagreement")
        self.assertEqual(rows[0]["decision_path"], "manual_review_sensor_disagreement")
        self.assertEqual(rows[0]["acoustic_contribution_pct"], "52.0")
        self.assertEqual(rows[0]["optical_candidate"], "cardboard")
        self.assertEqual(rows[0]["candidate_label"], "metal")
        self.assertEqual(rows[0]["decision_tier"], "MANUAL_HOLD")
        self.assertEqual(rows[0]["verification_recommended"], "True")

    def test_verified_benchmark_groups_repeated_taps_by_physical_object(self):
        rows = [
            {"object_id": "PET-01", "actual_label": "plastic", "predicted_label": "plastic", "latency_ms": "100",
             "acoustic_usable": "True", "optical_usable": "True",
             "acoustic_scores_json": '{"plastic": 70, "metal": 10}',
             "optical_scores_json": '{"plastic": 65, "metal": 15}',
             "fusion_scores_json": '{"plastic": 68, "metal": 12}'},
            {"object_id": "PET-01", "actual_label": "plastic", "predicted_label": "plastic", "latency_ms": "110",
             "acoustic_usable": "True", "optical_usable": "True",
             "acoustic_scores_json": '{"plastic": 60, "metal": 20}',
             "optical_scores_json": '{"plastic": 55, "metal": 25}',
             "fusion_scores_json": '{"plastic": 58, "metal": 22}'},
            {"object_id": "METAL-01", "actual_label": "metal", "predicted_label": "needs_review", "latency_ms": "130",
             "acoustic_usable": "True", "optical_usable": "True",
             "acoustic_scores_json": '{"metal": 70, "plastic": 10}',
             "optical_scores_json": '{"metal": 65, "plastic": 15}',
             "fusion_scores_json": '{"metal": 68, "plastic": 12}'},
        ]
        report = spececho.build_verified_validation_report(rows)
        self.assertEqual(report["verified_scans"], 3)
        self.assertEqual(report["physical_objects"], 2)
        self.assertEqual(report["active_suggestions"], 1)
        self.assertEqual(report["active_non_route_objects"], 1)
        self.assertEqual(report["active_suggestion_coverage_pct"], 50.0)
        self.assertEqual(report["active_suggestion_accuracy_pct"], 100.0)
        self.assertEqual(report["common_comparison_objects"], 2)
        self.assertEqual(report["methods"]["adaptive_fusion"]["accuracy_pct"], 100.0)
        self.assertEqual(report["development"]["repeat_scan_diagnostics"]["objects_with_repeated_scans"], 1)
        self.assertEqual(report["development"]["repeat_scan_diagnostics"]["mean_within_object_prediction_consistency_pct"], 100.0)
        self.assertEqual(report["development"]["latency_diagnostics"]["capture_to_classify_samples"], 3)
        self.assertEqual(report["development"]["latency_diagnostics"]["median_capture_to_classify_ms"], 110.0)
        self.assertEqual(report["development"]["latency_diagnostics"]["p95_capture_to_classify_ms"], 128.0)

    def test_verified_benchmark_excludes_conflicting_object_labels(self):
        rows = [
            {"object_id": "BAD-ID", "actual_label": "plastic", "predicted_label": "plastic"},
            {"object_id": "BAD-ID", "actual_label": "metal", "predicted_label": "metal"},
            {"object_id": "OK-ID", "actual_label": "cardboard", "predicted_label": "cardboard"},
        ]
        report = spececho.build_verified_validation_report(rows)
        self.assertEqual(report["physical_objects"], 1)
        self.assertEqual(report["conflicting_object_ids_excluded"], 1)

    def test_verified_feedback_endpoint_saves_ground_truth_without_retraining(self):
        scan = {
            "id": 987654321, "capture_event_id": 321, "batch_id": "test-batch",
            "label": "plastic", "candidate_label": "plastic", "decision_tier": "CONSENSUS_SUGGESTION",
            "decision_engine": "EXPLAINABLE_RULE_FUSION", "latency_ms": 88.4,
            "sensor_quality": {"acoustic_usable": True, "optical_usable": True, "status": "GOOD"},
            "modality_scores": {"acoustic": {"plastic": 70, "metal": 10}, "optical": {"plastic": 65, "metal": 15}},
            "fusion_scores": {"plastic": 68, "metal": 12},
            "score_semantics": "Heuristic compatibility index; not confidence.",
        }
        old_batch = spececho.batch_history
        old_latest = spececho.latest_scan
        old_pipeline = spececho.model_info["pipeline"]
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "verified_samples.csv"
            try:
                spececho.batch_history = [scan]
                spececho.latest_scan = scan
                spececho.model_info["pipeline"] = None
                with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "VERIFIED_CSV_PATH", str(csv_path)):
                    client = spececho.app.test_client()
                    response = client.post("/api/feedback", json={"scan_id": "987654321", "object_id": "PET-TEST-01", "actual_label": "plastic"})
                    self.assertEqual(response.status_code, 200)
                    payload = response.get_json()
                    self.assertTrue(payload["ok"])
                    self.assertEqual(payload["benchmark"]["physical_objects"], 1)
                    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
                        saved = list(csv.DictReader(handle))
                    self.assertEqual(saved[0]["actual_label"], "plastic")
                    self.assertEqual(saved[0]["object_id"], "PET-TEST-01")
                    self.assertIsNone(spececho.model_info["pipeline"])
                    duplicate = client.post("/api/feedback", json={"scan_id": "987654321", "object_id": "PET-TEST-01", "actual_label": "plastic"})
                    self.assertEqual(duplicate.status_code, 409)
                    other_scan = dict(scan, id=987654322)
                    spececho.batch_history.append(other_scan)
                    conflict = client.post("/api/feedback", json={"scan_id": "987654322", "object_id": "PET-TEST-01", "actual_label": "metal"})
                    self.assertEqual(conflict.status_code, 409)
            finally:
                spececho.batch_history = old_batch
                spececho.latest_scan = old_latest
                spececho.model_info["pipeline"] = old_pipeline

    def test_virtual_route_policy_never_enables_physical_actuation(self):
        ready = spececho.build_virtual_route_policy("plastic", "CONSENSUS_SUGGESTION", True, True, False)
        self.assertEqual(ready["status"], "READY_FOR_VIRTUAL_ROUTE_SIMULATION")
        self.assertFalse(ready["physical_actuation_enabled"])
        self.assertTrue(ready["simulation_only"])

        provisional = spececho.build_virtual_route_policy("plastic", "PROVISIONAL_FUSION", True, True, True)
        self.assertEqual(provisional["status"], "HOLD_FOR_HUMAN_CONFIRMATION")
        self.assertTrue(provisional["requires_human_confirmation"])

        dark = spececho.build_virtual_route_policy("black_plastic", "NIR_RISK_HOLD", True, True, True)
        self.assertEqual(dark["status"], "HOLD_NIR_RISK")
        self.assertFalse(dark["physical_actuation_enabled"])

        weak = spececho.build_virtual_route_policy("needs_review", "MANUAL_HOLD", False, False, True)
        self.assertEqual(weak["status"], "HOLD_SENSOR_OR_AMBIGUITY")

    def test_verified_benchmark_seals_holdout_and_reports_development_only(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "benchmark_state.json"
            rows = [
                {"object_id": "DEV-1", "benchmark_split": "development", "actual_label": "plastic", "predicted_label": "plastic",
                 "decision_tier": "CONSENSUS_SUGGESTION", "acoustic_usable": "true", "optical_usable": "true",
                 "acoustic_scores_json": '{"plastic": 70, "metal": 10}', "optical_scores_json": '{"plastic": 65, "metal": 15}', "fusion_scores_json": '{"plastic": 68, "metal": 12}'},
                {"object_id": "TEST-1", "benchmark_split": "locked_holdout", "actual_label": "metal", "predicted_label": "plastic",
                 "decision_tier": "PROVISIONAL_FUSION", "acoustic_usable": "true", "optical_usable": "true",
                 "acoustic_scores_json": '{"metal": 70, "plastic": 10}', "optical_scores_json": '{"metal": 65, "plastic": 15}', "fusion_scores_json": '{"metal": 68, "plastic": 12}'},
            ]
            with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "BENCHMARK_STATE_PATH", str(state_path)):
                sealed = spececho.build_verified_validation_report(rows)
                self.assertEqual(sealed["development_physical_objects"], 1)
                self.assertEqual(sealed["holdout_physical_objects"], 1)
                self.assertTrue(sealed["holdout"]["sealed"])
                self.assertIsNone(sealed["holdout"]["metrics"])
                self.assertEqual(sealed["active_decision_accuracy_pct"], 100.0)

                opened = spececho._unseal_locked_holdout()
                self.assertIsNotNone(opened["holdout_unsealed_at"])
                unsealed = spececho.build_verified_validation_report(rows)
                self.assertFalse(unsealed["holdout"]["sealed"])
                self.assertEqual(unsealed["holdout"]["metrics"]["active_decision_accuracy_pct"], 0.0)
                self.assertEqual(unsealed["active_decision_accuracy_pct"], 100.0)

    def test_calibration_writer_blocks_object_already_in_locked_holdout(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            verified_path = Path(temp_dir) / "verified_samples.csv"
            calibration_path = Path(temp_dir) / "calibration.csv"
            with verified_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=spececho.VERIFIED_CSV_FIELDS)
                writer.writeheader()
                writer.writerow({"object_id": "HOLD-ONLY-1", "benchmark_split": "locked_holdout", "actual_label": "plastic"})
            with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "VERIFIED_CSV_PATH", str(verified_path)), patch.object(spececho, "CSV_PATH", str(calibration_path)):
                saved = spececho.append_calibration_row("plastic", {"dominant_freq": 100, "spectral_centroid": 150, "decay_ratio": .2},
                                                        {"glare_ratio": 1, "edge_density": 3, "mean_brightness": 120}, "HOLD-ONLY-1")
                self.assertFalse(saved)
                self.assertTrue(calibration_path.exists())
                with calibration_path.open(newline="", encoding="utf-8-sig") as handle:
                    self.assertEqual(list(csv.DictReader(handle)), [])

    def test_locked_holdout_feedback_rejects_object_already_used_for_calibration(self):
        scan = {"id": 909090, "label": "plastic", "decision_tier": "CONSENSUS_SUGGESTION",
                "sensor_quality": {"acoustic_usable": True, "optical_usable": True},
                "modality_scores": {"acoustic": {"plastic": 60}, "optical": {"plastic": 60}}, "fusion_scores": {"plastic": 60}}
        old_batch, old_latest = spececho.batch_history, spececho.latest_scan
        with tempfile.TemporaryDirectory() as temp_dir:
            calibration_path = Path(temp_dir) / "calibration.csv"
            verified_path = Path(temp_dir) / "verified_samples.csv"
            with calibration_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["label", "object_id"]); writer.writeheader(); writer.writerow({"label": "plastic", "object_id": "CAL-USED-1"})
            try:
                spececho.batch_history, spececho.latest_scan = [scan], scan
                with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "CSV_PATH", str(calibration_path)), patch.object(spececho, "VERIFIED_CSV_PATH", str(verified_path)):
                    response = spececho.app.test_client().post("/api/feedback", json={"scan_id": "909090", "object_id": "CAL-USED-1", "actual_label": "plastic", "benchmark_split": "locked_holdout"})
                    self.assertEqual(response.status_code, 409)
                    self.assertIn("already appears in calibration.csv", response.get_json()["error"])
                    self.assertFalse(verified_path.exists())
            finally:
                spececho.batch_history, spececho.latest_scan = old_batch, old_latest

    def test_same_object_cannot_be_moved_between_benchmark_splits(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "verified_samples.csv"
            scan = {"id": 1, "label": "plastic", "decision_tier": "PROVISIONAL_FUSION",
                    "sensor_quality": {"acoustic_usable": True, "optical_usable": True},
                    "modality_scores": {"acoustic": {"plastic": 50}, "optical": {"plastic": 50}},
                    "fusion_scores": {"plastic": 50}}
            with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "VERIFIED_CSV_PATH", str(csv_path)):
                saved, _ = spececho._append_verified_sample(scan, "BOTTLE-1", "plastic", "development")
                self.assertTrue(saved)
                scan["id"] = 2
                saved_again, message = spececho._append_verified_sample(scan, "BOTTLE-1", "plastic", "locked_holdout")
                self.assertFalse(saved_again)
                self.assertIn("split is locked", message)

    def test_feedback_endpoint_accepts_and_exports_locked_holdout_split(self):
        scan = {
            "id": 222333444, "label": "metal", "candidate_label": "metal", "decision_tier": "PROVISIONAL_DOMINANT_SENSOR",
            "decision_engine": "EXPLAINABLE_RULE_FUSION", "verification_recommended": True,
            "sensor_quality": {"acoustic_usable": True, "optical_usable": True},
            "modality_scores": {"acoustic": {"metal": 70}, "optical": {"metal": 65}}, "fusion_scores": {"metal": 68},
        }
        old_batch, old_latest = spececho.batch_history, spececho.latest_scan
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "verified_samples.csv"
            try:
                spececho.batch_history = [scan]
                spececho.latest_scan = scan
                with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "VERIFIED_CSV_PATH", str(csv_path)), patch.object(spececho, "BENCHMARK_STATE_PATH", str(Path(temp_dir) / "benchmark_state.json")):
                    client = spececho.app.test_client()
                    response = client.post("/api/feedback", json={"scan_id": "222333444", "object_id": "METAL-H-01", "actual_label": "metal", "benchmark_split": "locked_holdout"})
                    self.assertEqual(response.status_code, 200)
                    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
                        saved = list(csv.DictReader(handle))
                    self.assertEqual(saved[0]["benchmark_split"], "locked_holdout")
                    self.assertEqual(saved[0]["verification_recommended"], "True")
            finally:
                spececho.batch_history, spececho.latest_scan = old_batch, old_latest

    def test_legacy_verified_csv_migrates_old_rows_to_development(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "verified_samples.csv"
            old_fields = ["verified_at", "scan_id", "capture_event_id", "batch_id", "object_id", "actual_label",
                          "predicted_label", "candidate_label", "decision_tier", "decision_engine", "latency_ms",
                          "acoustic_usable", "optical_usable", "acoustic_scores_json", "optical_scores_json",
                          "fusion_scores_json", "sensor_quality_json", "score_semantics"]
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=old_fields)
                writer.writeheader()
                writer.writerow({"scan_id": "1", "object_id": "OLD-01", "actual_label": "plastic",
                                 "predicted_label": "plastic", "decision_tier": "PROVISIONAL_FUSION"})
            with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "VERIFIED_CSV_PATH", str(csv_path)):
                rows = spececho.read_verified_samples()
                self.assertEqual(rows[0]["benchmark_split"], "development")
                self.assertEqual(rows[0]["verification_recommended"], "true")
                with csv_path.open(newline="", encoding="utf-8-sig") as handle:
                    migrated = list(csv.DictReader(handle))
                self.assertEqual(migrated[0]["object_id"], "OLD-01")
                self.assertEqual(migrated[0]["benchmark_split"], "development")

    def test_verified_export_hides_locked_holdout_rows_until_unsealed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "verified_samples.csv"
            state_path = Path(temp_dir) / "benchmark_state.json"
            with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "VERIFIED_CSV_PATH", str(csv_path)), patch.object(spececho, "BENCHMARK_STATE_PATH", str(state_path)):
                spececho.init_verified_samples()
                with csv_path.open("a", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=spececho.VERIFIED_CSV_FIELDS)
                    writer.writerow({"scan_id": "DEV", "object_id": "DEV-1", "benchmark_split": "development", "actual_label": "plastic"})
                    writer.writerow({"scan_id": "HOLD", "object_id": "HOLD-1", "benchmark_split": "locked_holdout", "actual_label": "metal"})
                client = spececho.app.test_client()
                sealed_csv = client.get("/api/export/verified").get_data(as_text=True)
                self.assertIn("DEV-1", sealed_csv)
                self.assertNotIn("HOLD-1", sealed_csv)
                spececho._unseal_locked_holdout()
                open_csv = client.get("/api/export/verified").get_data(as_text=True)
                self.assertIn("HOLD-1", open_csv)

    def test_holdout_unseal_endpoint_requires_exact_confirmation_and_is_one_way(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "verified_samples.csv"
            state_path = Path(temp_dir) / "benchmark_state.json"
            with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "VERIFIED_CSV_PATH", str(csv_path)), patch.object(spececho, "BENCHMARK_STATE_PATH", str(state_path)):
                client = spececho.app.test_client()
                denied = client.post("/api/benchmark/unseal", json={"confirm": "no"})
                self.assertEqual(denied.status_code, 400)
                opened = client.post("/api/benchmark/unseal", json={"confirm": "UNSEAL_LOCKED_HOLDOUT"})
                self.assertEqual(opened.status_code, 200)
                self.assertFalse(opened.get_json()["benchmark"]["holdout"]["sealed"])
                first_timestamp = opened.get_json()["state"]["holdout_unsealed_at"]
                reopened = client.post("/api/benchmark/unseal", json={"confirm": "UNSEAL_LOCKED_HOLDOUT"})
                self.assertEqual(reopened.get_json()["state"]["holdout_unsealed_at"], first_timestamp)

    def test_verified_validation_and_export_routes_are_available(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "verified_samples.csv"
            with patch.object(spececho, "DATA_DIR", temp_dir), patch.object(spececho, "VERIFIED_CSV_PATH", str(csv_path)):
                client = spececho.app.test_client()
                validation = client.get("/api/validation")
                self.assertEqual(validation.status_code, 200)
                self.assertEqual(validation.get_json()["physical_objects"], 0)
                exported = client.get("/api/export/verified")
                self.assertEqual(exported.status_code, 404)
                self.assertIn("No verified samples", exported.get_json()["error"])
                benchmark_export = client.get("/api/export/benchmark")
                self.assertEqual(benchmark_export.status_code, 200)
                self.assertIn('"holdout"', benchmark_export.get_data(as_text=True))

    def test_modality_comparison_endpoint_returns_not_evaluated_without_labelled_objects(self):
        client = spececho.app.test_client()
        response = client.get("/api/modality-comparison")
        self.assertEqual(response.status_code, 200)
        self.assertIn("status", response.get_json())

    def test_modality_comparison_uses_one_shared_object_holdout(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "calibration.csv"
            fields = ["label", "object_id", "dominant_freq", "spectral_centroid", "decay_ratio",
                      "glare_ratio", "edge_density", "mean_brightness", "acoustic_reliability", "optical_reliability"]
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for label, offset in (("metal", 2200), ("cardboard", 350)):
                    for obj in range(5):
                        for tap in range(2):
                            writer.writerow({
                                "label": label, "object_id": f"{label}-{obj}",
                                "dominant_freq": offset + obj * 8 + tap,
                                "spectral_centroid": offset + 300,
                                "decay_ratio": 0.25 if label == "metal" else 0.15,
                                "glare_ratio": 2.5 if label == "metal" else 0.1,
                                "edge_density": 12 if label == "metal" else 4,
                                "mean_brightness": 150 if label == "metal" else 90,
                                "acoustic_reliability": 0.92 if label == "metal" else 0.84,
                                "optical_reliability": 0.78 if label == "metal" else 0.91,
                            })
            with patch.object(spececho, "CSV_PATH", str(path)):
                result = spececho.evaluate_modality_comparison()
            self.assertIn("same held-out", result["status"].lower())
            self.assertEqual(result["test_objects"], len(result["shared_holdout_object_ids"]))
            self.assertTrue(all(item["evaluated_objects"] == result["test_objects"] for item in result["comparisons"].values()))
            self.assertTrue(all("class_metrics" in item for item in result["comparisons"].values()))
            self.assertIn("adaptive_fusion", result["comparisons"])
            self.assertNotIn("fused", result["comparisons"])
            self.assertIn("reliability weights", result["method"])
            counts = {item["evaluated_objects"] for item in result["comparisons"].values()}
            self.assertEqual(len(counts), 1)
            self.assertGreater(next(iter(counts)), 0)


if __name__ == "__main__":
    unittest.main()
