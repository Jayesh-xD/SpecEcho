# Changelog

## 4.3.2 — Downloadable diagnostic evidence
- Added `GET /api/export/diagnostics` for a timestamped JSON software self-test report.
- Included application version, runtime environment, individual checks, elapsed time and scope limitations.
- Added regression coverage for report format, versioning, attachment behavior and explicit limitations.
- No classifier thresholds, sensor features, calibration rows, verified labels or holdout state changed.

# SpecEcho Changelog
## 4.3.1 — Dashboard polling reliability
- Replaced the 120 ms `setInterval` status poll with a non-overlapping adaptive poll loop.
- Visible dashboard refreshes every 250 ms; background tabs back off to 1.5 s.
- Failed status requests show an explicit local API degraded state and retry with capped exponential backoff.
- Added a static regression test for the browser polling contract.
- No prediction thresholds, sensor features, benchmark labels, or holdout data were changed.


## v4.3.0 — Evidence-Gated Benchmark & Virtual Route Safety
- Added persistent Development / Locked Holdout benchmark assignment by physical Object ID.
- Migrates all pre-4.3 verified objects to Development without discarding labels.
- Seals final holdout metrics until an explicit irreversible unseal action; records unseal timestamp.
- Prevents one Object ID from being assigned to different materials or benchmark splits.
- Added macro-F1, deeper class metrics, confusion matrix and matched acoustic / optical / fusion comparisons for each split.
- Added independent route policy statuses for virtual simulation readiness, human confirmation, sensor ambiguity and NIR-risk holds.
- Explicitly disables physical actuation in every route-policy outcome.
- Added JSON benchmark export, repeated-scan consistency, capture-to-classify median/P95 latency and a more detailed Verified Accuracy Lab display.
- Blocks calibration / locked-holdout Object ID overlap in either direction.
- Preserved the 4.2.0 prediction logic, verified samples, calibration/audit stores and existing launch workflow.
- Portable suite: 65 tests passed in the original 4.3.0 build environment.

## v4.2.0 — Verified Intelligence & Benchmark Engine
- Added operator-driven verified-label panel, persistent verified data, Object ID grouping and matched modality benchmark.

## v4.1.2 — Material Suggestion Recovery & Balanced Fusion
- Rebalanced optical heuristic cues and added provisional candidate tiers for disagreement and single-sensor evidence.

## v4.1.1 — Reliability-Weighted Adaptive Fusion
- Added acquisition-quality channel weighting, per-item decision paths, review reasons and modality comparison.

## v4.1.0 — Adaptive Material Intelligence
- Added separate acoustic-only, optical-only and fused rule maps, channel weights, agreement, margins and uncertainty flags.

## v4.0.2 — Fusion Verdict Publication Hotfix
- Fixed publication of the latest processed scan to shared runtime state read by `/api/status`.

## Earlier
- v4.0 integrated background capture processing, decision traces, object-level model validation, batch reporting and local diagnostics.
- v3.x and earlier added Smart Rules, sensor-quality gates, calibration IDs, grouped validation and complete audit export.
