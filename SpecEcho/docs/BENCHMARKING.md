# SpecEcho — Benchmarking and Diagnostics

## What is measured

SpecEcho's evaluation workflow is designed around physical objects rather than individual taps. Every known physical item receives one stable Object ID. Repeated taps from that item remain grouped together so they are not counted as independent objects.

The benchmark can report:

- Active-verdict accuracy and balanced accuracy.
- Weighted and macro precision, recall, and F1.
- Per-class metrics and a confusion matrix.
- Suggestion coverage and accuracy among material suggestions.
- Matched acoustic-only, optical-only, and adaptive-fusion comparisons.
- Repeated-scan prediction consistency.
- Virtual route-policy outcome counts.
- Median and P95 capture-to-classify latency.

## Development and Locked Holdout

Verified objects are assigned to **Development** or **Locked Holdout**. Repeated scans of one Object ID stay in the same split. Object IDs cannot be moved between splits or reused with conflicting material labels. Legacy verified rows are migrated into Development.

Development metrics are available during iteration. The final holdout report remains sealed until the operator explicitly performs the one-way unseal action. Keep the holdout separate until the model, features, and decision rules are frozen. The local CSV is stored on the operator's computer, so the seal is an application workflow safeguard rather than cryptographic access control.

## Comparing the sensing methods

The acoustic-only, optical-only, and adaptive-fusion comparison uses the same physical objects that have usable paired sensor evidence. This helps make modality comparisons more meaningful than comparing each method on unrelated samples.

## Timing interpretation

Capture-to-classify latency covers the audio capture window and local feature/model processing recorded by the application. It does not include browser polling/rendering or physical sorting-actuator response.

## Software diagnostics

`GET /api/export/diagnostics` runs generated-fixture software checks and returns a timestamped JSON report containing the application version, runtime environment, check results, elapsed time, and a scope note.

These diagnostics are designed to exercise software paths such as FFT feature extraction, audio-quality guardrails, visible-light feature extraction, and rule-engine integrity. Generated fixtures are not physical test objects and do not establish live camera/microphone performance or material-classification accuracy.

## Reproduce the portable test suite

From the project root:

```bash
python tests/run_portable_tests.py
```

The SpecEcho 4.3.2 release package was verified with **68 passing portable tests**. The tests are hardware-independent and use synthetic fixtures/test doubles where appropriate.

## Generate application reports

With the app running locally, use the dashboard's report/export controls or these endpoints:

- `GET /api/validation`
- `GET /api/modality-comparison`
- `GET /api/export/benchmark`
- `GET /api/export/verified`
- `GET /api/export/diagnostics`
- `GET /api/export`
- `GET /api/export/all`

## Responsible result reporting

When presenting results, state the number of distinct physical objects, material-class support, benchmark split, and whether values are development or locked-holdout results. Do not count repeated taps as separate physical objects. Do not present generated diagnostic fixtures as real-material results. Operational item counts and illustrative value proxies are not mass-weighted purity, recovered yield, or revenue. The software benchmark is not industrial certification.
