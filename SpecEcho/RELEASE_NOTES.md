# SpecEcho 4.3.2 Release Notes

## New
- Downloadable diagnostic evidence at `http://127.0.0.1:5000/api/export/diagnostics`.
- JSON report includes timestamp, app version, runtime environment, synthetic software checks and explicit scope note.

## Preserved
- Acoustic/optical feature extraction, fusion logic, model behavior and safety gates.
- Existing Development / Locked Holdout benchmark behavior.
- Local data directory and established launch workflow.

## Verification
- Portable test suite: 68/68 passed.
- Diagnostic report is generated from synthetic fixtures and must not be presented as live sensor or material-accuracy evidence.
