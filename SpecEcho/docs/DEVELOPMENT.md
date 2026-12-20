# SpecEcho — Development Setup

## Prerequisites

- Python 3.10+ (Python 3.11 recommended).
- A supported webcam and microphone for the live sensing workflow.
- Windows, macOS, or Linux.
- PortAudio system library on Linux when required by `sounddevice`.

## Create an environment

```bash
python -m venv .venv
```

Activate it:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install packages and run:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>.

## Portable tests

```bash
python tests/run_portable_tests.py
```

The test runner can install lightweight test doubles for Flask or `sounddevice` in environments where those native runtime packages are unavailable. The actual application still requires the dependencies in `requirements.txt`.

## Local data

At runtime, the application creates `data/` and writes calibration, audit, verified-sample, and benchmark-state files there. This directory is ignored by Git. Back up the entire folder before replacing or moving the application.

## Project structure

- `app.py` — Flask server, sensing workers, feature extraction, fusion, decision policy, benchmark logic, diagnostics, and exports.
- `templates/index.html` — browser dashboard.
- `tests/` — portable software tests and dashboard contract checks.
- `docs/` — project, architecture, evaluation, demonstration, and API documentation.

## Contribution guidance

Keep capture callbacks lightweight. Keep camera/audio acquisition separate from decision processing and audit persistence. Preserve the separation between material classification and route authorization. When changing fusion or decision thresholds, add or update regression tests and evaluate on object-grouped data rather than treating repeated taps as independent objects.
