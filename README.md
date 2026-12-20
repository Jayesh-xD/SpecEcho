# SpecEcho 4.3.2

### Acoustic-Optical Intelligence for Smarter Waste Sorting

**Listen. See. Understand. Sort Smarter.**

SpecEcho is an offline-first waste-material screening prototype that brings together acoustic sensing, visible-light computer vision, and reliability-aware sensor fusion. It listens to an object's impact, analyzes its visual characteristics, evaluates the quality of both sensing channels, and produces an explainable material assessment with a virtual routing recommendation or a human-review decision.

> **The core idea:** go beyond seeing waste. Listen, observe, evaluate evidence, and make more informed material-sorting decisions.

---

## Why SpecEcho?

Material identification is an important early step in recycling. A camera can reveal an object's visible appearance, but visually similar objects can be made from different materials. SpecEcho explores a complementary approach: use sound as another source of material evidence and combine both channels before recommending a sorting decision.

The project is built around the **Rethinking Waste** theme: better material understanding can support better-informed sorting workflows and, in future deployments, help reduce incorrect routing in recycling streams.

## What it does

- **Acoustic analysis** — captures microphone input and extracts frequency-domain and decay characteristics using digital signal processing.
- **Optical analysis** — analyzes a camera region of interest using visible-light image features.
- **Reliability-aware sensor fusion** — assesses signal and frame quality, weighs usable channel evidence, and combines acoustic and optical material scores.
- **Decision handling** — distinguishes consensus, provisional suggestions, sensor disagreement, and manual-review decisions.
- **Human-in-the-loop workflow** — routes uncertain, weak, or risk-sensitive evidence to confirmation instead of forcing a material label.
- **Virtual MRF routing** — recommends a material destination or a hold/review state for simulation in the dashboard.
- **Local diagnostics and auditability** — provides benchmark reports, decision traces, CSV exports, health checks, and a downloadable diagnostic JSON report.
- **Offline-first operation** — runs the core application locally; it does not require a cloud inference API.

Current material profiles include metal, rigid plastic, cardboard/fiber, paper/pulp, and a suspected dark-object / NIR-risk review category.

## What makes it different

Most entry-level waste-recognition prototypes start and end with an image classifier. SpecEcho investigates a multimodal screening workflow:

1. It gathers **two complementary forms of evidence**: impact acoustics and visible appearance.
2. It evaluates **sensor acquisition quality** before weighting the channels.
3. It maintains separate acoustic, optical, and fused evidence maps for comparison and explanation.
4. It treats **classification and route authorization as separate decisions**.
5. It keeps a **human-review path** for provisional or ambiguous cases.
6. It is designed to run locally, with a browser dashboard for live monitoring and review.

## System architecture

```mermaid
flowchart TD
    U[Operator / Browser Dashboard]
    CAM[Camera Input]
    MIC[Microphone Input]
    CW[Camera Worker]
    AW[Audio Worker]
    Q[Capture Event Queue]
    PW[Capture Processing Worker]
    DSP[Acoustic DSP Features]
    CV[Optical Feature Extraction]
    QA[Sensor Quality & Freshness]
    FUS[Adaptive Evidence Fusion]
    DEC[Decision Tier & Explanation]
    ROUTE[Virtual Route Policy]
    AUD[Audit Writer & Local CSV]
    BENCH[Verified Benchmark & Reports]
    DIAG[Software Diagnostics]

    U --> CAM
    U --> MIC
    CAM --> CW --> CV
    MIC --> AW --> Q --> PW
    CV --> PW
    PW --> DSP
    DSP --> QA
    CV --> QA
    QA --> FUS --> DEC --> ROUTE
    DEC --> AUD
    ROUTE --> AUD
    AUD --> BENCH
    U <--> PW
    U <--> BENCH
    U <--> DIAG
```

For a fuller component-by-component explanation, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Technology stack

| Layer | Technologies |
|---|---|
| Application backend | Python, Flask |
| Computer vision | OpenCV, NumPy |
| Audio processing | `sounddevice`, NumPy FFT / signal features |
| Optional local ML | scikit-learn Random Forest calibration path |
| Interface | HTML, CSS, JavaScript, Flask templates |
| Evaluation | Python unittest suite, verified-object benchmark, CSV/JSON exports |

## Quick start

### Requirements

- Python 3.10 or newer (Python 3.11 recommended).
- A webcam or USB camera.
- A microphone or USB audio input.
- Windows, macOS, or Linux.
- On Linux, the PortAudio system library may be required by `sounddevice`.

### Windows

1. Extract the repository.
2. Open the `SpecEcho` folder.
3. Double-click `start_windows.bat`.
4. The script creates a virtual environment, installs dependencies, and starts the app.
5. Open <http://127.0.0.1:5000> in your browser.

### macOS / Linux

```bash
cd SpecEcho
chmod +x start_macos_linux.sh
./start_macos_linux.sh
```

### Manual setup

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Install and launch:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

The Flask app binds to `127.0.0.1:5000` and serves the local dashboard at <http://127.0.0.1:5000>.

## Typical workflow

1. Start SpecEcho and open the dashboard.
2. Select the camera and microphone that you want to use.
3. Wait for the camera and microphone indicators to report their live state.
4. Place one known object in the camera region and create an acoustic impact according to the dashboard workflow.
5. Review the acoustic, optical, and fused evidence, the decision tier, and the route-policy outcome.
6. Use the human verification controls when a material label needs ground-truth confirmation.
7. Export the batch report, audit history, benchmark report, or diagnostic evidence when needed.

See [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) for a judge-facing walkthrough.

## Benchmarking and diagnostics

SpecEcho includes an object-level benchmark workflow. Repeated taps from one physical item are grouped under one Object ID, and development and locked-holdout objects remain in separate splits. Reports can compare the active verdict with acoustic-only, optical-only, and adaptive-fusion approaches; additional diagnostics cover per-class metrics, repeated-scan consistency, route-policy outcomes, and capture-to-classify latency.

The local software diagnostic export is available from:

```text
GET /api/export/diagnostics
```

Run the portable software suite from the project root:

```bash
python tests/run_portable_tests.py
```

**Build verification for this 4.3.2 package:** 68/68 portable tests passed. The suite uses generated fixtures and test doubles for hardware-independent checks; it verifies software behavior, not live-device performance or real-world sorting accuracy.

More detail: [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md).

## Useful API routes

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Dashboard |
| GET | `/video_feed` | Live camera stream |
| GET | `/api/devices` | Available camera and microphone devices |
| GET | `/api/status` | Runtime state, latest scan, and batch analytics |
| GET | `/api/health` | Local runtime and device health checks |
| GET | `/api/report` | Active batch report |
| GET | `/api/export/report` | Download active batch report |
| GET | `/api/modality-comparison` | Acoustic / optical / fusion comparison |
| GET | `/api/validation` | Verified-object benchmark report |
| GET | `/api/export/benchmark` | Download benchmark JSON |
| GET | `/api/export/verified` | Download verified samples subject to holdout visibility rules |
| GET | `/api/export/diagnostics` | Download timestamped software diagnostic JSON |
| GET | `/api/export` | Download active batch CSV |
| GET | `/api/export/all` | Download persisted audit history |

For POST routes and request details, see [`docs/API_REFERENCE.md`](docs/API_REFERENCE.md).

## Repository map

```text
SpecEcho/
├── app.py
├── templates/
│   └── index.html
├── tests/
│   ├── run_portable_tests.py
│   ├── portable_test_support.py
│   ├── test_core.py
│   └── test_frontend_contracts.py
├── docs/
│   ├── PROJECT_OVERVIEW.md
│   ├── DEVPOST_SUBMISSION.md
│   ├── ARCHITECTURE.md
│   ├── TECHNICAL_OVERVIEW.md
│   ├── BENCHMARKING.md
│   ├── DEMO_SCRIPT.md
│   ├── JUDGE_QA.md
│   ├── API_REFERENCE.md
│   └── DEVELOPMENT.md
├── requirements.txt
├── start_windows.bat
├── start_macos_linux.sh
├── CHANGELOG.md
├── RELEASE_NOTES.md
└── VERSION.txt
```

## Documentation

- [Project overview](docs/PROJECT_OVERVIEW.md)
- [Devpost-ready project story](docs/DEVPOST_SUBMISSION.md)
- [System architecture](docs/ARCHITECTURE.md)
- [Technical overview](docs/TECHNICAL_OVERVIEW.md)
- [Benchmarking and diagnostic methodology](docs/BENCHMARKING.md)
- [Live demo script](docs/DEMO_SCRIPT.md)
- [Technical judge Q&A](docs/JUDGE_QA.md)
- [API reference](docs/API_REFERENCE.md)
- [Development and setup](docs/DEVELOPMENT.md)
- [Changelog](CHANGELOG.md)
- [Release notes](RELEASE_NOTES.md)

## Data and operating model

SpecEcho creates a local `data/` directory at runtime for calibration records, audit history, verified labels, and benchmark state. These machine-specific records are intentionally excluded from this public source package. Keep your own `data/` folder backed up when updating an existing installation; it contains local project history.

This release uses a standard RGB camera and microphone. Dark visible appearance is treated as a suspected dark-object / possible NIR-risk cue, not proof of carbon-black pigment or NIR response. The dashboard's material routes are software recommendations and simulations; physical gate actuation is not connected.

## Project scope

SpecEcho is a working software prototype for multimodal material screening and decision support. It is designed to explore a practical approach to better-informed recycling workflows and to provide a foundation for future evaluation and integration with material-recovery equipment.

---

**SpecEcho — Giving Waste Sorting a New Sense of Intelligence.**
