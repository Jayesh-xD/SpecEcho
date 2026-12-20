# SpecEcho — Local API Reference

The Flask server listens on `127.0.0.1:5000` by default. JSON endpoints return local application state; export endpoints return downloadable files.

## Dashboard and devices

| Method | Path | Description |
|---|---|---|
| GET | `/` | Renders the dashboard. |
| GET | `/video_feed` | Streams the current camera view as MJPEG. |
| GET | `/api/devices` | Lists camera indexes, microphone inputs, and active device state. |
| POST | `/api/device/camera` | Requests a camera switch. JSON: `{"index": 0}`. |
| POST | `/api/device/mic` | Requests a microphone switch. JSON: `{"index": 0}` or `{"index": "default"}`. |
| GET | `/api/status` | Returns runtime state, latest scan, recent history, batch analytics, model state, and device status. |
| GET | `/api/health` | Returns local process, device, worker, model, storage, and actuation-status checks. |

## Operating mode and decision workflow

| Method | Path | Description |
|---|---|---|
| POST | `/api/mode` | Switches between audit and calibration modes. |
| POST | `/api/retrain` | Requests model retraining from eligible calibration data. |
| POST | `/api/feedback` | Saves an independently entered material label for a verified scan / Object ID. |
| POST | `/api/benchmark/unseal` | Performs the one-way final holdout unseal action after exact confirmation. |
| POST | `/api/diagnostics/run` | Runs local generated-fixture software diagnostics. |

## Reports and exports

| Method | Path | Description |
|---|---|---|
| GET | `/api/report` | Returns the active batch report. |
| GET | `/api/export/report` | Downloads the active batch report as CSV. |
| GET | `/api/modality-comparison` | Returns matched acoustic-only, optical-only, and fusion comparison data. |
| GET | `/api/validation` | Returns verified-object benchmark information and holdout seal state. |
| GET | `/api/export/benchmark` | Downloads benchmark JSON. |
| GET | `/api/export/verified` | Downloads verified samples subject to holdout visibility rules. |
| GET | `/api/export/diagnostics` | Downloads a timestamped software diagnostic JSON report. |
| GET | `/api/export` | Downloads active-batch scan records as CSV. |
| GET | `/api/export/all` | Downloads the persisted audit log across batches. |
| POST | `/api/reset` | Resets the active session/batch state according to the application handler. |

## Notes

- The API is intended for the local dashboard and local operator workflow.
- Route outcomes are virtual only; the policy reports `physical_actuation_enabled: false`.
- Diagnostic exports use generated software fixtures and should not be interpreted as real-material accuracy results.
- The exact response schema can evolve with future releases; use the running 4.3.2 source as the authoritative contract.
