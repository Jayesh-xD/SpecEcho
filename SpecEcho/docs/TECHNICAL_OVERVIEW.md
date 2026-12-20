# SpecEcho — Technical Overview

## Runtime and stack

- Python 3.10+ (Python 3.11 recommended)
- Flask application server
- NumPy for numerical and signal operations
- OpenCV for camera input and image features
- `sounddevice` for microphone capture
- scikit-learn for optional local Random Forest calibration
- HTML, CSS, and JavaScript dashboard rendered by Flask templates

## Acoustic processing

The acoustic feature function removes the signal mean, normalizes by peak amplitude, applies a Hann window, and computes a real-valued FFT. It analyzes the 80–8000 Hz band and derives dominant frequency, spectral centroid, late-to-early energy ratio, and 32 normalized spectrum bars.

## Optical processing

The camera region of interest is evaluated with HSV and grayscale operations. The current optical feature vector includes specular glare ratio, edge density, mean brightness, Laplacian-variance sharpness, and grayscale contrast.

## Reliability-aware fusion

The acoustic reliability calculation uses acquisition indicators such as signal RMS, peak amplitude, and clipping. Optical reliability uses visual freshness, sharpness, contrast, and exposure. Unusable channels receive zero contribution. For usable channels, normalized reliability weights are used to combine the separate modality rule-score maps.

The resulting evidence includes channel contributions, class rankings, agreement, score margin, decision path, verification recommendation, and uncertainty flags. These values are intended to make the decision trace inspectable. Rule Match Index values and Random Forest raw vote shares are not calibrated material probabilities.

## Optional machine-learning path

The app includes a local scikit-learn Random Forest calibration/training path. It is gated by the available labelled physical-object data and validation requirements. The heuristic rule path remains available when the application does not have enough distinct objects to activate a model path. Verified benchmark labels and calibration/training records are separate workflows.

## Decision policy

The classification layer can return consensus, provisional, single-sensor, or manual-review outcomes. A separate route-policy layer considers the material label, decision tier, channel availability, and verification requirement. Only strong two-channel consensus without a verification requirement is marked ready for virtual route simulation. Other outcomes are held for human confirmation, sensor/ambiguity review, or NIR-risk review.

## Local persistence

The application creates the `data/` directory at runtime and maintains:

- `calibration.csv` — labelled calibration features and object identifiers.
- `audit_history.csv` — persisted scan/audit records across batches.
- `verified_samples.csv` — independently entered material labels and benchmark split metadata.
- `benchmark_state.json` — final holdout state and unseal metadata.

The `data/` directory is excluded from the public repository by `.gitignore`. Back it up separately when maintaining an existing installation.
