# SpecEcho 4.3.2 — System Architecture

## Architecture at a glance

SpecEcho is a local Flask application. The browser dashboard displays the live camera feed, device status, scan history, decision explanations, and evaluation tools. The Python process coordinates camera capture, microphone capture, feature extraction, decision processing, and local audit persistence.

```mermaid
flowchart TB
    subgraph Inputs[Local sensing inputs]
        Camera[RGB Camera]
        Microphone[Microphone]
    end
    subgraph Capture[Capture workers]
        CameraWorker[Camera Worker\nframe capture / freshness]
        AudioWorker[Audio Worker\nimpact detection / event packet]
        EventQueue[Capture Event Queue]
    end
    subgraph Analysis[Feature and evidence processing]
        Optical[Optical ROI Features\nbrightness / glare / edges / sharpness / contrast]
        Acoustic[Acoustic DSP\nwindowed FFT / dominant frequency / centroid / decay]
        Quality[Sensor Quality Assessment\nusable signal / clipping / visual quality / freshness]
        Fusion[Adaptive Fusion\nreliability-weighted modality evidence]
        Explanation[Decision Tier & Explanation]
        Route[Virtual Route Policy]
    end
    subgraph Persistence[Local records and evaluation]
        AuditQueue[Audit Queue]
        AuditWriter[Audit Writer Worker]
        LocalCSV[(Local CSV Records)]
        Benchmark[Verified-Object Benchmark]
        Diagnostics[Software Diagnostics]
    end
    Browser[Browser Dashboard]

    Camera --> CameraWorker --> Optical
    Microphone --> AudioWorker --> EventQueue
    EventQueue --> Acoustic
    Optical --> Quality
    Acoustic --> Quality
    Quality --> Fusion --> Explanation --> Route
    Explanation --> AuditQueue
    Route --> AuditQueue
    AuditQueue --> AuditWriter --> LocalCSV
    LocalCSV --> Benchmark
    Browser <--> Flask[Flask Routes / API]
    Flask --> CameraWorker
    Flask --> AudioWorker
    Flask --> Benchmark
    Flask --> Diagnostics
    Flask --> Browser
    Optical --> Browser
    Explanation --> Browser
    Route --> Browser
```

## Components

### 1. Camera worker

The camera worker reads frames from the selected camera, tracks frame freshness, and supplies the current visual region to the analysis path. The dashboard receives the live stream through the `/video_feed` endpoint.

### 2. Audio worker

The microphone path detects impact-like events. The PortAudio callback is kept lightweight; it passes bounded capture information into the processing queue rather than performing the full feature/model pipeline inside the audio callback.

### 3. Acoustic feature extraction

The captured signal is centered and normalized, multiplied by a Hann window, and transformed using a real FFT. The implementation derives:

- Dominant frequency within the analysis band.
- Spectral centroid.
- A late-to-early energy decay ratio.
- A normalized 32-bin spectrum representation.

### 4. Optical feature extraction

The optical path analyzes a configured region of interest using OpenCV. It derives visible-light features including:

- Mean brightness / luminance.
- Specular glare ratio.
- Edge density from Canny edges.
- Sharpness using Laplacian variance.
- Contrast using grayscale standard deviation.

### 5. Sensor quality and reliability

Audio quality checks consider usability, RMS level, peak level, and clipping. Optical checks consider frame freshness, visual usability, sharpness, contrast, and exposure. The reliability values represent acquisition quality weights in the heuristic fusion path; they are not calibrated probabilities that a material label is correct.

### 6. Adaptive fusion

The system builds separate acoustic and optical rule-score maps. When channels are usable, their scores are combined using normalized reliability weights. The fusion output preserves channel contributions, agreement/disagreement information, score margins, and uncertainty flags for the decision explanation.

An optional local Random Forest path is available after sufficient labelled calibration objects are collected. The live application can remain in rules mode when calibration/validation gates are not met.

### 7. Decision and route policy

The decision layer distinguishes consensus suggestions, provisional candidates, single-channel suggestions, and manual holds. A separate virtual route policy determines whether a decision is eligible for virtual route simulation or should be held for human confirmation, sensor ambiguity, or NIR-risk review.

Material recognition and route authorization are separate. The policy always reports physical actuation as disabled in this release.

### 8. Local audit, benchmark, and diagnostics

An audit writer persists scan records locally. The benchmark groups repeated captures by physical Object ID and keeps Development and Locked Holdout assignments separate. Software diagnostics run generated fixtures and produce a timestamped JSON export.

## Runtime flow

1. Operator opens the local dashboard.
2. Camera and microphone workers acquire local inputs.
3. An audio event is queued for processing and paired with the available fresh visual frame.
4. Acoustic and optical feature extractors produce their respective feature sets.
5. Sensor quality checks determine which channels are usable and estimate acquisition reliability.
6. The fusion engine combines modality evidence and produces a decision tier.
7. The route policy generates a virtual destination or review outcome.
8. The dashboard displays the result and the audit writer stores the event.

## Network and deployment model

The application binds to `127.0.0.1:5000` by default. The core processing workflow is local and does not call a cloud inference API. The current release uses a standard RGB camera and microphone; any NIR sensor, conveyor, PLC, servo, pneumatic diverter, or production-line integration would be a separate future engineering project.
