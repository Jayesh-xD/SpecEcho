# SpecEcho — Project Overview

## Project identity

**Name:** SpecEcho  
**Subtitle:** Acoustic-Optical Intelligence for Smarter Waste Sorting  
**Tagline:** Listen. See. Understand. Sort Smarter.  
**Theme:** Rethinking Waste

## The idea

What if a waste-screening system could do more than look at an object? What if it could also listen to the impact sound, evaluate both signals, and use the combined evidence to support a more informed material decision?

SpecEcho explores that idea through an offline-first software prototype that combines microphone-based acoustic analysis, RGB camera features, reliability-aware sensor fusion, and a human-aware decision workflow.

## The problem space

Material identification is a critical step in recycling. Visual appearance can be ambiguous: different materials may look similar, while surface finish, lighting, and object shape can affect a camera-based assessment. A second sensing channel can contribute complementary evidence and provide another basis for a decision.

SpecEcho targets material misidentification at the screening stage. Its intended contribution is to support better-informed sorting recommendations and create a measurable foundation for future recycling-workflow trials.

## The solution

The application captures sound and camera input, extracts features from both streams, evaluates acquisition quality, and combines usable evidence through adaptive fusion. The result is presented as a material assessment, decision tier, explanation, and virtual route recommendation. Where evidence is weak, conflicting, provisional, or risk-sensitive, the workflow can request human confirmation.

## Main capabilities

- Acoustic impact analysis with FFT-derived frequency features and a decay descriptor.
- Visible-light optical analysis with brightness, glare, edge density, sharpness, and contrast features.
- Sensor-quality and freshness checks.
- Reliability-aware acoustic / optical score weighting.
- Separate modality score maps and a fused evidence map.
- Consensus, provisional, single-sensor, and manual-review decision tiers.
- Virtual route policy kept separate from material classification.
- Optional local Random Forest calibration path.
- Dashboard monitoring, audit traces, batch exports, verified-object benchmark, and downloadable software diagnostics.

## Engineering approach

SpecEcho uses a Python / Flask backend with OpenCV and NumPy for image and signal processing, `sounddevice` for microphone input, and scikit-learn for an optional local model path. The dashboard is served from Flask templates and communicates with local API routes. Camera capture, audio capture, event processing, and audit persistence are separated into worker paths so that capture callbacks do not need to perform the entire analysis pipeline.

## What we learned

The project demonstrates that multimodal sensing is not just about adding more inputs. Each sensor needs quality checks, its evidence must be represented in a comparable way, and disagreement must be handled deliberately. A decision-support workflow also benefits from separating a material candidate from the policy that determines whether a virtual route is appropriate or human confirmation is needed.

## Challenges addressed

A key challenge was combining audio and optical evidence that have different signal characteristics and reliability conditions. The implementation addresses this through separate feature extraction, acquisition-quality assessment, normalized modality evidence, and reliability-weighted fusion. Another challenge was coordinating live capture, processing, dashboard refresh, and audit persistence; the application uses worker-based processing and non-overlapping dashboard polling.

## Waste-management relevance

SpecEcho is intended to support more informed material screening, a step that can contribute to better separation decisions in recycling workflows. Potential settings include smart recycling stations, material recovery facility screening, and future integration with sorting-line control systems.

The impact pathway can be evaluated through object-level classification metrics, incorrect-route frequency, human-review rate, repeated-scan consistency, and processing latency. In a future facility trial, downstream outcomes could include contamination rates and recovered material yield measured against a reference process.

## Current project scope

SpecEcho 4.3.2 is a local software prototype. It uses a normal RGB camera and microphone, and all sorting destinations are virtual recommendations/simulations. The dark-object signal is an NIR-risk cue, not an NIR measurement. Physical sorter hardware and industrial deployment are future integration opportunities.

## Vision

SpecEcho aims to become a flexible intelligent screening layer that helps recycling workflows understand material inputs more effectively by combining sound, vision, and evidence-aware decisions.

**SpecEcho — Giving Waste Sorting a New Sense of Intelligence.**
