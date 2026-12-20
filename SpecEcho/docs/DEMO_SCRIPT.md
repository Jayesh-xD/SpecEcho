# SpecEcho — 2–3 Minute Live Demo Script

**Demo goal:** show the complete path from two sensor inputs to a material assessment and a virtual sorting decision.

## 0:00–0:20 — The problem

"Recycling depends on identifying materials before they can be separated. A camera tells us what an object looks like, but appearance alone can be ambiguous. SpecEcho explores a second source of evidence: how an object sounds."

## 0:20–0:40 — Introduce the application

Show the local dashboard and device indicators.

"This is SpecEcho, an offline-first acoustic-optical material-screening prototype. It runs locally and brings the camera, microphone, analysis pipeline, and decision dashboard into one workflow."

## 0:40–1:05 — Acoustic and optical sensing

Show a known object inside the camera region. Trigger a scan using the normal live workflow.

"The microphone captures an impact sound. Our signal-processing path extracts frequency and decay characteristics. At the same time, the camera analysis extracts visible features such as brightness, glare, edges, sharpness, and contrast."

## 1:05–1:35 — Adaptive fusion

Show the acoustic, optical, and fused evidence panels / decision trace.

"The important part is how these channels work together. SpecEcho checks whether each capture is usable, estimates acquisition reliability, and combines the modality evidence. The dashboard keeps the channel contributions and decision path visible."

## 1:35–2:00 — Decision and virtual route

Show the material candidate, decision tier, and virtual route policy.

"The system separates identifying a material from deciding whether a route is appropriate. A consensus candidate can be marked ready for virtual route simulation. Provisional, conflicting, or risk-sensitive evidence can be held for human confirmation."

## 2:00–2:20 — Diagnostics and evaluation

Show a benchmark or diagnostic export, or point to the relevant dashboard panel.

"SpecEcho also includes object-level benchmarking, audit exports, and downloadable software diagnostics. This helps us evaluate the sensing strategies and understand how the application is behaving."

## 2:20–2:40 — Close

"Our goal is to make material screening more informed by combining sound, vision, and human-aware decisions. SpecEcho goes beyond seeing waste. It listens, observes, evaluates evidence, and helps make smarter sorting decisions."

**Closing line:** "SpecEcho — Giving Waste Sorting a New Sense of Intelligence."

## Recording tips

- Use a quiet environment and confirm the correct microphone is selected.
- Use a known, independently labelled object for the live scan.
- Keep the object clearly inside the camera region.
- Make sure device indicators show live before recording.
- Do not show private local file paths, personal data, API keys, or the contents of local calibration/audit files.
- Describe virtual route outputs as recommendations/simulation, not physical actuation.
