# SpecEcho — Technical Judge Q&A

## 1. Why combine acoustic and optical sensing?
A camera captures visible appearance, while an impact sound can provide complementary information about resonance and damping. Combining both channels gives the screening workflow more evidence than a visual-only approach.

## 2. How does acoustic analysis work?
The application captures microphone input, centers and normalizes the signal, applies a Hann window, computes a real FFT, and derives dominant frequency, spectral centroid, decay ratio, and a normalized spectrum representation.

## 3. What does the optical channel measure?
It analyzes a camera region of interest using visible-light features including brightness, glare ratio, edge density, sharpness, and contrast.

## 4. How does sensor fusion work?
The system creates separate acoustic and optical rule-score maps. It evaluates channel usability and acquisition reliability, normalizes the reliability weights, and combines the modality scores into a fused evidence map.

## 5. How is sensor reliability estimated?
Audio reliability uses capture-quality indicators such as RMS level, peak level, clipping, and usability. Optical reliability considers frame freshness, image sharpness, contrast, exposure, and visual usability.

## 6. Are the reliability weights material-class probabilities?
No. They describe acquisition quality and determine how much each usable channel contributes to the heuristic fusion path. They are not calibrated probabilities that a material label is correct.

## 7. What happens when the sensors disagree?
The fusion layer preserves the disagreement information. Depending on the strength and margin of the available evidence, the system can show a provisional candidate or send the scan for manual review. The route policy independently requires human confirmation for provisional outcomes.

## 8. What happens when one sensor is unavailable?
The system can use a usable single channel to produce a provisional suggestion when the evidence meets its decision gates. The result is marked for verification rather than treated as a two-sensor consensus.

## 9. Does SpecEcho work offline?
The core Flask application, signal processing, optical feature extraction, fusion, and dashboard run locally. The application binds to localhost and does not require a cloud inference API.

## 10. What role does machine learning play?
The application includes an optional local scikit-learn Random Forest calibration path. The rules-based fusion path remains available, and the model workflow is gated by labelled physical-object data and validation requirements.

## 11. How are material categories represented?
The implementation includes material profiles and decision evidence for categories such as metal, rigid plastic, cardboard/fiber, paper/pulp, and a suspected dark-object / NIR-risk review category.

## 12. How is the system evaluated?
Verified samples use physical Object IDs. Repeated scans stay grouped by object. The benchmark reports classification metrics, modality comparisons on common objects, repeated-scan consistency, route-policy counts, and capture-to-classify latency.

## 13. What makes SpecEcho different from an image classifier?
SpecEcho combines acoustic and optical evidence, evaluates capture quality, exposes modality contributions, and separates material assessment from virtual route authorization. It also supports human review and local audit/benchmark tools.

## 14. Does it physically sort objects?
No. This release produces virtual route recommendations and review states in software. Physical gate, conveyor, PLC, servo, or pneumatic actuation is not connected.

## 15. Can the RGB camera identify carbon-black plastic or NIR response?
No. The current RGB channel can flag a dark visible appearance as a possible NIR-risk case. Confirming carbon-black pigment or NIR response requires appropriate NIR-capable sensing or manual inspection.

## 16. How could it integrate with a real recycling facility?
A future pilot could use controlled object presentation, synchronized industrial camera and contact/acoustic sensing, a safety-rated controller, and a guarded diverter. That integration would require independent validation against labelled material samples and the facility's reference process.

## 17. How would you measure environmental impact?
First measure screening quality: object-level precision/recall, false routing, review frequency, and repeat-scan consistency. In a facility trial, compare contamination and recovered material yield against a reference workflow using measured mass and consistent sampling procedures.

## 18. What is the next technical milestone?
Expand the independently labelled object set, freeze the decision logic before collecting a separate holdout set, improve repeated-scan evaluation, and investigate additional sensing such as NIR for material classes that need it.
