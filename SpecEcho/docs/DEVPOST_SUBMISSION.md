# SpecEcho — Devpost Project Description

### Acoustic-Optical Intelligence for Smarter Waste Sorting

**Listen. See. Understand. Sort Smarter.**

## Inspiration

What if a waste-sorting system could do more than see an object? What if it could listen to it, analyze its characteristics, and combine both forms of information to support a smarter material-identification decision?

That question inspired **SpecEcho**.

Material identification is an important stage in recycling. Before materials can be recovered and reused, they need to be identified and separated. Visual-only approaches can face ambiguity when different materials share similar appearances or when lighting and surface characteristics affect what a camera sees.

We wanted to explore a complementary approach: combine sound and vision to create a more informed material-screening workflow.

## What it does

SpecEcho is an offline-first waste-material screening prototype that combines acoustic sensing, visible-light computer vision, and adaptive sensor fusion.

It captures impact sound through a microphone and analyzes visible object characteristics through a camera. The system evaluates the quality of both channels, combines their material evidence, and produces an explainable assessment with a virtual sorting recommendation.

Its workflow includes:

- **Acoustic intelligence:** extracts frequency-domain and decay characteristics from captured sound.
- **Optical intelligence:** extracts visible-light characteristics such as brightness, glare, edge density, sharpness, and contrast.
- **Adaptive sensor fusion:** weighs usable acoustic and optical evidence according to acquisition reliability.
- **Decision intelligence:** distinguishes consensus and provisional suggestions from ambiguous or manual-review outcomes.
- **Human-in-the-loop review:** sends uncertain or risk-sensitive decisions for confirmation.
- **Offline-first operation:** performs the core screening workflow locally without cloud inference.

Current material profiles include metal, rigid plastic, cardboard/fiber, paper/pulp, and a suspected dark-object / NIR-risk review category.

## How we built it

We built SpecEcho with Python, Flask, OpenCV, NumPy, `sounddevice`, and scikit-learn. The browser dashboard is served through Flask templates and communicates with local API endpoints.

The system separates camera capture, audio capture, event processing, and audit persistence into worker paths. Acoustic processing uses a windowed FFT to derive dominant frequency, spectral centroid, decay ratio, and a normalized spectrum representation. Optical processing examines a camera region of interest and extracts glare, edge density, luminance, sharpness, and contrast features.

The fusion engine evaluates channel usability and acquisition reliability, creates separate acoustic and optical score maps, and combines them into a weighted evidence map. A decision layer explains the selected candidate and whether the result is consensus-based, provisional, or held for human confirmation. A separate route policy produces virtual destination recommendations without controlling physical sorting hardware.

The project also includes object-level benchmarking, audit exports, health checks, and a downloadable software diagnostic report.

## Challenges we overcame

One of the central engineering challenges was combining two sensing methods with very different data characteristics. Sound and images cannot be compared directly, so we built separate feature-extraction paths and an evidence-fusion layer that takes acquisition quality into account.

We also needed the live workflow to remain responsive while camera capture, microphone capture, processing, dashboard updates, and audit writes were happening together. The application uses worker-based processing and non-overlapping dashboard polling to coordinate these responsibilities.

## What we learned

Building SpecEcho showed us that useful multimodal intelligence requires more than adding sensors. Each channel needs to be evaluated for quality, its evidence must be interpreted in context, and disagreement should lead to a deliberate decision path. We also learned the value of object-level evaluation, auditability, and keeping a recommendation separate from the policy that decides whether it should proceed to a virtual route.

## Impact and what comes next

SpecEcho targets material misidentification during waste screening. By combining acoustic and optical evidence, it aims to support better-informed separation decisions and provide a foundation for future evaluation in recycling workflows.

We plan to measure progress through object-level classification metrics, incorrect-routing frequency, human-review frequency, repeated-scan consistency, and capture-to-classification latency. Future facility trials could measure changes in recycling-stream contamination and recovered material yield against a reference process.

Next steps include expanding verified material coverage, improving repeat-scan evaluation, exploring near-infrared sensing as an additional modality, and investigating integration pathways for real sorting infrastructure.

## Our vision

Waste is not simply a collection of discarded objects. It is a collection of materials that can be understood, separated, and given another purpose.

SpecEcho explores a smarter way to begin that process by bringing together sound, vision, and evidence-aware decision-making.

**SpecEcho goes beyond seeing waste. It listens, observes, evaluates evidence, and makes more informed material-sorting decisions.**

**SpecEcho — Giving Waste Sorting a New Sense of Intelligence.**
