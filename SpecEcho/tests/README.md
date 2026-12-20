# SpecEcho automated tests

Run from the project root:

```bash
python tests/run_portable_tests.py
```

The suite is hardware-independent and does not start camera or microphone streams. It covers acoustic feature extraction, object-level model validation, score normalization and ambiguity handling, audio/visual quality gates, audit persistence, batch exports, benchmark split integrity, holdout/calibration separation, virtual-route guardrails, diagnostic export behavior, and dashboard polling contracts.

The SpecEcho 4.3.2 release package was verified with 68 passing portable tests. Generated fixtures and test doubles validate software paths; they do not establish real-material accuracy or live device behavior.
