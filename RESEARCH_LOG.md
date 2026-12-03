# Research log / experiment ledger

Format per entry: date · ID · hypothesis · configuration (config file + fingerprint) ·
data (dataset, split, manifest sha) · result (run dir, headline numbers) · decision · follow-up.

## 2026-12-03 · E000 · Phase 0 foundation
- Built pipeline, synthetic camera simulator, metrics, ablation protocol, tests.
- Smoke check only (3 synthetic images, not a result): pipeline runs end to end; no claims.
- Decision: proceed to Phase 1 baselines (Tesseract 5.3.4 vs RapidOCR PP-OCRv3).

## 2026-12-03 · E001 · Physical-camera validation track (design + harness; no measurement)
- Hypothesis: real-camera accuracy can be measured without manual labelling by photographing a deck
  of our own synthetic screens with AprilTag rings (identity + quad) and aligning video to a timed
  schedule; acceptance must rest on held-out physical captures only.
- Configuration: `configs/physical/kit.yaml` (24 families, 4 sessions), sealed hold-out
  `configs/physical/holdout.yaml` seal 4d001aab33b4… (session S3; families pf00, pf02, pf04, pf16,
  pf18, pf22), committed before any capture.
- Data: none physical. Harness exercised only by `tests/e2e/test_physical_simulated.py` (SYNTHETIC).
- Result: no numbers recorded (no physical data). Planning table in docs/PHYSICAL_TESTING.md §6 is
  a calculation from stated assumptions, not a measurement.
- Decision: owner captures S1 first; thresholds set after the first physical baseline (ROADMAP track P).
- Follow-up: re-plan volumes from the measured variance components after S1.
