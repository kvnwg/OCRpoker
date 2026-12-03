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
  `configs/physical/holdout.yaml` seal efd77eccc1d9… (session S3; families pf00, pf02, pf04, pf16,
  pf18, pf22), committed before any capture.
- Data: none physical. Harness exercised only by `tests/e2e/test_physical_simulated.py` (SYNTHETIC).
- Result: no numbers recorded (no physical data). Planning table in docs/PHYSICAL_TESTING.md §6 is
  a calculation from stated assumptions, not a measurement.
- Decision: owner captures the pilot P0 first, then S1; thresholds set after the first physical
  baseline (ROADMAP track P).
- Follow-up: re-plan volumes from the measured variance components after S1.

## 2026-12-03 · E002 · Capture-statistics calibration, self-check on a simulated pilot (SYNTHETIC)
- Hypothesis: `visrec physical calibrate` recovers the capture conditions of a session from the marker
  photos alone, and leaves a parameter at its base range when its statistic does not identify it.
- Configuration: `src/visrec/physical/calibrate.py` (n_synth 80, seed 0, media auto = photos),
  base `configs/synth/default.yaml` (unchanged). Kit pk1, re-sealed hold-out efd77eccc1d9…
- Data: SYNTHETIC, the camera simulator photographing the P0 deck (development families only):
  `visrec physical deck --session P0 --display 1280x720 --out data/physical/selfcheck/kit`;
  `visrec physical simulate --deck data/physical/selfcheck/kit/P0 --out data/physical/selfcheck/session_P0 --date 2026-12-03`;
  `visrec physical ingest`, `validate`, `physical split`, then
  `visrec physical calibrate data/physical/selfcheck/ds --config-dir R --report-dir R`
  with R = `reports/physical/sim-pk1-P0-20261203` (committed: `calibration.md/json` and the proposed
  YAML). 20 marker photos (fitted) + 20 of 90 video frames (reported only). Simulator truth of the
  photos (`_truth/truth.json`): screen fraction 0.570–0.642, yaw −3.5…1.5°, pitch −3.2…3.2°,
  roll −5.3…−2.9°, lens k1 0, JPEG 92, noise σ 2, no moiré / motion / defocus / glare.
- Result (SYNTHETIC; validation KS real vs synthetic, base → calibrated): screen fraction
  [0.579, 0.636] (0.632 → 0.163); yaw [−3.29, 0.39] (0.439 → 0.188); pitch [−1.34, 3.02]
  (0.476 → 0.275); roll [−5.21, −3.10] (0.614 → 0.325); JPEG [92, 93] = exactly 92 (0.895 → 0.0);
  lens k1 [−0.0051, 0.0006] (0.511 → 0.262); noise σ [1.34, 3.16] (0.409 → 0.35); motion p 0.0
  (0.386 → 0.162); moiré p 0.13 (0.847 → 0.262: 2 of 20 photos above the presence threshold
  although the truth has none, i.e. false alarms the simulator batch did not show); defocus, glare,
  gain and gamma kept at base (not identifiable on this batch: too few samples after conditioning).
  Video frames of the same session differ strongly from photos (moiré index P50 73.7 vs 14.4, noise
  0.05 vs 1.34): codec and rescaling, which the still-image generator does not simulate.
- Decision: fit on photos by default (`--media auto`), report video statistics for information;
  keep the identifiability gates, local bias correction, prevalence correction and validation revert.
  Development iterations that failed (recorded so they are not retried): mapping direct parameters
  through the broad batch (imported its framing bias); |angle| ranges (cannot represent a one-sided
  tilt); matching moiré presence on the *measured* noise (moiré raises measured noise, so only weak
  moiré survived and presence became unidentifiable); fitting on video frames (above).
- Follow-up: rerun on the real P0; if residual moiré false alarms persist on real photos, add
  simulator samples at the real noise level before trusting the moiré prevalence.
