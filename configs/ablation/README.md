# Phase 2 ablations: pre-registration

Committed before any ablation or test-split run (check the git history). The files here are not edited
after results are seen. A changed design gets a new file and a new RESEARCH_LOG entry.

**Data.** `data/v2` = `visrec synth --config configs/synth/v2_portable.yaml` (SYNTHETIC). Its hashes are
checked against `configs/synth/v2_portable.expected.json`, then `visrec validate`, then `visrec split`
with default settings. Splits are never changed.

**Protocol.** `visrec ablate` (`src/visrec/eval/ablation.py`). Each variant is the unmodified baseline
plus ONE modification. Selection is on `val`. A variant passes when all three hold:
- the session-clustered bootstrap 95% CI lower bound of Δ field accuracy is > `min_ci_lo`;
- Δ confident-incorrect rate ≤ `max_confident_incorrect_increase`;
- Δ p95 end-to-end latency ≤ `max_p95_latency_increase_ms`.

Only passing variants are run on `test_id` and `test_ood`. A variant is recommended when it passes
on all three splits.

**Criteria** (set in the Phase 2 task, identical in every file): `min_ci_lo: 0.0`,
`max_confident_incorrect_increase: 0.005`, `max_p95_latency_increase_ms: 150`.

**Stages.**
1. `phase2_{tesseract,rapidocr,ppocrv5}.yaml` use `screen_mode: oracle` (ground-truth quad), so
   preprocessing is isolated from screen detection. There are 11 variants per engine:
   - H1: `rescale_height` 32 and 48
   - H2: `unsharp`
   - H3: `normalize_polarity`, `clahe`, `binarize_adaptive`
   - H4: `moire_suppress`, `median`
   - H5: `field_crop_pad` 0.1 and 0.2
   - `pad`

   Ops run on the field crop just before recognition (`field_ops`), with the default parameters
   from `src/visrec/preprocess/ops.py`, written out in each file.
2. `phase2_<engine>_detect.yaml` takes the variants that passed `val` in stage 1, unchanged, and runs
   them with `screen_mode: detect` (the deployed default) and the same criteria. It is written
   after stage 1 by this rule alone, and is not run when no variant passed stage 1.

**Engine-parameter comparison** (reported apart from the preprocessing results):
`phase2_ppocrv5_line_mode.yaml` compares PP-OCRv5 `det_rec` (baseline) with `rec_only`, using the
same criteria and two-stage rule.

**Every test-split evaluation in Phase 2.** No other test runs happen, and none are repeated with
changed settings.
- (a) `visrec ablate` confirmations, as above.
- (b) The confidence step, per engine, `detect` mode, with `--allow-test`:
  - the unmodified baseline on `test_id` and `test_ood`, once, as the reference;
  - one confirmation per test split, with the calibrator and the threshold chosen on val.

**Confidence step** (per engine, `detect` mode):
1. Fit a Platt calibrator with `visrec calibrate` on the baseline run on `train`.
2. Choose the threshold with `visrec threshold` (target precision 0.99, min support 30) on the
   baseline `val` run with that calibrator applied (`--set calibrator=...`).
3. Run `val` and then the test splits with the calibrator and `min_confidence = threshold`.

If the target is unreachable on val (the threshold is `None`), nothing is confirmed. The test run
then uses the calibrator with `min_confidence` unchanged at 0.5.

ECE before calibration is `calibration_raw` (engine score). ECE after is `calibration` (calibrated
score). Both come from the same test run, and the baseline test run gives the uncalibrated reference.

**Multiplicity.** 34 val comparisons are each tested at 95% (11 variants × 3 engines, plus the line
mode). No correction is applied. The guard against false positives on val is confirmation on two
held-out test splits. No variant is tuned.
