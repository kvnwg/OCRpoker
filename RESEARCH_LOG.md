# Research log / experiment ledger

Format per entry: date · ID · hypothesis · configuration (config file + fingerprint) ·
data (dataset, split, manifest sha) · result (run dir, headline numbers) · decision · follow-up.

## 2026-12-03 · E000 · Phase 0 foundation
- Built pipeline, synthetic camera simulator, metrics, ablation protocol, tests.
- Smoke check only (3 synthetic images, not a result): pipeline runs end to end; no claims.
- Decision: proceed to Phase 1 baselines (Tesseract 5.3.4 vs RapidOCR PP-OCRv3).

## 2026-12-03 · E001 · Phase 1 baseline benchmark (SYNTHETIC)
- Hypothesis: none (measurement only). Configs `baseline_tesseract.yaml` (`692e56fa7b3c`), `baseline_rapidocr.yaml` (`40225e6dc637`), unmodified.
- Data: `data/synth_v1` (configs/synth/default.yaml), manifest `4852e9004092…`, splits `359d5e7bc46e…`. Val 30 frames; test_id/test_ood run once.
- Results: see BENCHMARKS.md "Phase 1 baseline" (every row cites its `runs/` dir). Regression baseline recorded in `tests/regression/baseline_metrics.json`.
  Field accuracy detect / oracle / clean, val: Tesseract 0.037 / 0.214 / 0.834; RapidOCR 0.053 / 0.176 / 0.679.
  test_id detect / oracle: Tesseract 0.066 / 0.172, RapidOCR 0.226 / 0.330. test_ood: Tesseract 0.097 / 0.328, RapidOCR 0.130 / 0.306.
- Top failure categories (`failures.json`): `missing` (engine returns no text / no field found) is the #1 category in 9 of 10
  detect/oracle runs on val+test (exception: Tesseract val oracle, `wrong_rejected` 83 > `missing` 40) (e.g. test_id detect: 316/575 Tesseract, 317/575 RapidOCR); #2 `wrong_rejected` (Tesseract), then
  `confident_incorrect/other` (RapidOCR). Clean input: Tesseract `wrong_rejected` 13 + `confident_incorrect/digit_substitution` 8;
  RapidOCR `confident_incorrect/sign_or_symbol` 58/187 — on all 58 readable currency fields it outputs the value without the `£` prefix, rest of string exact (all other kinds error ≤0.05).
- Bottlenecks:
  1. Camera degradation (oracle→clean) is the largest loss: val Tesseract 0.214→0.834, RapidOCR 0.176→0.679; `missing` 40 and 71 of 187 under oracle vs 0 clean.
  2. Screen localisation: found rate 0.99–1.00 but mean IoU 0.85–0.86 and IoU≥0.95 rate 0.00–0.03 on every split; detect→oracle loss up to
     0.23 field accuracy (Tesseract test_ood 0.097→0.328). Mis-registered field crops → `missing`.
  3. Small text: <8 px fields read 0.000 in every detect/oracle run, but 0.867 (Tesseract) / 1.000 (RapidOCR) on clean renders → resolution/blur loss, not font.
  4. Blur: under oracle on val, `motion_blur` tag error rate 0.954 (both engines); `defocus` 0.796 / 0.878.
  5. RapidOCR confidence is poorly gated by `min_confidence: 0.5`: confident-incorrect 0.072–0.332 vs Tesseract 0.017–0.079; ECE up to 0.416.
- Caveat: val (30 frames, 2 families) is not representative — e.g. RapidOCR detect val 0.053 vs test_id 0.226. Suggest the manager/owner
  consider a larger val before Phase 2 decisions (splits NOT changed here).
- Hypotheses for Phase 2 ablations (ranked; not run):
  - H1 Upscale field crops to a fixed target text height (e.g. 32 px) before recognition — targets bottleneck 3 and part of the `missing` category.
  - H2 Deblur/sharpen field or screen crops (unsharp mask; Wiener with estimated PSF) — targets bottleneck 4.
  - H3 Contrast/polarity normalisation (CLAHE, auto-invert light-on-dark, adaptive binarisation for Tesseract) — targets `missing` under oracle.
  - H4 Moiré/JPEG suppression (Gaussian/median/bilateral low-pass, tuned to screen pitch) before H1 — moiré and heavy_jpeg tags 0.77–0.82 error under oracle.
  - H5 Field-crop padding (`field_crop_pad` > 0) and quad corner refinement (sub-pixel / edge-line fit) — targets bottleneck 2; the refinement is a geometry change, may need its own protocol rather than an op.
  - Outside preprocessing (flag for the manager): RapidOCR `£` omission and confidence calibration — use `visrec threshold`/`visrec calibrate` on val per engine before comparing accepted precision.
- Decision: baseline recorded; Phase 2 ablations to start from H1–H4 on val.
