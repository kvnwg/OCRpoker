# Roadmap

Each phase has exit criteria that can be measured, plus a gate for moving on. Every claim
that a phase is done must cite `runs/` directories, recorded in BENCHMARKS.md or
RESEARCH_LOG.md. The owner sets numeric targets and writes them into the relevant config
**before** the run, never after seeing results. This file deliberately states no accuracy
figures.

| Phase | Status |
|---|---|
| 0 Foundation | **Done** |
| 1 Baselines | Not started |
| 2 Camera robustness | Not started |
| 3 Dataset development | Not started |
| 4 Fine-tuning | Not started |
| 5 Reliability | Not started |
| 6 Release | Not started |

## 0 · Foundation (done)
What exists:
- the pipeline, layout spec, status model, manifest and split tooling;
- the synthetic generator, eval, ablation, tracking and checkpoints;
- 69 unit tests passing and a frozen regression set.

**Gate (met):** `pytest -q` is green on a fresh clone.

## 1 · Baselines
- Run tracked `visrec eval` of `baseline_tesseract` and `baseline_rapidocr` on synthetic `val`,
  once with `screen_mode: oracle` and once with `detect`, so that geometry errors are reported
  separately from recognition errors.
- Record a regression baseline so that `tests/regression` stops skipping.
- Fit the acceptance threshold and calibrator on train/val (`visrec threshold`, `calibrate`)
  instead of the provisional `min_confidence: 0.5`.
- Engines still to evaluate:
  - **Apple Vision** needs the owner's Mac. It cannot run in the Linux cloud.
  - **PP-OCRv5** needs a newer RapidOCR/ONNX package than the pinned `rapidocr-onnxruntime<1.3`
    (which ships PP-OCRv3); that package still has to be evaluated.
  - No later PP-OCR version has been verified to exist.

**Exit:**
- Every metric in `eval/metrics.py` is reported, with bootstrap CIs, for each engine × screen mode.
- Latency p50/p95 and peak memory are reported (hardware named).
- The failure breakdown has been produced.
- The regression baseline is committed.

**Gate:** the owner picks the primary engine(s) from the recorded runs.

## 2 · Camera robustness
- Run single-op ablations (`visrec ablate`) for moiré, glare, polarity, blur and perspective.
- Measure screen-detector quality (corner error, quad IoU).
- Calibrate the lens on the owner's capture device.

**Exit:**
- Each candidate op either passes the pre-registered criteria on `val` and is confirmed on
  `test_id`/`test_ood`, or is rejected with a logged reason.
- Every promotion has an entry in `configs/promotions.yaml`.

**Gate:** promotions are recorded in `promotions.yaml` and RESEARCH_LOG.md, and
the confident-incorrect rate has not risen.

## 3 · Dataset development
- Collect authorized physical-camera captures with full provenance (DATASETS.md).
- Annotate them: labels, `screen_quad`, `null` for unreadable fields.
- Split them with `eval_sources: [camera]` so that synthetic data never enters the eval splits.

**Exit:**
- `visrec validate` reports no errors.
- `check_leakage` comes back clean.
- Camera `val`, `test_id` and `test_ood` meet owner-set minimum session and family counts.

**Gate:** the owner signs off on the data's authorization and size.

## 4 · Fine-tuning
- Fine-tune the recognizer on train only, with `augment/` and synthetic data.
- Save checkpoints through `checkpoint.py`.

**Exit:** the fine-tuned model beats the Phase 1 baseline on camera `val`, with the bootstrap
CI lower bound > 0, and the gain is confirmed once on the test splits.

**Gate:** the owner approves any compute that is not $0.

## 5 · Reliability
- Calibration (ECE/Brier) and selective accuracy on held-out camera data.
- Video temporal fusion.
- Stratify results by IQA score and capture condition.

**Exit:**
- Confident-incorrect rate on `test_ood` is at or below an owner-set budget.
- ECE has been reported.
- No regressions on the frozen set.

**Gate:** owner review.

## 6 · Release
Documented install, pinned dependencies, a license review and a final benchmark report
that cites its runs.

**Exit:**
- A clean install from `requirements.lock` passes all tests.
- Every number in the docs is traceable to a run.

**Gate:** the owner approves the release.
