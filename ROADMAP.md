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
| **P Physical validation** (track, alongside 1–5) | Stage P-A done in simulation only; physical captures (pilot P0 first) not started |

**Acceptance rule.** Synthetic results alone can never satisfy acceptance. Production readiness
requires passing the owner's thresholds on **held-out physical captures** (track P). Development
on synthetic data is fine; claims about real-world accuracy are not.

## P · Physical validation track (`docs/PHYSICAL_TESTING.md`)

The owner photographs and films a deck of the project's own synthetic screens with an iPhone and runs
`scripts/device_session.sh` on the M3. Markers in a ring around every slide give slide identity and
the screen quad, so no manual labelling is needed. Held out **before any capture** by the sealed
`configs/physical/holdout.yaml`: the whole session **S3** (a replicate of S1 + S2 on a different day)
and the families **pf00, pf02, pf04, pf16, pf18, pf22** in every session. The pilot session **P0** is
development data only (development families, listed in `dev_sessions`).

| Stage | Status | Exit |
|---|---|---|
| P-A Kit + harness | **Done in simulation only** | deck + offline slideshow, ingest, sealed hold-out, metrics, replay/stability, capture-statistics calibration, harness; simulated end-to-end test green. SYNTHETIC: says nothing about real cameras |
| P-B Pilot session P0 | Not started | ~20 photos + one 60 s handheld video taken the way the owner normally would (~25 min, estimate); `configs/synth/calibrated_from_<id>.yaml` and its calibration report reviewed and committed. Development only: no acceptance role |
| P-C First physical baseline (S1) | Not started | S1 ingested with `visrec validate` clean; summary reviewed; **owner writes the thresholds below** |
| P-D Development captures (S2, S4) | Not started | reports recorded; data volume re-planned from the measured variance components |
| P-E Held-out capture (S3) | Not started | captured on a different day, ingested and QC-checked, **not evaluated** |
| P-F Acceptance | Not started | one `--allow-test` evaluation (`docs/PHYSICAL_TESTING.md` §8) passes every criterion below |

Acceptance criteria. Every threshold is a placeholder until the owner sets it after the first
physical baseline (P-C); thresholds are written here, with the date, **before** P-F is run and are not
changed after seeing held-out results. Whether a threshold is compared with the point estimate or
with the 95% CI bound (lower bound for accuracies, upper bound for error rates; recommended) is also
the owner's decision.

| Criterion | Held-out data | Threshold | Set by |
|---|---|---|---|
| Field accuracy, marker quads (`oracle`) | S3 (`test_id`); sealed families (`test_ood`) | TBD after first physical baseline | owner |
| Field accuracy, natural detection (`twin_detect` stills; `detect_masked` video) | `test_id`; `test_ood` | TBD after first physical baseline | owner |
| Complete-record accuracy | `test_id`; `test_ood` | TBD after first physical baseline | owner |
| Confident-incorrect rate (accepted but wrong) | `test_id`; `test_ood` | TBD after first physical baseline | owner |
| CER | `test_id`; `test_ood` | TBD after first physical baseline | owner |
| Screen detection: missed / incorrect (IoU < 0.95), `twin_detect` | `test_id` stills | TBD after first physical baseline | owner |
| Calibration (ECE) | `test_id` | TBD after first physical baseline | owner |
| Latency p95 / p99 end to end, native M3 | `test_id` | TBD after first physical baseline | owner |
| Real-time replay drop rate (skip to latest) | S3 videos | TBD after first physical baseline | owner |
| Stability over ≥ 60 min: latency and RSS drift per 10 min, error-rate trend, exceptions, crashes | S4 (development session; exceptions/crashes also on S3 videos) | TBD after first physical baseline | owner |
| Minimum held-out volume (sessions, families, n_eff) | S3, sealed families | planned in `docs/PHYSICAL_TESTING.md` §6; final numbers TBD after re-planning on S1 | owner |

Camera connection stability is not applicable (offline research system: prerecorded files only).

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
- Collect authorized physical-camera captures with full provenance (DATASETS.md), following track P:
  labels, `screen_quad` and `null` for out-of-frame fields come from the deck and the markers
  (`visrec physical ingest`), not from manual annotation.
- Split them with `visrec physical split` (sealed hold-out) so that held-out sessions and families
  never enter development; synthetic data never enters the eval splits.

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
- Video temporal fusion; real-time replay (drop rate, staleness) and long-run stability (track P, S4).
- Stratify results by IQA score and capture condition (the physical reports already break results
  down by measured distance/angle bucket, lighting and block).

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
