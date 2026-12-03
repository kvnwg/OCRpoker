# Architecture

Describes `src/visrec/` as committed (base `69373d3`). The system is offline only: it processes
image/video files that have already been captured. It has no live capture loop and no link to
any running application.

## Recognition data flow (`pipeline.py`, `RecognitionPipeline.process`)

```
ingest  ──► geometry ─────────────────────────► preprocess ─► recognize ─► validate ─► output
io/images   geometry/lens.undistort (optional)   preprocess/  engines/     validate/    output.py
            frame_ops                            field_ops    recognize_   validators   (JSONL)
            geometry/screen: locate quad ──►     per field    line()       + calibration
            rectify to layout canvas, screen_ops crop
```

1. **Ingest**: `io/images.py` loads images or video frames as BGR uint8 arrays.
2. **Geometry**: `undistort` runs only when `lens_intrinsics` is configured.
   `screen_mode` controls how the screen is found:
   - `detect` uses `ContourScreenDetector` (classical edges + contour quads).
   - `oracle` uses the annotated `screen_quad`.
   - `rectified` treats the whole input as the screen.

   `rectify` then warps the quad to the layout canvas. If no screen is found, every field
   gets the status `no_screen`.
3. **Preprocess**: `preprocess/ops.py` keeps a registry of pure ops (clahe, flatfield,
   moire_suppress, normalize_polarity, binarize_*, …). Pipelines list the ops in config as
   `frame_ops`, `screen_ops` or `field_ops`. Both baseline configs list **no** ops.
4. **Recognize**: `engines/` defines `OCREngine.recognize_line(crop, allowed_chars)` and three
   adapters:
   - `tesseract`: Tesseract 5 LSTM, called through pytesseract TSV.
   - `rapidocr`: the PP-OCRv3 det/rec ONNX models from `rapidocr-onnxruntime`, called directly.
   - `ppocrv5`: the official PaddlePaddle PP-OCRv5 mobile det/rec ONNX exports on onnxruntime
     (CPU). The weights come only from `scripts/fetch_models.py`, which pins them by Hugging Face
     revision and checks their SHA-256 into the gitignored `models/`. By default
     (`line_mode: det_rec`) it detects text lines inside the field crop before recognising them.
5. **Validate**: `validate/validators.validate_field` runs these steps on each field:
   1. normalize the text (`normalize.py`);
   2. match it against the field's regex;
   3. optionally calibrate the confidence (`calibration.py`: Platt or histogram);
   4. apply the `min_confidence` gate.
6. **Output**: `RecordResult.to_dict()` is written as JSONL by `output.py`. Per-stage
   timings are recorded in `timings_ms`.

Video: `temporal.py` segments the video into static windows and fuses the per-frame results.
It votes over **accepted** values only. If the frames disagree, the fused field is
`low_confidence`.

## "No silent guess" status model (`types.py`)

`FieldStatus` has five values: `accepted`, `low_confidence`, `invalid_format`, `not_detected`
and `no_screen`. `FieldResult.value` is filled in **only** when the status is `accepted`. The raw
engine text stays in `raw_text`, but only for diagnostics. A record is `complete` only if every
field is accepted.

Ground-truth labels can be `null`, meaning the field is unreadable. For those fields the correct
output is a status other than `accepted`. The metrics count an accepted unreadable field as
*confident-incorrect* (`eval/metrics.py`).

## Layout as data (`layout.py`)

A `LayoutSpec` YAML file describes an interface:
- the canvas size;
- each field as a normalised `bbox`;
- each field's `kind`, which sets its default regex and charset (integer, decimal, currency,
  percent, time, text), with optional overrides via `pattern`/`charset`.

A new interface is supported by adding a layout file, never by adding a code branch. Each
dataset keeps its layouts in `layouts/*.yaml`, loaded through `LayoutRegistry`.

## Data / eval / tracking side

| Module | Role |
|---|---|
| `data/manifest.py` | Manifest schema, `Dataset`, `validate_dataset` (see DATASETS.md) |
| `data/split.py` | Hash-based session/family splits + `check_leakage` |
| `data/synth/` | Synthetic generator: `render.py` draws generic dashboard interfaces, `camera.py` simulates photographing a screen, `generate.py` writes a manifest |
| `augment/pipeline.py` | Seeded training augmentations that reuse the `camera.py` ops |
| `eval/runner.py`, `metrics.py` | Split evaluation; field/record accuracy, coverage, confident-incorrect, CER, ECE/Brier, session-clustered bootstrap |
| `eval/ablation.py` | One change per variant on `val`; confirmation on test splits only for variants that pass selection (pre-registered criteria) |
| `eval/failures.py` | Assigns one failure category per field |
| `eval/textdet.py` | Text-detection recall on rectified screens |
| `eval/profiler.py` | CPU and memory (psutil); GPU/ANE reported as `not_measured` |
| `quality.py` | IQA scores used for stratification only, not for gating |
| `tracking.py` | Writes `runs/<ts>_<name>/` with config, git state, dataset and split hashes, metrics; `runs/index.jsonl` ledger |
| `checkpoint.py` | SHA-256-verified checkpoints (calibrators today) |
| `cli.py` | `visrec engines/synth/validate/split/eval/textdet/ablate/calibrate/threshold/recognize/iqa` |

`visrec eval` refuses to run on `test_*` splits unless `--allow-test` is passed. The ablation
protocol and `configs/promotions.yaml` (currently empty) are the only route for an op to enter a
default pipeline. The `configs/ablation/` directory referenced in CLAUDE.md does not exist yet.

## Where permission and provenance checks live

Permission and provenance belong to **dataset management**: the manifest's `source` and
`capture` fields, `visrec validate`, the split hashes, and the run provenance in `tracking.py`.
Recognition code (`pipeline.py`, `engines/`, `preprocess/`, `validate/`) takes in-memory arrays
and a layout, and never inspects where the data came from. Today `validate_dataset` checks
structure, references, duplicate content and the session→family mapping. It does **not** yet
enforce the authorization fields proposed in DATASETS.md.

## CI

`.github/workflows/ci.yml` runs on every PR into `main` and every push to `main`: one
`ubuntu-latest` job (Python 3.13, pip cache keyed on `requirements.lock`, 15 min timeout,
superseded runs on the same ref cancelled). Steps: `scripts/check_repo_hygiene.py` (fails on
tracked files > 5 MB, weight/data/credential extensions or names, or anything under `/data`,
`/runs`, `/models`; `tests/regression/frozen/` is exempt from the name rules only), apt
`tesseract-ocr` plus the font packages the synthetic renderer looks for (`find_fonts()`; a
different font set changes seeded renders and failed an engine test on the first run), `pip install -r requirements.lock && pip install -e . --no-deps`,
`python -m pytest -q`. Actions are pinned to commit SHAs, `permissions: contents: read`, no secrets.

Measured locally (2026-12-03, Linux x86_64 cloud container, clean venv, `PIP_NO_CACHE_DIR=1`,
same commands as CI): apt install 4.4 s, pip install 25.7 s, hygiene + pytest 2.5 s
(108 passed, 5 regression tests skipped: no baseline yet), **total 32.6 s**.

Budget: GitHub bills each job rounded up to the whole minute, so a run under 60 s costs
1 minute. At 150 runs/month that is **~150 of the 2,000 free Linux minutes (7.5 %)**; even at
the 15-minute timeout ceiling every run would cost 2,250, so the timeout, not normal use, is the
only way to exceed the allowance.

Measured on GitHub (PR #3, run 47178260347, commit 145efc8, cold pip cache): job wall time
**43 s** (apt + fonts 15 s, pip 11 s, pytest 2 s; 108 passed, 5 skipped), so 1 billed minute
per run and **~150 min/month** at 150 runs.
