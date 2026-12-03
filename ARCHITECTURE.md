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
4. **Recognize**: `engines/` defines `OCREngine.recognize_line(crop, allowed_chars)` and two
   adapters:
   - `tesseract`: Tesseract 5 LSTM, called through pytesseract TSV.
   - `rapidocr`: the PP-OCRv3 det/rec ONNX models from `rapidocr-onnxruntime`, called directly.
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
| `cli.py` | `visrec engines/synth/validate/split/eval/textdet/ablate/calibrate/threshold/recognize/iqa/physical` |
| `physical/` | Physical-camera track (docs/PHYSICAL_TESTING.md): `markers` (AprilTag ring, slide codes, homography), `deck` (kit -> decks, offline HTML slideshow, checklists), `holdout` (sealed held-out assignment), `alignment` (video frames -> timed schedule), `ingest` (session folder -> manifest with provenance), `simulate` (virtual photographer), `stats` (design effects, planning, ICC, cluster bootstrap), `replay` (real-time replay, skip-to-latest, stability), `evaluate` (oracle / detect / cropped-marker / twin / clean, summary), `calibrate` (capture statistics -> calibrated synthetic camera ranges, real-vs-synthetic report) |

`visrec eval` refuses to run on `test_*` splits unless `--allow-test` is passed. The ablation
protocol and `configs/promotions.yaml` (currently empty) are the only route for an op to enter a
default pipeline. The `configs/ablation/` directory referenced in CLAUDE.md does not exist yet.

## Where permission and provenance checks live

Permission and provenance belong to **dataset management**: the manifest's `source` and
`capture` fields, `visrec validate`, the split hashes, and the run provenance in `tracking.py`.
Recognition code (`pipeline.py`, `engines/`, `preprocess/`, `validate/`) takes in-memory arrays
and a layout, and never inspects where the data came from. `validate_dataset` checks
structure, references, duplicate content and the session→family mapping, and for `source: camera`
the provenance and authorization keys listed in DATASETS.md. The physical track's sealed hold-out
is enforced in `physical/holdout.py` (pinned seal) and `visrec physical split`.
