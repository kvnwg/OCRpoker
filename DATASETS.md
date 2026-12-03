# Datasets

## Directory layout and manifest schema (`src/visrec/data/manifest.py`)

```
<dataset>/manifest.jsonl   one JSON object per sample
<dataset>/layouts/*.yaml   layouts referenced by layout_id
<dataset>/images/...       media, paths relative to the dataset root
<dataset>/splits.json      written by `visrec split`; never hand-edited
```

| Key | Req. | Meaning |
|---|---|---|
| `sample_id` | ✓ | Unique ID |
| `image` *or* `video` + `frame_index` | exactly one | Media path, relative to the dataset root |
| `layout_id` | ✓ | Layout that describes the fields |
| `session_id` | ✓ | Recording session; the unit of hold-out |
| `interface_family` | ✓ | Interface family; the unit of OOD hold-out |
| `source` | ✓ | `camera`, `synthetic` or `screenshot` |
| `labels` | ✓ | `{field: text \| null}`; `null` means present but unreadable |
| `screen_quad` | | TL, TR, BR, BL corners of the display area |
| `capture` | | Free-form capture metadata |
| `tags` | | List of strings |

`Sample.from_dict` rejects missing **and** unknown keys.

`visrec validate` reports these as **errors**:
- duplicate IDs;
- a bad `source`;
- missing media;
- a session that spans two families;
- an unknown layout or field;
- byte-identical images;
- a malformed `screen_quad`.

It reports these as **warnings**:
- labels that don't match a field's pattern;
- unlabelled fields, which are left out of scoring.

## Provenance and authorization for real captures

For `source: camera`, `visrec validate` **requires** these keys in `capture` (missing, empty or
malformed values are errors; `manifest.CAMERA_PROVENANCE_KEYS`):

| Key | Meaning |
|---|---|
| `device_model` | capture device, e.g. `iPhone 15 Pro` (EXIF is cross-checked by ingest) |
| `capture_session` | physical capture session (e.g. `S1`); `session_id` is the per-family hold-out unit |
| `capture_date` | `YYYY-MM-DD` |
| `distance_bucket` | `near` / `mid` / `far` (measured from the marker quad), or `unknown` |
| `angle_bucket` | `frontal` / `oblique` / `steep` (measured by PnP, else the nominal block condition) |
| `lighting` | `room_on` / `dark` / `glare` (nominal, from the deck block or session.yaml) |
| `monitor_model` | the display that was photographed |
| `content_owner` | who owns what is shown on the screen |
| `authorization` | reference to the permission to capture it and use it for research |

Also recorded (not enforced): `license`, `operator`, `consent` (required by policy if any person is
identifiable; the kit shows none). Data without authorization is not ingested. These checks belong
to dataset management (`visrec validate`, `visrec physical ingest`), never to recognition code.
Screenshots (`source: screenshot`) and synthetic data are not subject to the camera keys.

### Physical-kit datasets (`visrec physical ingest`, docs/PHYSICAL_TESTING.md)

Extra `capture` keys written by the kit ingest (informative, not enforced): `capture_uid`,
`slide` (deck code, kind `marker`/`twin`, block, displayed values), `gt` (assignment
`marker_id` / `marker_id+timestamp` / `timestamp` / `sequence` / `sequence+content`, quad source
`markers` / `transferred` / `interpolated` / `nearest`, marker-fit RMS, tags used, slide→image
homography `H`, ring and content quads), `media` (photo, or video + frame + timestamp + step + phase;
`converted_from: heic` for photos the harness converted with `sips`),
`nominal` (block conditions), `pose` (PnP view angle, yaw, pitch, distance in mm when the monitor
width is given), `screen_frac`, `visible_frac`, `text_px`, `clean_image`, `exif`, `kit` (deck id and
hash, seal), `heldout` (`test_id` / `test_ood` / null), `simulated`.

`session_id` is `<capture_uid>__<family>` (a capture session spans several families; the split's
family hold-out needs one family per session id). Video samples reference the original file and the
frame index in decode order; `frame_index/<video>.npz` keeps marker geometry of every decoded frame
for the real-time replay. `ingest_report.json` lists every rejected input with its reason.
**Simulated sessions** (`visrec physical simulate`) are always ingested as `source: synthetic`.

## Split policy (`src/visrec/data/split.py`)

- **`test_ood`** holds whole interface families. They are either listed in `ood_families` or
  chosen by hash (`ood_family_fraction`, 0.25 by default).
- **`train` / `val` / `test_id`** are split by **recording session**, with defaults of
  0.65 / 0.15 / 0.20. All frames of a session land in the same split.
- **Stable assignment:** the split is a pure function of SHA-256(seed, key). Adding samples
  never moves an existing group to a different split.
- **`eval_sources`:** if set (e.g. `[camera]`), samples from other sources go to `train`
  only. Off-source samples from OOD families are dropped, so they can't leak into training.
- **Leakage checks:** `check_leakage` looks for a sample in two splits, a session in two
  splits, and an OOD family outside `test_ood`. `write_splits` refuses to write if it finds
  any. `splits.json` records the manifest SHA-256 and the split config.
- **`session_overrides`** (optional): explicit `session_id -> train|val|test_id`, applied after
  `test_ood` and before the hash.
- **Physical captures** (`visrec physical split`): the sealed `configs/physical/holdout.yaml` decides,
  not the hash: every sample of a held-out capture session (S3) is `test_id`, every sample of a
  held-out family is `test_ood` in every session, development sessions are split train/val by the
  stable hash (no hash-based `test_id`). The command verifies the seal, refuses camera data captured
  before the seal date and records the seal in `splits.json`.

## Rules

- **Raw data is immutable.** Raw test data and the test splits are never modified,
  re-annotated, filtered or re-split to improve results. Corrections are made as a new
  dataset version, with a new manifest hash.
- **Test splits are used for confirmation only.** Development happens on `val`.
  `visrec eval` requires `--allow-test` for `test_*`.
- **Synthetic and physical data stay separate.** Synthetic data (`source: synthetic`,
  `visrec synth`) is used to exercise and stress the pipeline, and is never presented as
  camera evidence:
  - results on it are labelled SYNTHETIC;
  - camera datasets are separate dataset directories, or are split with
    `eval_sources: [camera]`;
  - `/data/` and `/runs/` are gitignored. Only the frozen regression set is
    committed.

## Model and dependency licenses

Checked on 2026-12-03:
- Python packages: from installed package metadata (`importlib.metadata`), versions as in
  `requirements.lock`.
- Upstream projects: from the `LICENSE` file on each official GitHub repo's `main` branch.

| Component | License | Source of verification |
|---|---|---|
| Tesseract OCR (binary; not pip-installed) | Apache-2.0 | github.com/tesseract-ocr/tesseract `LICENSE` |
| tessdata / tessdata_fast / tessdata_best | Apache-2.0 | `LICENSE` in each tesseract-ocr repo |
| pytesseract 0.3.13 | Apache-2.0 | package metadata |
| rapidocr-onnxruntime 1.2.3 (bundles PP-OCRv3 det/rec + ppocr v2.0 cls ONNX models) | Apache-2.0 | package metadata; RapidAI/RapidOCR `LICENSE` |
| PaddleOCR models (upstream of the bundled ONNX) | Apache-2.0 | PaddlePaddle/PaddleOCR `LICENSE` |
| ONNX Runtime 1.29.0 | MIT | package metadata |
| OpenCV (opencv-python-headless / opencv-python 5.1.0.95) | Apache-2.0 | package metadata |
| NumPy 2.5.3 | BSD-3-Clause (plus 0BSD, MIT, Zlib, CC0-1.0 for bundled parts) | package metadata |
| Pillow 13.0.0.post1 | MIT-CMU | package metadata |
| PyYAML 6.0.3 | MIT | package metadata |
| psutil 7.2.2 | BSD-3-Clause | package metadata |

**Unverified:**
- **System Tesseract package:** the exact build and the license of a distro or Homebrew build
  have not been checked. Tesseract is not installed in the cloud container.
- **Model weights vs code license:** that the bundled ONNX weights carry the same license as
  the PaddleOCR code is assumed from the repo `LICENSE`. No separate model card was checked.
- **Transitive dependencies:** the licenses of the packages pulled in indirectly
  (onnxruntime → protobuf, flatbuffers; rapidocr → shapely, pyclipper, six) have not been
  reviewed.
