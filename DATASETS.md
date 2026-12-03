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

The schema has no dedicated provenance keys. Until it does, put them inside `capture` (allowed
today). **Proposed** keys for `source: camera`, not yet enforced by code:

- `device`, `lens`, `operator`, `captured_at`
- `content_owner`: who owns what is shown on the screen
- `authorization`: a reference to written permission to photograph it and use it for research
- `license`: the terms under which the data may be used
- `consent`: required if any person is identifiable

Checking these belongs to dataset management (`visrec validate`, ingest scripts), never to
recognition code. Data without authorization is not ingested.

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
| PP-OCRv5_mobile_det / PP-OCRv5_mobile_rec / en_PP-OCRv5_mobile_rec ONNX (official PaddlePaddle exports, fetched by `scripts/fetch_models.py`, not committed) | Apache-2.0 | `license: apache-2.0` in each Hugging Face model card (huggingface.co/PaddlePaddle/`<name>`_onnx at the revision pinned in `engines/ppocrv5.py`) |
| ONNX Runtime 1.29.0 (also used by the `ppocrv5` engine) | MIT | package metadata |
| pyclipper 1.4.0 (`ppocrv5` extra; also a rapidocr dependency) | MIT | package metadata |
| OpenCV (opencv-python-headless / opencv-python 5.1.0.95) | Apache-2.0 | package metadata |
| NumPy 2.5.3 | BSD-3-Clause (plus 0BSD, MIT, Zlib, CC0-1.0 for bundled parts) | package metadata |
| Pillow 13.0.0 | MIT-CMU | package metadata |
| PyYAML 6.0.3 | MIT | package metadata |
| psutil 7.2.2 | BSD-3-Clause | package metadata |
| Vendored fonts in `assets/fonts/` (DejaVu 2.37; Liberation 2.1.5; JetBrains Mono 2.304) | Bitstream Vera (+ public-domain DejaVu changes); SIL OFL 1.1; SIL OFL 1.1 | license files and provenance in `assets/fonts/` (Debian package copyright files; font name tables) |

**Unverified:**
- **System Tesseract package:** the exact build and the license of a distro or Homebrew build
  have not been checked. Tesseract is not installed in the cloud container.
- **Model weights vs code license:** that the ONNX weights bundled in rapidocr-onnxruntime
  carry the same license as the PaddleOCR code is assumed from the repo `LICENSE`. No separate
  model card was checked. The PP-OCRv5 ONNX license comes from the Hugging Face card metadata
  only. The `en_PP-OCRv5_mobile_rec_onnx` card contains nothing but that metadata. No `NOTICE`
  file or model-specific terms were found, and none were looked for beyond the card.
- **Transitive dependencies:** the licenses of the packages pulled in indirectly
  (onnxruntime → protobuf, flatbuffers; rapidocr → shapely, pyclipper, six) have not been
  reviewed.
