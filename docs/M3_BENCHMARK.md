# Native Apple Silicon benchmark (M3, 8 GB)

One command runs a reproducible benchmark natively on the owner's Mac and writes a small report
that can be sent back. The results are labelled **NATIVE macOS arm64** and are never mixed with the
Linux cloud results (see the structure rule in `BENCHMARKS.md`).

> **Required:** macOS **15 or newer** on Apple Silicon, and Python **3.12 or newer** (arm64).
> The script checks both and stops with a clear message otherwise. Fix:
>
> ```bash
> brew install python@3.12 tesseract      # Python >= 3.12 and Tesseract
> # macOS older than 15: update macOS (System Settings → General → Software Update)
> ```
>
> Why: the pinned `opencv-python(-headless)==5.1.0.95` has macOS arm64 wheels only for macOS ≥ 15,
> and the pinned `numpy==2.5.3` needs Python ≥ 3.12. Versions are never floated to work around this.

> **Status:** the script has been tested end to end only on Linux x86_64 with `--force`
> (labelled NON-NATIVE there). It has **not** been run on a Mac yet. The first Mac run is its
> validation; if a step fails, send the `summary.md` (it lists failed steps) and the step log.

## Prerequisites

| need | how | notes |
|---|---|---|
| macOS 15 or newer, Apple Silicon | — | Checked by the script. The pinned `opencv-python(-headless)==5.1.0.95` publishes macOS arm64 wheels only for macOS ≥ 15. |
| Native arm64 terminal | Terminal / iTerm, *not* "Open using Rosetta" | The script refuses to run under Rosetta. |
| Python 3.12 or 3.13, arm64 | `brew install python@3.12` | Checked by the script, which picks `python3.13`, `python3.12`, then `python3` (first one ≥ 3.12). The pinned `numpy==2.5.3` needs ≥ 3.12. Override with `--python /path/to/python3`. macOS's own `/usr/bin/python3` is too old. |
| Tesseract | `brew install tesseract` | Must be on `PATH`. The script never installs it. |
| PP-OCRv5 models (optional) | `.venv-m3/bin/python scripts/fetch_models.py` after the first run | `baseline_ppocrv5.yaml` runs only if its models are present in `models/` (SHA-256 verified). Otherwise it is skipped, and the skip is printed and listed in `summary.md`. The script never downloads models itself. |
| Network (first run only) | — | `pip` downloads the pinned wheels from PyPI into `.venv-m3/`. Nothing is installed system-wide. |
| Disk | about 1 GB free | `.venv-m3/` (packages, including the bundled RapidOCR ONNX models) plus `data/v2_portable/` (768 images plus clean renders, 147 MB on Linux). |

## Commands

From the repository root:

```bash
git fetch origin && git checkout main && git pull     # or the branch you were asked to test
bash scripts/m3_benchmark.sh --quick                   # optional: ~1–2 min smoke test
bash scripts/m3_benchmark.sh                           # the benchmark
```

Options:

- `--quick`: a few samples per step (4 frozen images per config, a 96-image `v2_portable_quick`
  dataset (one frame per session), `--limit 4` on evals). Checks that everything works. It is not a benchmark.
- `--include-test`: also evaluates the `test_id` and `test_ood` splits (with `--allow-test`). By
  default only `val` is evaluated. Test splits are for confirmation, never for development, so use
  this only when asked to.
- `--force`: run on a host that is not macOS arm64. Results are labelled **NON-NATIVE** and are
  written to `reports/non-native/` instead of `reports/native/`.
- `--python PATH`: use this Python to create the venv.

The script is idempotent and safe to re-run:

- `.venv-m3/` is reused while `requirements.lock` and the Python version are unchanged.
- `data/v2_portable/` and its `splits.json` are reused if present. Their hashes are checked on every run.
- Each run writes a new report directory, and earlier reports are left untouched.

Close other heavy apps before a timed run: with 8 GB of RAM, memory pressure changes latency. Steps
run one after another, never in parallel.

## What it runs

1. **Preflight.** Checks for macOS ≥ 15 on arm64 (and that Rosetta is not translating), Python ≥ 3.12,
   and `tesseract` on `PATH`.
2. **Environment.** Creates `.venv-m3`, then runs `pip install --only-binary=:all: -r requirements.lock`
   and `pip install -e . --no-deps`.
   - If a pinned version has no wheel for this Mac, the script stops and names that package.
     It never floats a version.
3. **Frozen regression set** (`tests/regression/frozen`, 32 images, committed, so byte-identical on
   every platform).
   - Runs every `configs/pipelines/baseline_*.yaml` whose engine is installed. That includes
     `baseline_ppocrv5.yaml` when its models have been fetched; otherwise it is skipped with a printed note.
   - Each config runs in `detect` mode (the screen is found by the detector) and in `oracle` mode
     (the true screen corners are given).
4. **v2_portable** (12 families × 8 sessions × 8 frames = 768 images, SYNTHETIC).
   - Generates the dataset from `configs/synth/v2_portable.yaml`, using only the vendored fonts in
     `assets/fonts/`.
   - Checks its hashes against the Linux reference, then runs `visrec validate` and `visrec split`.
   - Runs `visrec eval` on `val` for each baseline config (camera input, `detect` mode). With
     `--include-test`, it also runs `test_id` and `test_ood`.
   - Runs `visrec textdet` on `val` for each installed engine.
5. **Summary.** Writes `summary.md` and `summary.json`.

## Expected runtime

The M3 column is an **estimate**, not a measurement: the M3 has not been timed. The Linux column
was measured in the cloud container (4 vCPU Intel Xeon @ 2.3 GHz, 15.7 GB) on 2026-12-03, with the
forced full run `3a4b9a8152-20261203T192703Z` (3 configs: tesseract, rapidocr, ppocrv5, with
PP-OCRv5 models fetched) and two reference generations of `v2_portable`.

| step | Linux cloud (measured) | M3 (estimate) |
|---|---|---|
| first-run venv install (`.venv-m3`) | network-bound; not timed | 1–3 min |
| generate `v2_portable`, 768 images (first run only) | 385.5 s and 373.3 s (two runs) | ≤ 6.5 min |
| frozen set, 3 configs × detect/oracle | 52.5 s | ≤ 1 min |
| validate + split | ≈ 4 s | < 10 s |
| eval `val` (80 images), 3 configs | 82.0 s | ≤ 1.5 min |
| textdet `val`, 3 engines | 86.3 s | ≤ 1.5 min |
| **total, first run** | **≈ 10.2 min** (generation + 3m48s for the remaining steps) | **≈ 11–14 min, including venv** |
| **total, re-run** (venv and dataset reused) | **3m48s** | **≤ 4 min** |
| `--quick` (first run, 96-image dataset) | ≈ 1.1 min with 2 configs (48 s generation + 17 s of other steps) | ≤ 2 min |

Without the PP-OCRv5 models, the ppocrv5 rows are skipped. The re-run then measured 2m45s on Linux.

How the estimate was made: the M3 figures assume the M3 is at least as fast per core as this cloud
vCPU, since every step is CPU-bound and runs sequentially. That assumption is not verified.

- Even if the M3 were 2× slower, the first run would stay under the 30-minute target.
- The largest unknown is Homebrew Tesseract's threading (OpenMP) on macOS. It dominates the
  Tesseract rows.
- Peak memory in the Linux run was 280 MB, well below 8 GB.

## Outputs

```
reports/native/<host id>-<UTC timestamp>/summary.md     human-readable report (commit this)
reports/native/<host id>-<UTC timestamp>/summary.json   same data, machine-readable (commit this)
runs/native/<run id>/                                   full run dirs, logs, per-field rows (gitignored)
```

- **Host id.** The first 10 hex digits of SHA-256(salt + hostname).
  - The random salt is in `.m3_host_salt`, which is gitignored and never leaves the Mac.
  - The raw hostname is never written anywhere.
- **Quick runs.** Their run id gets a `-quick` suffix.

What each part of `summary.md` means:

| section | meaning |
|---|---|
| label | **NATIVE macOS arm64**, or **NON-NATIVE …** for a forced run on another host. |
| Environment | macOS version and build, chip (`sysctl machdep.cpu.brand_string`), RAM, logical CPUs, whether Rosetta is translating, Python, every package version and whether it matches `requirements.lock`, ONNX Runtime execution providers, Tesseract version, available engines, git commit (and whether `src/` or `configs/` had local edits). |
| Dataset hashes | For `frozen` and `v2_portable`: manifest SHA-256, SHA-256 of the sorted per-image SHA list, and the status. **bit-identical** means the same bytes as the Linux reference in `configs/synth/v2_portable.expected.json`. **differs** is possible on macOS, because OpenCV, libjpeg or FreeType builds can change warps, JPEG bytes or glyph rasterisation. It is reported, not treated as an error. Accuracy is directly comparable with Linux only when the dataset is bit-identical. |
| Results: field acc | Headline metric: the share of readable labelled fields that were emitted with status `accepted` *and* were correct. |
| raw acc | The engine's top reading was correct, whatever the confidence gate decided. |
| record acc | Every field of the image was correct. |
| coverage | The share of readable fields that were accepted. |
| conf.-incorrect | Accepted but wrong: the safety metric. Lower is better. |
| p50 / p95 / p99 ms | End-to-end latency per image (load + localisation + OCR + validation). The first (warm-up) image is excluded. |
| peak RSS MB | Peak resident memory, including child processes (Tesseract), sampled every 50 ms. |
| CPU cores / CPU % machine | CPU-seconds ÷ wall-seconds (1.0 = one core fully busy), and the same as a % of all logical cores. |
| GPU | Always `not_measured`. GPU and Neural Engine use need `powermetrics` (root) and are not collected. ONNX Runtime uses its CPU provider. |
| Text detection | Recall of the labelled fields' text boxes on rectified screens (IoU ≥ 0.5), plus detector latency. |
| Steps | Wall time and status of each step. A failed step is marked FAILED (and the script exits non-zero), but the other steps still run. |

All data is **SYNTHETIC**. None of these numbers predicts accuracy on real camera captures.

## Sending results back

Either:

```bash
git checkout -b results/m3-$(date -u +%Y%m%d)
git add reports/native/<run id>/
git commit -m "M3 native benchmark results <run id>"
git push -u origin results/m3-$(date -u +%Y%m%d)
```

or send the single file `reports/native/<run id>/summary.md`. The script prints the exact path and
commands when it finishes.

- **What to commit.** Only `reports/native/…`, which is small text.
- **What never to commit.** `data/`, `runs/`, `.venv-m3/` and `.m3_host_salt`. All four are gitignored.
- **If a step failed.** Also attach `runs/native/<run id>/logs/<step>.log`. Logs can contain local
  file paths, so check them before sharing.
