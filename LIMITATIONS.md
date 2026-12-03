# Known limitations

These describe the code at base `69373d3`. Nothing here is an accuracy claim.

- **Only synthetic evidence so far.**
  - There is no real physical-camera data yet.
  - The only runs so far are synthetic smoke runs, so they say nothing about performance on
    real captures.
  - `data/synth/camera.py` is a simulation (moiré, glare, lens, blur, noise, JPEG), not a
    calibrated model of any particular device.
  - The frozen regression set is synthetic too, and it has no recorded baseline yet, so
    `tests/regression` is skipped.
- **The screen detector is classical.** `ContourScreenDetector` finds edges and contour quads
  and scores them by area, rectangularity and aspect ratio. Low contrast, bezel-less screens,
  heavy occlusion and cluttered backgrounds can all defeat it. Failures surface as
  `no_screen` or a bad rectification. `oracle` mode exists to separate these failures from
  recognition errors.
- **Tesseract is sensitive to polarity.**
  - In a 3-image synthetic smoke test (MANAGER.md, not a benchmark), Tesseract misread
    light-on-dark text that had moiré.
  - `normalize_polarity` exists, but the baselines run no preprocessing, and no op has been
    promoted.
- **The confidence gate is provisional.**
  - `min_confidence: 0.5` was not selected on data.
  - No calibrator has been fitted.
  - Engine scores are not calibrated probabilities.
- **GPU and Neural Engine use is not measured.**
  - `eval/profiler.py` measures CPU and memory only, and reports GPU/ANE as `not_measured`.
  - RapidOCR runs on the ONNX Runtime CPU provider by default.
- **Cloud timings are not M3 timings.**
  - Every timing and resource figure produced in the Linux cloud container belongs to that
    machine.
  - None of them may be reported as Apple M3 / macOS performance.
  - Apple Vision cannot run in the cloud at all.
- **Lens correction needs a calibration.** `undistort` runs only when checkerboard-calibrated
  intrinsics for the capture device are configured. No such intrinsics exist yet, and no
  blind correction is ever applied.
- **The engine generation is old.** `rapidocr-onnxruntime<1.3` ships PP-OCRv3. Newer PP-OCR
  models need a different package that has not been evaluated.
- **Two OpenCV wheels are installed.**
  - `rapidocr-onnxruntime` pulls in `opencv-python` alongside the declared
    `opencv-python-headless`.
  - Both are installed at the same version, and `pip check` is clean.
  - Mixing the two wheels can cause import conflicts on some platforms.
- **Authorization is not enforced.** Provenance and authorization fields for real captures are
  only proposed (DATASETS.md), and `visrec validate` does not check them yet.
- **There is no CI.** Tests run only when someone invokes them.

## Engine candidates

Checked on 2026-12-03 against official PaddlePaddle sources only. No accuracy is claimed;
benchmarking is a separate task.

- **PP-OCRv5:** implemented as engine `ppocrv5` (`src/visrec/engines/ppocrv5.py`).
  - It runs the official PaddlePaddle ONNX exports on onnxruntime, on the CPU.
  - It needs no PaddlePaddle runtime and no new Python packages: `onnxruntime` and `pyclipper`
    are already in `requirements.lock`.
  - Weights: run `scripts/fetch_models.py`.
  - **Known behaviour.** The recogniser misreads a wide field crop when the text fills only a
    small part of it. On the clean synthetic render in `tests/unit/test_engines_pipeline.py`,
    `line_mode: rec_only` read "Summit" as "cYumm t".
  - The default `line_mode: det_rec` therefore follows PaddleOCR's own pipeline: it detects the
    text lines inside the crop first, then recognises them.
  - In `rec_only` mode, a blank crop yields a spurious character ('[') rather than nothing.
- **PP-OCRv6: exists.**
  - It was released in PaddleOCR v3.7.0, dated 2026-06-11
    (https://github.com/PaddlePaddle/PaddleOCR/releases, README news entry "2026.06.11").
  - The family is `PP-OCRv6_{tiny,small,medium}_{det,rec}`. The docs give `medium` as the
    default (https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html).
  - **License:** Apache-2.0. The repo `LICENSE`
    (https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE) and the Hugging Face card
    metadata both say so.
  - **ONNX:** official ONNX repos exist under the PaddlePaddle org, e.g.
    https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx and
    https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx (Apache-2.0).
    `rapidocr` 3.10.0 on PyPI bundles converted PP-OCRv6 small det/rec ONNX files as its default.
  - **Caveats:**
    - The sources disagree on language counts (48, 49 or 50) and on parameter counts.
    - The docs state that the v6 metrics are measured on different evaluation sets from v5,
      so the two are not comparable.
    - The same `ppocrv5` pre- and post-processing has not been verified to work for v6.
  - Not implemented here.
