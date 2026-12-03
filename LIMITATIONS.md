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
