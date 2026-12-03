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
- **Physical validation is pending.** The physical-camera kit and harness (docs/PHYSICAL_TESTING.md)
  have only been exercised with the camera simulator (SYNTHETIC end-to-end test). Known design limits:
  the marker ring biases natural screen detection (`detect` is reported but biased; `detect_masked`
  is an approximation; the unbiased `twin_detect` exists only for tripod stills); video labels rely on
  a timestamp alignment that assumes one uninterrupted playback per video; labels are displayed
  values, legibility under glare is not judged; the data-volume plan rests on assumed correlations
  until the first physical session measures them; one held-out session bounds day-to-day variation
  only if it is small (§6 of the protocol).
- **Calibrated synthetic ranges see only what their statistics identify.** `visrec physical calibrate`
  moves a synthetic camera parameter only where a simulator batch shows that a measured statistic tracks
  it; occlusion, frame jitter and the glare spot size are never calibrated; with ~20 pilot photos effect
  prevalences are coarse (0 of 20 still allows up to ~14%, one-sided 95%); the simulator is the
  reference model, so a real degradation it cannot produce (e.g. HDR tone mapping, rolling-shutter
  wobble in stills) has no range to calibrate. JPEG quality is not measured for HEIC captures
  (their JPEG tables are those of the `sips` conversion).
- **Authorization is enforced for camera data only.** `visrec validate` requires the provenance and
  authorization keys for `source: camera` (DATASETS.md); screenshots and synthetic data are exempt.
- **There is no CI.** Tests run only when someone invokes them.
