# Physical-camera validation track

**Status (2026-12-03): kit, harness and statistics are implemented and tested in SIMULATION only.
No physical capture exists yet; physical validation is pending.** Every result produced so far by
this track is SYNTHETIC (the camera simulator photographing the deck) and is labelled as such.

Acceptance never rests on synthetic data. Production readiness requires passing owner-set
thresholds on **held-out physical captures** (ROADMAP.md, track P). This document is the protocol:
what to capture, how ground truth is obtained without manual labelling, how much data is needed and
why, how a short pilot session calibrates the synthetic degradation ranges, and the owner's exact
commands.

Scope: offline only. The monitor shows nothing but this project's own synthetic interface renders
(`data/synth/render.py`); there is no live camera capture, no screen capture of other applications
and no footage of commercial applications.

## 1. What the owner needs

- iPhone (any recent model), a **flat** monitor (curved screens break the planar geometry), the M3 Mac with the repo.
- A tripod or phone clamp (S1, S3, S4; not for the pilot P0), a desk lamp (glare block), optionally a Bluetooth shutter remote or wired EarPods (volume button).
- iPhone settings: Camera > Formats > **Most Compatible** (JPEG photos, H.264 video; HEIC also works on the Mac, `sips` converts it), Live Photo off, flash off, 1x lens, video 1080p 30 fps, HDR video off.
- Monitor: native resolution, 100% scaling, Night Shift / True Tone / auto-brightness off.

## 2. The capture kit

`visrec physical deck --session all --display <W>x<H> --out data/physical/kit` builds one deck per
session for the owner's monitor resolution (build once, keep, reuse for retakes; decks are immutable).
Each deck directory is self-contained and offline: `index.html` (the slideshow), `slides/*.png`
(display resolution, lossless), `content/*.png` (pristine renders), `layouts/`, `deck.json`
(manifest), `checklist.md`, `session_template.yaml`.

**Kit:** 24 interface families `pf00..pf23` from the existing renderer (seed 20261203); every slide has
fresh random values. Config: `configs/physical/kit.yaml`.

**Slide kinds**

| kind | what is on the monitor | used for |
|---|---|---|
| marker | the interface, inset in a thin white ring holding 10 AprilTags, small human-readable ID in the ring | every sample: identity + screen quad from the tags |
| twin | the same values rendered **full-bleed** (fills the display like a full-screen app), no ring, no tags | shown right after its marker slide in tripod blocks: marker-free (unbiased) natural screen detection |
| title / end | instructions / END, tags with a reserved code | never part of the dataset (ignored if photographed) |

**Markers** (`physical/markers.py`): AprilTag 36h11 (in the pinned `opencv-python(-headless)==5.1.0.95`
main module, `cv2.aruco`; no `opencv-contrib` and no new dependency). Four corner tags (ids 0–3) carry
geometry only; the slide code `hi*288 + lo` is written three times per digit (top, bottom and side of
the ring) using disjoint id ranges, so every data tag is self-describing. All copies of a digit must
agree, otherwise the frame is rejected as a conflict: this is how rolling-shutter tears between two
slides are caught. The slide→image homography is fitted to all consistent tag corners (RANSAC) and
accepted only if the tags span ≥ 25% of the ring area with a small reprojection RMS.

**Slideshow keys:** F full screen · H help · → / Space next · ← previous · N / P next / previous
block · R restart block · Space on a timed block's title card: countdown, then automatic playback at
a fixed interval (2 s) with an on-screen HUD `deck · block · step n/N · mm:ss.s` in the ring · A in a
still block: autoplay of its marker slides (for the screen-recorded clean baseline) · L downloads the
playback log (actual display time of every step; ingest uses it if present). Title cards show a
display check (`scale 1.000 ✓` = slides are shown 1:1). The page makes no network requests
(verified in headless Chromium during development; `tests/unit/test_physical_deck_ingest.py`
checks the HTML has no remote references).

## 3. Ground truth without manual labelling (`visrec physical ingest`)

| what | how | recorded as |
|---|---|---|
| field values | from `deck.json` for the identified slide | `labels` |
| slide identity, photo | slide code in the tags; if the digits are unreadable but ≥ 2 tags give geometry, the photo is matched by content NCC among the neighbouring slides of the deck order (accepted only with a clear margin) | `capture.gt.assignment` = `marker_id` / `sequence+content` |
| slide identity, video | timestamp alignment of every frame to the timed schedule (`physical/alignment.py`): offset and clock rate fitted on step boundaries between runs of decoded frames; agreement with decoded frames must be ≥ 95% or the block is not used | `marker_id+timestamp` / `timestamp` |
| screen quad | marker homography → content corners | `screen_quad`, `capture.gt.quad_source=markers` |
| twin quad | homography of the marker photo just before it (tripod), applied to the full-bleed rectangle; verified by content registration (NCC) | `quad_source=transferred` |
| frames without readable tags | geometry interpolated from marker frames of the same step ≤ 0.5 s away, used only to decide which fields are visible; **no** `screen_quad` (excluded from oracle evaluation) | `quad_source=interpolated` / `nearest` |
| visibility | field ink box projected into the frame; < 98% inside the frame → label `null` (correct output: do not accept) | `capture.visible_frac` |
| distance / angle | measured: distance bucket from the fraction of the frame the content spans (near ≥ 0.70, mid ≥ 0.40, far); angle bucket from the PnP view angle (frontal < 15°, oblique < 40°, steep) using EXIF focal length or `camera.focal_35mm`; the block's nominal condition is kept as well | `capture.distance_bucket`, `angle_bucket`, `*_source`, `pose`, `nominal` |
| text size | projected ink-box height in image pixels (same definition as synthetic data) | `capture.text_px` |

Video frames are chosen by **timing only** (3 per display at phases 0.3/0.5/0.7, never within
0.25 s of a slide change), not by whether their markers were readable, so blurred or glared frames
stay in the dataset. Rejected inputs (no readable code and no verifiable twin, conflicts, failed
alignments) are listed with reasons in `ingest_report.json` and in the summary. Nothing is guessed.

**Not labelled:** whether a visible field is humanly legible (glare, occlusion by a finger). The label
is the displayed value; a system that abstains on such a field loses coverage, it is not counted as
confident-incorrect.

**Provenance** (enforced by `visrec validate` for `source: camera`, see DATASETS.md): device model,
capture session, capture date, distance and angle buckets, lighting, monitor model, content owner,
authorization. Simulated sessions are ingested as `source: synthetic` and can never become camera data.

## 4. Marker bias and the cropped-marker path

The ring is not part of any real interface and can bias screen detection:

- the white ring adds high-contrast edges and corners that a real interface does not have;
- with the content inset, the classical detector can lock onto the larger ring/monitor rectangle
  instead of the content (seen in simulated development runs: SYNTHETIC, not a measurement);
- a large white frame can lower the phone's auto-exposure for the content.

Therefore every session report evaluates these modes separately (`physical/evaluate.py`):

| mode | input | measures |
|---|---|---|
| `oracle` | marker photos/frames, quad from the markers | recognition without geometry errors |
| `detect` | raw marker photos/frames, natural detection | **biased** by the ring; reported, never used for acceptance of detection |
| `detect_masked` | the **cropped-marker path**: the ring painted with the surround colour measured just outside it, the blur-wide rim inside the content edge repainted with that side's content colour, feathered with the edge blur measured on the ring; then natural detection | approximate marker-free detection on every sample whose quad was measured from its own markers (photos and video frames; sequence-assigned photos and interpolated frames are left out, their ring position is not known precisely); residual bias: the synthetic surround is uniform |
| `twin_detect` | marker-free full-bleed twins (tripod stills), natural detection | the unbiased natural-detection reference |
| `twin_oracle` | twins with the transferred quad | recognition without the ring (exposure effect) |
| `clean` | the pristine renders of the same slides | upper bound without a camera |

Detection is reported as found / missed / incorrect (IoU < 0.95) / IoU / corner error.

## 5. Sessions

One whole session and whole families are held out **before any capture** by the sealed assignment
`configs/physical/holdout.yaml` (seal `efd77eccc1d9…`, pinned in `src/visrec/physical/holdout.py`;
`visrec physical seal`, ingest, split and `device_session.sh` refuse to run if it was changed):

- **test session: S3**, the whole session (`test_id`);
- **test families: pf00, pf02, pf04, pf16, pf18, pf22** (25%, drawn by a public SHA-256 rank with the
  kit seed, reproducible by anyone), held out in every session (`test_ood`);
- `physical split` refuses camera data captured before the seal date; held-out data is ingested and
  quality-checked but never evaluated, scored, replayed or used for calibration without `--allow-test`;
- **the pilot P0 is development data only**: it shows development families only and is listed in
  `dev_sessions`, so none of it can enter a test split (adding P0 changed the seal file; the held-out
  session and families did not change).

S3 is a **replicate** of S1 + S2 on a different day rather than a new condition type: holding out a
whole condition type (e.g. all handheld video) would leave development blind to it and turn the test
into an out-of-distribution condition test; a replicate gives a clean development-vs-test
comparison and the first estimate of day-to-day (session) variance.

Exact counts come from the kit config; printable checklists: `docs/physical/checklists/P0.md`, `S1..S4.md`
(regenerated by `visrec physical checklist`; a unit test keeps them in sync). Owner times are
**estimates** from the stated time model (3 s per photo, 1.5 min per block change, 1.5 min per video
segment, 20 min set-up and import), not measurements.

| session | role | content | photos | video | est. owner time |
|---|---|---|---|---|---|
| P0 | dev (pilot, first) | captured **the way the owner normally would** (usual distance, angle, room light, handheld): 20 stills of 20 slides + one 60 s handheld video of a timed block; development families only | 20 | 1.0 min | ~25 min |
| S1 | dev | stills: baseline (72 slides + 72 twins), 9 distance × angle cells (near/mid/far × frontal/oblique/steep), dark (24 + 24 twins), glare (24), handheld (24) | 456 (96 twins) | — | ~62 min |
| S2 | dev | handheld video: steady, walk (distance sweep), arc (angle sweep), dark, shake; 96 slides × 2 s each | — | 16.0 min | ~44 min |
| S3 | **held-out (test)** | replicate of S1 + S2 on a different day (may be split into two sittings on that day) | 456 (96 twins) | 16.0 min | ~86 min |
| S4 | dev | extended duration: tripod, 72 slides of the 18 development families cycled 28× at 2 s | — | 67.2 min (unattended) | ~22 min attended |

Total ≈ 4.0 h attended (estimate) plus 67 min unattended recording. Optional clean digital baseline
(item B): a screen recording of a still block in autoplay (key A) or of one timed block, and/or a few
full-screen screenshots, saved in the session folder's `screen_recordings/` / `screenshots/` (~5 min);
it is ingested as `source: screenshot` into a separate dataset and report. The pristine renders
(`clean` mode) are always evaluated with no owner effort.

### Pilot P0 → calibrated synthetic camera ranges (`visrec physical calibrate`)

The synthetic degradation ranges in `configs/synth/default.yaml` were set by guess, and iPhone captures
are expected to be much cleaner. P0 measures how the owner actually captures, before the main
sessions. For P0 the harness runs `visrec physical calibrate` automatically (`--calibrate` does it for
any other development session); it

1. **measures** on every development marker photo/frame, localised by the marker homography and at a
   common reference scale (2000 px image diagonal): text height (px), screen fraction, perspective
   (view angle; signed yaw / pitch / roll from PnP on the marker quad), blur on the ring's straight
   outer edges (isotropic part → defocus, anisotropic part → motion blur), sharpness relative to the
   known render, exposure (per-channel gain, gamma, white balance fitted against the render),
   clipping, glare (smooth residual brightening), noise, moiré (spectral peak-to-floor ratio of the
   flat-region residual), JPEG quality (quantisation tables) and radial lens distortion (all ring-tag
   corners). The ranges are fitted on the **photos** when the session has any: the generator simulates
   still JPEG captures, while video frames also carry codec compression and rescaling (in the simulated
   pilot they show a far higher moiré index and far lower noise than the photos). Video frames
   (evenly subsampled to at most the number of photos) are measured and reported alongside, for
   information; `--media all|photo|video` overrides;
2. **simulates** batches of captures of a small marker deck with the camera simulator (parameters known)
   and measures them with the same code;
3. **proposes** a range only where the batch shows that the statistic identifies the parameter:
   - direct parameters (screen fraction, yaw, pitch, roll, JPEG quality, lens k1; |Spearman| ≥ 0.8):
     [P5, P95] of the real values, shifted by the measurement's local bias (median measured − true on a
     batch simulated with these ranges);
   - indirect parameters, fitted on a second batch that already uses the direct ranges: noise, gain,
     gamma (Spearman ≥ 0.8: isotonic inverse mapping; ≥ 0.5: the batch sub-range closest to the real
     statistic by KS distance) and the effects moiré, glare, motion blur, defocus (presence threshold with
     balanced accuracy ≥ 0.8; prevalence corrected for the threshold's true/false-positive rates,
     Rogan–Gladen). Confounders are conditioned on, e.g. noise is fitted only on simulator samples
     without moiré, motion blur, defocus or glare;
   - **validation**: the proposed config is simulated again; a parameter whose own statistic then
     matches the real data worse (KS + 0.05) than with the base ranges is reverted;
   - everything else keeps its base range, and the report says why (not identifiable, too few samples,
     reverted). Occlusion, frame jitter and the glare spot size are not measurable this way;
4. **writes** `configs/synth/calibrated_from_<id>.yaml` (same schema as `default.yaml` plus a
   `calibration` block naming its source; `default.yaml` is never modified and the command refuses to
   write it) and `reports/physical/<id>/calibration.{md,json}`: base vs proposed range, identifiability
   evidence and decision per parameter, and the side-by-side **real vs synthetic (base) vs synthetic
   (calibrated)** distribution of every statistic (P5 / P50 / P95, KS distance).

Calibration uses development samples only and refuses sealed data and datasets not split under the
current seal. The calibrated config is a new synthetic config; nothing switches to it automatically.
HEIC photos converted by the harness carry `media.converted_from: heic`, and their JPEG quality is not
measured (the tables are those of the conversion). `tests/e2e/test_physical_simulated.py` runs the
harness on a simulated P0 and `tests/unit/test_physical_calibrate.py` checks the identifiability
gates, the sign and bias handling, the prevalence correction and the refusals (SYNTHETIC; the
calibration of the simulator against itself is recorded in RESEARCH_LOG.md, E002).

## 6. Data volume: statistical justification

Outcome: field correct (0/1). Fields are nested in frames, frames in slide displays, displays in
sessions; outcomes within a cluster are correlated, so the effective sample size is
`n_eff = n_fields / DEFF` with the multi-stage design effect

    DEFF = 1 + (m_F − 1)·ρ_F + m_F·(K − 1)·ρ_K

(m_F fields per frame, K frames per display, ρ_F: two fields of one frame, ρ_K: two fields of
different frames of one display). A 95% CI half-width h on a proportion p needs
`n_eff ≥ 1.96²·p(1−p)/h²`: **865 at p = 0.9 and 2,401 at the worst case p = 0.5 for h = ±2%**.

Planning assumptions (NOT measurements; replaced after S1, see below): p = 0.9, ρ_F = 0.2, ρ_K = 0.6,
K = 3, m_F = 5.96 fields per slide (the kit's 24 families). Table from
`visrec physical plan --markdown` (a calculation, not a measurement):

| session | part | photos | video displays | fields | n_eff | ± at p = 0.9 | ± at p = 0.5 |
|---|---|---|---|---|---|---|---|
| P0 | dev | 20 | 30 | 666 | 120 | 5.4% | 8.9% |
| S1 | dev | 270 | 0 | 1635 | 820 | 2.1% | 3.4% |
| S1 | test_ood | 90 | 0 | 510 | 256 | 3.7% | 6.1% |
| S2 | dev | 0 | 360 | 6540 | 715 | 2.2% | 3.7% |
| S2 | test_ood | 0 | 120 | 2040 | 223 | 3.9% | 6.6% |
| S3 | test_id | 270 | 360 | 8175 | 1536 | 1.5% | 2.5% |
| S3 | test_ood | 90 | 120 | 2550 | 479 | 2.7% | 4.5% |
| S4 | dev | 0 | 2016 | 36624 | 4006 | 0.9% | 1.6% |

Twins are excluded from n_eff (near-duplicates of their marker photos). Reading:

- **Held-out session S3 (test_id): n_eff ≈ 1,536 → ±1.5% at p = 0.9, ±2.5% in the worst case.**
  The ±2% target is met for accuracies ≥ ~0.8; S1 and S2 alone meet it only at p ≈ 0.9.
- **test_ood pooled over S1–S3: n_eff ≈ 958 → ±1.9% at p = 0.9**, conditional on the 6 held-out
  families (generalisation to other families needs more families, as with sessions below).
- More frames per display add little (ρ_K is high); more **displays** and more **sessions** do.
  With ρ_F = 0.4, ρ_K = 0.8 the S3 half-width becomes ±1.8% (p = 0.9), ±3.0% (worst case).
- S4 repeats the same 72 slides 28 times: its n_eff overstates the independent information; S4 is
  for stability (drift), not for accuracy claims.

**Session-level effective sample size.** If session-mean accuracy varies between days with SD σ_S
(ρ_S = σ_S²/p(1−p)), K sessions of m fields give `n_eff = K·m / (1 + (m−1)·ρ_S) → K/ρ_S`: no amount of
frames within a session can beat this floor. With one held-out session (and ±1% within-session noise):

| between-session SD | sessions needed for ±2% | ± with one held-out session |
|---|---|---|
| 0.5 points | 1 | ±1.4% |
| 1.0 points | 2 | ±2.2% |
| 2.0 points | 5 | ±4.0% |
| 4.0 points | 16 | ±7.9% |

So one held-out session bounds accuracy *across days* within ±2% only if σ_S ≲ 0.9 points. The CIs
in the reports are therefore stated as conditional on the captured sessions (cluster bootstrap over
slide displays, and over session × family), and the S1-vs-S3 gap is the first evidence about σ_S.
If σ_S turns out larger, more held-out sessions are needed: that is an owner decision.

**Re-planning after S1:** each report estimates ρ_F, ρ_K (and ρ_S once ≥ 3 sessions exist) from its
own data and re-computes this table (section "Re-planned data volume"); manually:
`visrec physical plan --rows runs/<…oracle run>/field_rows.jsonl --markdown`.

## 7. Metrics in `reports/physical/<id>/summary.{md,json}`

Existing definitions (`eval/metrics.py`) are unchanged: field accuracy, record (complete-record)
accuracy, raw accuracy, coverage, accepted precision, confident-incorrect rate and count (incorrect
detections), missing rate (missed detections), CER, ECE / Brier and reliability bins, latency
p50/p95/p99 per stage, CPU time and utilisation, peak RSS. Added for this track:

- cluster-bootstrap 95% CIs (by slide display, i.e. one slide in one photo or one video, and by
  session × family) for field and record accuracy;
- screen detection counts: missed, incorrect (IoU < 0.95);
- variance components (ρ_F, ρ_K, ρ_S) and the re-planned volumes;
- **real-time replay** of every development video: frames fed at the native frame rate on the wall
  clock, the recogniser takes the newest frame when free (**drop policy: skip to latest**), every
  frame it never took is dropped. Frames showing a held-out (sealed) slide are skipped without
  recognition and counted separately (`frames_sealed_skipped`). Reported: frames processed / dropped,
  drop rate, processed fps,
  latency, staleness (wait from arrival to start), end-to-end, decoder lag, field accuracy on scored
  frames, exceptions, crash flag. Default geometry: marker quads from ingest (`--replay-screen oracle`,
  measures the recognition stage); `--replay-screen detect` runs the natural pipeline;
  `--replay virtual` is a deterministic simulated clock with real processing times;
- **stability** over long recordings, per 10-minute window: latency p50/p95/p99 and per field,
  error rate, exceptions, RSS mean/max; drift as least-squares slopes of latency, latency per field
  (robust to which slides a window happened to contain) and RSS (per 10 min) and of the error rate,
  only when the recording spans ≥ 2 windows; peak and over-time memory/CPU samples. S4 cycles the
  same 72 slides (144 s per cycle), so every 10-minute window shows the same content mix;
- **camera connection stability: not applicable** (offline; live camera input is out of scope).

GPU / Neural Engine use is not measured (LIMITATIONS.md). Reports state the hardware; M3 numbers and
Linux-cloud numbers are never mixed.

## 8. Owner's step-by-step commands (M3 Mac)

One time:

```bash
brew install python@3.13 tesseract            # if not present
cd OCRpoker
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.lock && .venv/bin/pip install -e . --no-deps
.venv/bin/visrec physical seal                # must print "sealed": true
.venv/bin/visrec physical deck --session all --display 2560x1440 --out data/physical/kit   # YOUR monitor's resolution
```

`scripts/device_session.sh` reuses this `.venv` (or creates it; `VISREC_VENV` / `VISREC_PYTHON`
override). `requirements.lock` was frozen on Linux; if a pinned wheel is missing on macOS, that is the
known M3 environment follow-up (MANAGER.md), not a reason to change pins here.

Each session — the pilot P0 first, then S1, S2, S3, S4 (S3 on a different day from S1/S2):

```bash
mkdir -p ~/visrec_sessions/S1_2026-12-10/{photos,videos}
cp data/physical/kit/S1/session_template.yaml ~/visrec_sessions/S1_2026-12-10/session.yaml   # edit: date, phone, monitor
open data/physical/kit/S1/index.html          # full screen (F) on the monitor; follow data/physical/kit/S1/checklist.md
# ... capture; import photos into photos/, videos into videos/ (AirDrop or Image Capture) ...
scripts/device_session.sh ~/visrec_sessions/S1_2026-12-10
open reports/physical/pk1-S1-20261210/summary.md
```

The harness verifies the seal, converts HEIC with `sips` (originals untouched), ingests, validates,
splits, evaluates every installed engine and writes `reports/physical/<id>/summary.{md,json}` plus
`harness.log` (a failed evaluation writes `crash.json`). Datasets go to `data/physical/`, run
directories to `runs/` (both gitignored). For S4 the real-time replay takes as long as the recording
(~67 min); `--replay virtual` or `--max-replay-frames N` give a quick look. Commit the summaries
(small, cite their runs); never commit photos, videos or datasets.

After P0: review `reports/physical/<id>/calibration.md` and commit it with
`configs/synth/calibrated_from_<id>.yaml` (small text files). After S1: set the acceptance
thresholds (ROADMAP.md track P) from the first physical baseline, and re-plan (section 6).

Acceptance run (owner, once, after S1–S4 and after the thresholds are written down):

```bash
.venv/bin/visrec physical merge data/physical/pk1-S1-… data/physical/pk1-S2-… data/physical/pk1-S3-… --out data/physical/acceptance
.venv/bin/visrec validate data/physical/acceptance && .venv/bin/visrec physical split data/physical/acceptance
.venv/bin/visrec physical evaluate data/physical/acceptance --configs configs/pipelines/<chosen>.yaml \
    --report-dir reports/physical/acceptance --allow-test --replay off
```

## 9. Development without the phone

`visrec physical simulate --deck <deck> --out <folder>` writes a session folder in the owner's format
by photographing and filming the deck with the camera simulator (tripod and handheld poses, twins,
rolling-shutter tears, a title-card photo and an unrelated photo). `tests/e2e/test_physical_simulated.py`
runs `scripts/device_session.sh` on such sessions and checks what ingest recovered from the markers
against the simulator's ground truth (slide identity of every sample, corner error < 2 px, no torn
frame selected), the sealing of S3, the acceptance path, the replay, the report contents and the
pilot's calibration path (config written, loadable by the generator, `default.yaml` unchanged). It
is SYNTHETIC: it validates the harness, not the camera.

## 10. Limitations

- Nothing here has been run with a real phone, monitor or Mac yet; the e2e test is a simulation.
- The ring biases natural detection (section 4); `detect_masked` is an approximation; `twin_detect`
  exists only for tripod stills.
- Timestamp alignment assumes one uninterrupted run per video and a browser that keeps the schedule;
  the playback log (key L) corrects late or skipped steps; contradictions drop the step.
- Labels are displayed values; legibility under glare/occlusion is not judged.
- Planning numbers are assumptions until replaced by the measured variance components; owner times
  are estimates.
- Calibration moves only parameters whose statistic identifies them on the simulator batch; with ~20
  pilot photos effect prevalences are coarse (0 of 20 still allows up to ~14%, one-sided 95%), and a
  real degradation the simulator cannot produce has no range to calibrate.
- Families are generated from the fonts installed where the deck is built: build the whole kit once
  on the Mac and keep it (deck.json records font hashes and a families fingerprint).
