# Physical session reports

`scripts/device_session.sh <session folder>` writes one directory per ingested capture here:
`<id>/summary.md` and `<id>/summary.json` (every number cites a run directory under `runs/`),
`<id>/harness.log`, and `<id>/crash.json` if the evaluation failed. For the pilot P0 (or with
`--calibrate`) also `<id>/calibration.md` / `.json`: capture statistics, real vs synthetic
distributions and the proposed `configs/synth/calibrated_from_<id>.yaml`. Ids starting with `sim-`
come from the camera simulator and are SYNTHETIC.

Commit `summary.md`, `summary.json` and the calibration report after review (they are small and
contain no media); photos, videos, datasets (`data/`) and run directories (`runs/`) are never
committed.
Protocol: `docs/PHYSICAL_TESTING.md`.
