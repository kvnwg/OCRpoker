# Physical session reports

`scripts/device_session.sh <session folder>` writes one directory per ingested capture here:
`<id>/summary.md` and `<id>/summary.json` (every number cites a run directory under `runs/`),
`<id>/harness.log`, and `<id>/crash.json` if the evaluation failed. Ids starting with `sim-` come
from the camera simulator and are SYNTHETIC.

Commit `summary.md` and `summary.json` after review (they are small and contain no media);
photos, videos, datasets (`data/`) and run directories (`runs/`) are never committed.
Protocol: `docs/PHYSICAL_TESTING.md`.
