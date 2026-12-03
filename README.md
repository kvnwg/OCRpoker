# visrec — camera-based visual recognition engine

Offline research system for extracting structured text from photographs and
prerecorded video of screens. See `CLAUDE.md` for rules and commands,
`MANAGER.md` for project state, `BENCHMARKS.md` for measured results.

Status: Phase 0 (foundation). No validated accuracy claims yet.

Docs: `ARCHITECTURE.md` (modules, data flow), `ROADMAP.md` (phases 0–6), `DATASETS.md`
(manifest, splits, licenses), `LIMITATIONS.md`.

Reproducible install (exact versions in `requirements.lock`):
```bash
pip install -r requirements.lock && pip install -e . --no-deps   # plus the tesseract binary
```
