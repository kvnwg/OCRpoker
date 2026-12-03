# OCRpoker / visrec — instructions for Claude sessions

Standalone, offline, camera-based OCR research system (package `visrec`).
Read `MANAGER.md` (state + rules) first if you are the manager session.

## Hard rules
- Offline research only. No live screen/camera capture loops, no integration with
  running applications, no gameplay or strategy features. Recognition code stays
  application-agnostic: interfaces are described by layout YAML files, never by code branches.
- Never fabricate or estimate a measurement. Every number in docs must come from a run
  directory produced by `visrec` (cite it). Label synthetic results as SYNTHETIC.
- Never modify held-out test data or splits to improve results. Develop on `val`;
  test splits (`test_id`, `test_ood`) are for confirmation only (`--allow-test`).
- Preprocessing ops enter a default pipeline only via the ablation protocol
  (`visrec ablate`) + an entry in `configs/promotions.yaml` + `RESEARCH_LOG.md`.
- Never silently guess: a field value is emitted only with status `accepted`.
- No paid compute, no external LLM APIs. $0 budget unless the owner approves.
- Be terse in chat; put results in repo files, not in messages.

## Layout
- `src/visrec/` — types, layout, io, geometry (screen, lens), preprocess (op registry),
  engines (tesseract, rapidocr), validate (normalize, gate, calibration), pipeline,
  temporal (video consensus), quality (IQA), data (manifest, split, synth), augment,
  eval (metrics, runner, ablation, failures, textdet, profiler), tracking, checkpoint, cli,
  physical (marker deck, ingest, sealed hold-out, replay, capture-statistics calibration;
  see docs/PHYSICAL_TESTING.md).
- `configs/` — pipelines, synth, augment, ablation, promotions.yaml.
- `tests/unit` (fast), `tests/regression` (frozen benchmark in `tests/regression/frozen`).

## Commands
```bash
pip install -e '.[all,dev]'          # plus: tesseract binary (brew/apt)
python -m pytest -q                   # all tests
visrec synth --config configs/synth/default.yaml --out data/synth_v1
visrec validate data/synth_v1 && visrec split data/synth_v1
visrec eval data/synth_v1 --config configs/pipelines/baseline_tesseract.yaml --split val
visrec ablate data/synth_v1 --ablation configs/ablation/<file>.yaml
scripts/device_session.sh <session_folder>   # physical captures (owner's Mac), docs/PHYSICAL_TESTING.md
```
`data/` and `runs/` are gitignored; record headline numbers in BENCHMARKS.md with the run name.
