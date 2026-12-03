# MANAGER state (read this first; keep it short)

## Standing rules (from owner)
- Manager steers workers; workers do heavy work on their own branch + PR; manager merges.
- Owner decides: money, baseline/gate changes, irreversible actions, outside platforms/permissions, scope.
- Budget: $0 compute. "500k tokens" = auto-compact window per session (set by owner via /autocompact), not a project budget.
- One task per worker. Name: "<Track> - <N>: <what> (<cost>)". Workers report to @parent, don't merge.
- Effort: max for core algorithms/experiment design, high for coding, medium for write-ups.
- Working relationship (owner's standing instructions): owner decides; manager advises,
  implements, delivers. Disagree once with evidence + alternative, then proceed. No speculation
  about the owner. No moving goalposts. Disclose limits upfront. No debates over routine
  engineering. Don't invent requirements or present preferences as owner-approved. Don't reopen
  settled matters without new material evidence. If blocked, say so briefly and keep working
  on unblocked tasks. Be solution-oriented.
- Directive: "OCRPoker — Master R&D Directive" (phases 0–6), summarised in CLAUDE.md hard rules.

## Status (2026-12-03)
- Phase 0 foundation: code + 70 unit tests + frozen regression set committed on
  `claude/lucid-dijkstra-ag7gip` (manager). Regression baseline metrics NOT yet recorded.
- No real camera data yet. All results so far are synthetic smoke runs only.
- Observed (smoke, 3 images, not a benchmark): Tesseract fails on light-on-dark moiré text
  that is legible to humans; clean renders read 100%. Needs proper Phase 1 run.

## Workers
| name | branch | status |
|---|---|---|
| Bench - 1: Phase 1 baseline benchmark ($0) — session_01UoYu8oHUpvEvGoEsM7bVit | bench-1-phase1-baseline | working |
| Docs - 1: core docs + pinned deps ($0) | docs-1-project-docs | merged (PR 1), archived |
| Engines - 1: PP-OCRv5 adapter ($0) — session_01UoYu8qbFUdFkDkbeKVUyzp | engines-1-ppocrv5 | working |

## Queued (not started, to conserve token budget)

- Camera - 1: Phase 2 preprocessing ablations from Bench - 1 hypotheses ($0), after Bench - 1.

## Follow-ups (manager-level, unscheduled)
- configs/ablation/ doesn't exist yet: Camera - 1 creates it.
- Provenance/authorization manifest keys are documented but not enforced by `visrec validate`.
- requirements.lock was frozen on Linux/Py3.13; regenerate on the M3.

## Open decisions for owner
1. Create `main` from the foundation branch so worker PRs have a base? (until then PRs target the manager branch)
2. Add GitHub Actions CI (free tier minutes) for the merge gate?
3. Repo is PUBLIC — intended?
4. Apple Vision benchmark needs the owner's Mac (cannot run in Linux cloud).
5. Real, authorized physical-camera captures needed before any promotion claim.
