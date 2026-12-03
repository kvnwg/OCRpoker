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
- Standing approvals (owner, 2026-12-03): `main` is the trunk; feature branches + PRs for
  substantive changes; CI must pass before merge; repo private (proprietary IP); keep datasets,
  weights, credentials out of Git; pin deps; CI within free allowance; no paid infra without
  approval; Linux-cloud vs native Apple Silicon results always reported separately.
  Routine engineering within this scope needs no further permission.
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
| Bench - 1: Phase 1 baseline, synthetic ($0) — session_01UoYu8oHUpvEvGoEsM7bVit | bench-1-phase1-baseline | merged (PR 4), archived |
| Docs - 1: core docs + pinned deps ($0) | docs-1-project-docs | merged (PR 1), archived |
| Engines - 1: PP-OCRv5 adapter ($0) — session_01UoYu8qbFUdFkDkbeKVUyzp | engines-1-ppocrv5 | merged (PR 2), archived |
| Infra - 1: CI + hygiene ($0) — session_01UoYu8p4dwjq27UsCfHFFXX | infra-1-ci | merged (PR 3), archived |
| Mac - 1: native M3 benchmark script ($0) — session_01UoYu8rXF999dqGtGZ2tUwK | mac-1-m3-benchmark | merged (PR 6), archived |
| Field - 1: physical-camera protocol + display-and-capture kit ($0) — session_01UoYu8quEx7Ltr11RrCXDUB | field-1-physical-testing | working (+pilot P0, synth calibration) |
| Field - 2: live acquisition harness ($0) — session_01UoYu8sTrH7e4LgWyr5a6PP | field-2-live-acquisition | STOPPED 2026-12-03, archived, not merged |

| Camera - 1: Phase 2 ablations H1-H5 on v2 ($0) — session_01UoYu8qoQDeTouuPcTDrKgQ | camera-1-phase2-ablations | working |

## Queued
- Bench - 2: PP-OCRv5 + v2_portable Linux reference run ($0), after Engines - 1 and Mac - 1.

## Follow-ups (manager-level, unscheduled)
- configs/ablation/ doesn't exist yet: Camera - 1 creates it.
- Provenance/authorization manifest keys are documented but not enforced by `visrec validate`.
- requirements.lock was frozen on Linux/Py3.13; regenerate on the M3.

## Scope (settled 2026-12-03; see docs/TESTING_SCOPE.md; do not re-argue)
- In scope: T1-T6 incl. live iPhone acquisition vs synthetic fixtures / generic controlled simulator.
- Out of scope (tooling limitation): layouts/recognition tuned to poker-table interfaces;
  integration with gameplay/strategy systems.
- Owner's working rules: no attributing intentions; separate facts from assumptions; state
  limitations once, concisely; keep working.

- 2026-12-03: owner stated live capture is needed for GGPoker. Live-capture work (T4) is
  withdrawn; Field - 2 stopped, branch not merged. Not to be rebuilt.

- 2026-12-03: owner restated deliverable as general offline OCR + controlled testing.
  Continue generic offline work under docs/TESTING_SCOPE.md; no poker-table-specific recognition.

- 2026-12-03: owner REPORTED (not independently verified) a GGPoker Game Security arrangement
  (Testing Hub, controlled evaluation, no public real-money play). Noted without adverse inference.
  Engineering boundaries unchanged: no live capture of / recognition tuned to poker-table interfaces.
  Not to be re-argued; continue all supported work.

## Phase 1 headline (SYNTHETIC, Linux; PR #4)
- Field acc val detect/oracle/clean: Tesseract 0.037/0.214/0.834; RapidOCR 0.053/0.176/0.679.
- Bottlenecks: camera degradation > screen localisation; text <8 px unreadable; motion blur.

## Waiting on owner (GitHub UI; the cloud proxy blocks repo-settings writes)
- Set default branch to `main`; make repo private; add branch protection on `main`
  (require PR, require status check "CI", block force-push and deletion).
  On GitHub Free, protection rules on PRIVATE repos are unavailable (needs Pro/Team).
- Run scripts/m3_benchmark.sh on the M3 once Mac - 1 is merged.
- Real, authorized physical-camera captures for any real-world claim.
