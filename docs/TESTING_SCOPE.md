# Supported testing scope

Purpose: a single, stable statement of what this project's engineering covers, so that
acceptance criteria can be set without re-negotiating scope.

## In scope (fundamental computer-vision research and testing)
| Track | Input | Content shown on screen |
|---|---|---|
| T1 Clean digital baseline | screenshots / screen recordings | project synthetic fixtures |
| T2 Physical stills | iPhone photographs | project synthetic fixtures |
| T3 Offline video | prerecorded iPhone video, real-time replay | project synthetic fixtures |
| T4 Live acquisition | iPhone as a live camera on the Mac (e.g. Continuity Camera / USB) | project synthetic fixtures, or a controlled simulator showing generic interfaces |
| T5 Extended duration | T3/T4 sessions of 60+ minutes | as above |
| T6 Held-out evaluation | sealed sessions + interface families, never used in development | as above |

Measured: CER, field accuracy, complete-record accuracy, missing/incorrect detections,
confidence calibration, camera connection stability (disconnects, reconnect time, frame gaps),
autofocus/exposure fluctuation, glass-to-result latency, dropped frames, CPU and memory,
and drift over extended sessions.

Authorized offline datasets supplied by the owner are ingested through dataset management
(provenance and permission fields are checked by `visrec validate`); recognition code stays
source-agnostic.

## Out of scope (engineering limitation of this project's tooling)
- Layouts, datasets or recognition tuned to poker-table interfaces (commercial clients or
  poker-table simulators), and any integration with gameplay or strategy systems.

## Acceptance rule
Production readiness requires meeting owner-set thresholds on held-out PHYSICAL captures
(T2–T5). Synthetic results alone never satisfy acceptance. Linux-cloud and native Apple
Silicon results are reported separately.
