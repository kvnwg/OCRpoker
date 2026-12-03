# Benchmarks

Every number here must cite a run directory produced by `visrec` and state the data source.
**SYNTHETIC** results do not predict accuracy on real applications or physical cameras.

## Structure rule: one table per platform

Results from different platforms are never mixed in one table, averaged, or compared without the
platform stated next to every number.

- **Linux cloud** (the managed container): its own table(s), labelled with the container's CPU.
  Timings and resource use there say nothing about Apple hardware.
- **Native Apple Silicon** (macOS arm64, produced by `scripts/m3_benchmark.sh` on the owner's Mac):
  its own table(s), labelled **NATIVE macOS arm64** with chip, RAM and macOS version, citing the
  committed `reports/native/<run id>/summary.md`.
- A run forced on another host (`--force`) is **NON-NATIVE**. It is written to
  `reports/non-native/`, is a script test only, and never goes into the Apple Silicon table.
- Each native table states whether the `v2_portable` dataset was **bit-identical** to the Linux
  reference (`configs/synth/v2_portable.expected.json`) or **differs**. Accuracy is comparable across
  platforms only when the inputs are bit-identical; otherwise say so next to the comparison.
- Quick-mode runs (`--quick`) are smoke tests and are not recorded here.

## Linux cloud

_No benchmark recorded yet (Phase 1 pending)._

## Native Apple Silicon (macOS arm64)

_No native run recorded yet._
