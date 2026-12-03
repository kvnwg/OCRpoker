#!/usr/bin/env bash
# Physical-camera session harness for the owner's Mac (also runs on Linux; used by the simulated
# end-to-end test). Ingests one session folder, validates, splits under the sealed hold-out,
# evaluates, and writes reports/physical/<id>/summary.{md,json}.
#
#   scripts/device_session.sh <session_dir> [options]
#
# Options:
#   --deck DIR             deck used for this capture (default: 'deck:' in session.yaml)
#   --config FILE          pipeline config, repeatable (paths with spaces are fine)
#   --configs "A B"        several configs in one space-separated argument
#                          (default: configs/pipelines/baseline_*.yaml with an installed engine)
#   --modes LIST           oracle,detect,detect_masked,twin_detect,twin_oracle,clean (default: all)
#   --replay MODE          wall (default, real time) | virtual | off   (videos only)
#   --replay-screen S      oracle (default: marker geometry, recognition stage) | detect (natural pipeline)
#   --max-replay-frames N  cap replayed frames per video (quick look)
#   --allow-test           OWNER ACCEPTANCE RUN ONLY: also evaluate sealed held-out data
#   --reingest             rebuild the dataset even if it already exists
#   --data-root DIR        default data/physical      --report-root DIR  default reports/physical
#   --runs DIR             default runs               --detect-stride N  marker detection every N video frames
#   --calibrate            also measure capture statistics and write configs/synth/calibrated_from_<id>.yaml
#                          (automatic for the pilot session P0; development data only)
#   --calibrated-config-dir DIR  where the calibrated config goes (default configs/synth)
#   --calibrate-n-synth N  simulator captures per calibration batch (default 80; smaller = quicker, coarser)
#
# Python: $VISREC_PYTHON if set; otherwise a venv at ${VISREC_VENV:-<repo>/.venv} is created from
# requirements.lock (needs Python >= 3.11; on macOS e.g. `brew install python@3.13 tesseract`).
# This script is independent of scripts/m3_benchmark.sh. Bash 3.2 compatible (macOS /bin/bash).
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
SESSION=""; DECK=""; MODES=""; REPLAY="wall"; RSCREEN="oracle"; MAXRF=""; ALLOW_TEST=""; REINGEST=""
CALIBRATE=""; CAL_DIR=""; CAL_N=""
CONFIGS=()   # indexed arrays are bash-3.2 safe; expand with ${a[@]+"${a[@]}"} under set -u
DATA_ROOT="$REPO/data/physical"; REPORT_ROOT="$REPO/reports/physical"; RUNS="$REPO/runs"; STRIDE="1"

die() { echo "device_session: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --deck) DECK="$2"; shift 2 ;;
    --config) CONFIGS+=("$2"); shift 2 ;;
    --configs) for c in $2; do CONFIGS+=("$c"); done; shift 2 ;;
    --modes) MODES="$2"; shift 2 ;;
    --replay) REPLAY="$2"; shift 2 ;;
    --replay-screen) RSCREEN="$2"; shift 2 ;;
    --max-replay-frames) MAXRF="$2"; shift 2 ;;
    --allow-test) ALLOW_TEST="--allow-test"; shift ;;
    --reingest) REINGEST="1"; shift ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --report-root) REPORT_ROOT="$2"; shift 2 ;;
    --runs) RUNS="$2"; shift 2 ;;
    --detect-stride) STRIDE="$2"; shift 2 ;;
    --calibrate) CALIBRATE="1"; shift ;;
    --calibrated-config-dir) CAL_DIR="$2"; shift 2 ;;
    --calibrate-n-synth) CAL_N="$2"; shift 2 ;;
    -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
    -*) die "unknown option $1" ;;
    *) [ -z "$SESSION" ] || die "only one session folder"; SESSION="$1"; shift ;;
  esac
done
[ -n "$SESSION" ] || die "usage: scripts/device_session.sh <session_dir> [options] (see --help)"
[ -f "$SESSION/session.yaml" ] || die "$SESSION/session.yaml not found (copy the deck's session_template.yaml)"
SESSION="$(cd "$SESSION" && pwd)"

# ------------------------------------------------------------------ python environment
sha256() { if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | cut -d' ' -f1; else sha256sum "$1" | cut -d' ' -f1; fi; }
if [ -n "${VISREC_PYTHON:-}" ]; then
  PY="$VISREC_PYTHON"
else
  VENV="${VISREC_VENV:-$REPO/.venv}"
  if [ ! -x "$VENV/bin/python" ]; then
    BASE=""
    for c in python3.13 python3.12 python3.11 python3; do
      if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
        BASE="$c"; break
      fi
    done
    [ -n "$BASE" ] || die "need Python >= 3.11 (macOS: brew install python@3.13)"
    echo "creating venv $VENV with $BASE"
    "$BASE" -m venv "$VENV"
  fi
  PY="$VENV/bin/python"
  LOCK_SHA="$(sha256 "$REPO/requirements.lock")"
  if [ "$(cat "$VENV/.visrec_lock_sha256" 2>/dev/null || true)" != "$LOCK_SHA" ]; then
    "$PY" -m pip install -q --upgrade pip
    "$PY" -m pip install -q -r "$REPO/requirements.lock"
    "$PY" -m pip install -q -e "$REPO" --no-deps
    echo "$LOCK_SHA" > "$VENV/.visrec_lock_sha256"
  fi
fi
V() { "$PY" -m visrec.cli "$@"; }

# ------------------------------------------------------------------ seal + identity
V physical seal >/dev/null || die "the sealed held-out assignment does not verify; nothing was processed"
SESSION_NAME="$("$PY" -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["session"])' "$SESSION/session.yaml")"
DECK_ARG=(); [ -z "$DECK" ] || DECK_ARG=(--deck "$DECK")
UID_CAM="$(V physical uid "$SESSION" ${DECK_ARG[@]+"${DECK_ARG[@]}"} --kind camera)"
REPORT="$REPORT_ROOT/$UID_CAM"
mkdir -p "$REPORT" "$DATA_ROOT" "$RUNS"
LOG="$REPORT/harness.log"
exec > >(tee -a "$LOG") 2>&1
echo "== device_session $(date '+%Y-%m-%d %H:%M:%S') session=$SESSION id=$UID_CAM"
echo "python: $("$PY" -c 'import sys, platform; print(sys.version.split()[0], platform.platform())')"

# ------------------------------------------------------------------ HEIC -> JPEG (macOS sips), originals untouched
# subfolders of photos/ are mirrored (ingest walks them too); hidden files (.DS_Store) are skipped
PHOTOS_ARG=()
if [ -d "$SESSION/photos" ] && [ -n "$(find "$SESSION/photos" -type f \( -iname '*.heic' -o -iname '*.heif' \) | head -n 1)" ]; then
  command -v sips >/dev/null 2>&1 || die "HEIC photos need macOS 'sips' (or set Camera > Formats > Most Compatible)"
  CONV="$SESSION/photos_converted"; mkdir -p "$CONV"
  find "$SESSION/photos" -type f ! -name '.*' | while IFS= read -r f; do
    rel="${f#"$SESSION/photos/"}"; sub="$(dirname "$rel")"; mkdir -p "$CONV/$sub"
    b="$(basename "$rel")"; stem="${b%.*}"
    case "$(echo "${b##*.}" | tr '[:upper:]' '[:lower:]')" in
      heic|heif) [ -f "$CONV/$sub/$stem.jpg" ] || sips -s format jpeg -s formatOptions 95 "$f" --out "$CONV/$sub/$stem.jpg" >/dev/null ;;
      *) [ -e "$CONV/$sub/$b" ] || ln "$f" "$CONV/$sub/$b" 2>/dev/null || cp -p "$f" "$CONV/$sub/$b" ;;
    esac
  done
  PHOTOS_ARG=(--photos-dir "$CONV")
  echo "converted HEIC photos into $CONV"
fi

# ------------------------------------------------------------------ engines / configs
if [ ${#CONFIGS[@]} -eq 0 ]; then
  ENG="$(V engines)"
  for c in "$REPO"/configs/pipelines/baseline_*.yaml; do
    name="$(basename "$c" .yaml)"; name="${name#baseline_}"
    if echo "$ENG" | grep -q "\"$name\""; then CONFIGS+=("$c"); fi
  done
fi
[ ${#CONFIGS[@]} -gt 0 ] || echo "WARNING: no OCR engine installed (pip/brew); only ingest QC will be reported"

run_one() {  # $1 kind (camera|screen)  $2 dataset dir
  # NOTE: called as `run_one ... || STATUS=$?`, where bash ignores `set -e`: every step checks its status.
  local kind="$1" ds="$2" id rep
  id="$(basename "$ds")"; rep="$REPORT_ROOT/$id"; mkdir -p "$rep"
  if [ -d "$ds" ] && [ -n "$REINGEST" ]; then rm -rf "$ds"; fi
  if [ -f "$ds/manifest.jsonl" ]; then
    echo "-- reusing dataset $ds (use --reingest to rebuild)"
  else
    echo "-- ingest ($kind) -> $ds"
    if [ "$kind" = "camera" ]; then
      V physical ingest "$SESSION" --out "$ds" --kind camera ${DECK_ARG[@]+"${DECK_ARG[@]}"} \
        ${PHOTOS_ARG[@]+"${PHOTOS_ARG[@]}"} --detect-stride "$STRIDE" || { echo "ingest FAILED"; return 3; }
    else
      V physical ingest "$SESSION" --out "$ds" --kind screen ${DECK_ARG[@]+"${DECK_ARG[@]}"} \
        --detect-stride "$STRIDE" || { echo "ingest FAILED"; return 3; }
    fi
  fi
  echo "-- validate"; V validate "$ds" --max-warnings 10 || { echo "validation FAILED: fix the session, nothing was evaluated"; return 4; }
  echo "-- split (sealed hold-out)"; V physical split "$ds" >/dev/null || { echo "split FAILED"; return 5; }
  if [ "$kind" = "camera" ] && { [ -n "$CALIBRATE" ] || [ "$SESSION_NAME" = "P0" ]; }; then
    echo "-- calibrate synthetic camera ranges from this session's development data"
    V physical calibrate "$ds" --report-dir "$rep" --config-dir "${CAL_DIR:-$REPO/configs/synth}" \
      ${CAL_N:+--n-synth "$CAL_N"} || { echo "calibration FAILED"; return 6; }
  fi
  if [ ${#CONFIGS[@]} -eq 0 ]; then
    echo "no engines: skipping evaluation"; return 0
  fi
  echo "-- evaluate"
  local extra=()
  [ -z "$MODES" ] || extra+=(--modes "$MODES")
  [ -z "$MAXRF" ] || extra+=(--max-replay-frames "$MAXRF")
  [ -z "$ALLOW_TEST" ] || extra+=(--allow-test)
  set +e
  V physical evaluate "$ds" --configs "${CONFIGS[@]}" --report-dir "$rep" --runs "$RUNS" --replay "$REPLAY" \
    --replay-screen "$RSCREEN" \
    ${extra[@]+"${extra[@]}"}
  local rc=$?
  set -e
  if [ $rc -ne 0 ]; then
    printf '{"crashed": true, "step": "evaluate", "exit_code": %s, "log": "%s"}\n' "$rc" "$LOG" > "$rep/crash.json"
    echo "evaluate FAILED (exit $rc): see $rep/crash.json and $LOG"
    return $rc
  fi
  return 0
}

STATUS=0
run_one camera "$DATA_ROOT/$UID_CAM" || STATUS=$?
HAS_SCREEN=""
for d in screenshots screen_recordings; do
  if [ -d "$SESSION/$d" ] && [ -n "$(ls -A "$SESSION/$d" 2>/dev/null)" ]; then HAS_SCREEN="1"; fi
done
if [ -n "$HAS_SCREEN" ]; then
  UID_SCR="$(V physical uid "$SESSION" ${DECK_ARG[@]+"${DECK_ARG[@]}"} --kind screen)"
  run_one screen "$DATA_ROOT/$UID_SCR" || STATUS=$?
fi
echo "== done (status $STATUS). Summary: $REPORT/summary.md"
exit $STATUS
