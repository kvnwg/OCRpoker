#!/usr/bin/env bash
# Native Apple Silicon (M3) benchmark for visrec. Run from the repo root:
#
#     bash scripts/m3_benchmark.sh            # full benchmark (macOS arm64 only)
#     bash scripts/m3_benchmark.sh --quick    # smoke test: a few samples per step
#     bash scripts/m3_benchmark.sh --force    # run on a non-Apple-Silicon host; results labelled NON-NATIVE
#     bash scripts/m3_benchmark.sh --include-test   # ALSO eval test_id + test_ood (confirmation runs only)
#
# Default: frozen regression set + v2_portable `val` split only. Test splits are for confirmation,
# never for development (CLAUDE.md); they are evaluated only with --include-test.
#
# See docs/M3_BENCHMARK.md. Installs nothing system-wide: everything goes into .venv-m3/,
# data/, runs/ and reports/ inside the repo. Written for macOS's stock bash 3.2.
set -euo pipefail

FORCE=0; QUICK=0; INCLUDE_TEST=0; PY_OVERRIDE="${PYTHON:-}"
usage() { awk 'NR>1 && !/^#/ {exit} NR>1 {sub(/^# ?/, ""); print}' "$0"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --force) FORCE=1 ;;
    --quick) QUICK=1 ;;
    --include-test) INCLUDE_TEST=1 ;;
    --python) shift; PY_OVERRIDE="${1:-}" ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if [ ! -f scripts/m3_benchmark.sh ] || [ ! -f requirements.lock ]; then
  echo "run this from the repository root: bash scripts/m3_benchmark.sh" >&2; exit 2
fi
ROOT="$(pwd)"
VENV="$ROOT/.venv-m3"
die() { echo "ERROR: $*" >&2; exit 1; }
say() { echo "[m3-bench] $*"; }

# ------------------------------------------------------------------------------- 1. preflight
OS="$(uname -s)"; ARCH="$(uname -m)"
NATIVE=0
if [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ]; then
  NATIVE=1
  if [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = "1" ]; then
    NATIVE=0
    [ "$FORCE" = 1 ] || die "this shell runs under Rosetta (x86_64 translation). Open a native arm64 terminal, or pass --force (results are then labelled NON-NATIVE)."
  fi
elif [ "$FORCE" = 1 ]; then
  say "WARNING: $OS/$ARCH is not macOS arm64. Continuing because of --force; results are labelled NON-NATIVE and written to reports/non-native/."
else
  die "this benchmark is for macOS on Apple Silicon (found $OS/$ARCH). Use --force to run anyway; results are then labelled NON-NATIVE."
fi
if [ "$OS" = "Darwin" ]; then
  MACOS_VER="$(sw_vers -productVersion 2>/dev/null || echo 0)"
  MACOS_MAJOR="${MACOS_VER%%.*}"
  case "$MACOS_MAJOR" in ''|*[!0-9]*) MACOS_MAJOR=0 ;; esac
  if [ "$MACOS_MAJOR" -lt 15 ]; then
    die "macOS $MACOS_VER found; macOS 15 or newer is required (the pinned opencv-python(-headless)==5.1.0.95 publishes macOS arm64 wheels only for macOS >= 15). Update macOS, then re-run."
  fi
fi

# Python >= 3.12 (the pinned numpy==2.5.3 needs >= 3.12; requirements.lock was frozen on 3.13).
PY_BASE=""
for cand in "$PY_OVERRIDE" python3.13 python3.12 python3; do
  [ -n "$cand" ] || continue
  command -v "$cand" >/dev/null 2>&1 || continue
  if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null; then
    PY_BASE="$(command -v "$cand")"; break
  fi
done
if [ -z "$PY_BASE" ]; then
  [ -n "$PY_OVERRIDE" ] && say "note: --python/\$PYTHON '$PY_OVERRIDE' is missing or older than 3.12"
  die "Python >= 3.12 not found (tried python3.13, python3.12, python3). Install it with:  brew install python@3.12 tesseract"
fi
PY_BASE_VER="$("$PY_BASE" -c 'import platform; print(platform.python_version())')"
PY_BASE_ARCH="$("$PY_BASE" -c 'import platform; print(platform.machine())')"
if [ "$NATIVE" = 1 ] && [ "$PY_BASE_ARCH" != "arm64" ]; then
  die "$PY_BASE is an $PY_BASE_ARCH build (Rosetta). Use a native arm64 Python, e.g. Homebrew's /opt/homebrew/bin/python3.13."
fi
say "python: $PY_BASE_VER ($PY_BASE_ARCH)"

command -v tesseract >/dev/null 2>&1 || die "tesseract not found on PATH. Install it with:  brew install tesseract   (then re-run this script)"
say "tesseract: $(tesseract --version 2>&1 | head -n 1)"

# ------------------------------------------------------------------------------- 2. venv
LOCK_SHA="$("$PY_BASE" -c 'import hashlib; print(hashlib.sha256(open("requirements.lock","rb").read() + open("pyproject.toml","rb").read()).hexdigest())')"
STAMP_WANT="$LOCK_SHA python-$PY_BASE_VER"
if [ -x "$VENV/bin/python" ] && [ "$(cat "$VENV/.m3-stamp" 2>/dev/null || true)" = "$STAMP_WANT" ]; then
  say "reusing $VENV (requirements.lock and pyproject.toml unchanged)"
else
  say "creating $VENV"
  rm -rf "$VENV"
  "$PY_BASE" -m venv "$VENV"
  PIPLOG="$(mktemp -t m3pip.XXXXXX)"
  # Binary wheels only: never build pinned packages from source, never float versions.
  if ! "$VENV/bin/python" -m pip install --disable-pip-version-check --only-binary=:all: \
        -r requirements.lock >"$PIPLOG" 2>&1; then
    tail -n 15 "$PIPLOG" >&2
    echo "" >&2
    echo "ERROR: pip could not install requirements.lock. Checking each pin for a binary wheel for this platform:" >&2
    TMPD="$(mktemp -d -t m3whl.XXXXXX)"
    grep -vE '^[[:space:]]*(#|$)' requirements.lock | while IFS= read -r line; do
      req="${line%%;*}"; req="$(echo "$req" | tr -d '[:space:]')"
      case "$line" in *win32*) continue ;; esac
      if ! "$VENV/bin/python" -m pip download --disable-pip-version-check --no-deps --only-binary=:all: \
            -d "$TMPD" "$req" >/dev/null 2>&1; then
        echo "  NO WHEEL: $req   (python $PY_BASE_VER, $OS $ARCH)" >&2
      fi
    done
    rm -rf "$TMPD"
    echo "Versions are not floated automatically. Report the pins named above to the maintainers" >&2
    echo "(requirements.lock must be updated deliberately). Full pip log: $PIPLOG" >&2
    rm -rf "$VENV"
    exit 1
  fi
  "$VENV/bin/python" -m pip install --disable-pip-version-check -e . --no-deps >>"$PIPLOG" 2>&1 \
    || { tail -n 15 "$PIPLOG" >&2; die "pip install -e . --no-deps failed (log: $PIPLOG)"; }
  echo "$STAMP_WANT" >"$VENV/.m3-stamp"
  rm -f "$PIPLOG"
fi
PY="$VENV/bin/python"
HELPER="scripts/m3_bench.py"

# ------------------------------------------------------------------------------- 3. run id + dirs
[ -s .m3_host_salt ] || "$PY" -c 'import secrets; print(secrets.token_hex(16))' >.m3_host_salt
HOST_ID="$("$PY" -c 'import hashlib,socket,sys; s=open(".m3_host_salt").read().strip(); print(hashlib.sha256((s+":"+socket.gethostname()).encode()).hexdigest()[:10])')"
STARTED="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
RUN_ID="${HOST_ID}-$(date -u +%Y%m%dT%H%M%SZ)"
[ "$QUICK" = 1 ] && RUN_ID="${RUN_ID}-quick"
if [ "$NATIVE" = 1 ]; then KIND=native; LABEL="NATIVE macOS arm64"; else KIND=non-native; LABEL="NON-NATIVE $OS $ARCH (forced)"; fi
WORK="runs/$KIND/$RUN_ID"
REPORT="reports/$KIND/$RUN_ID"
mkdir -p "$WORK/logs" "$WORK/frozen" "$WORK/v2_runs" "$WORK/textdet" "$WORK/hashes"
: >"$WORK/steps.tsv"
FAILED=0
say "run id: $RUN_ID  ($LABEL$([ "$QUICK" = 1 ] && echo ', QUICK'))"

now() { "$PY" -c 'import time; print("%.2f" % time.time())'; }
# step NAME CMD... : run sequentially, log to $WORK/logs/NAME.log, record wall time + status, keep going on failure
step() {
  local name="$1"; shift
  local t0 t1 rc=0
  say "-> $name"
  t0="$(now)"
  "$@" >"$WORK/logs/$name.log" 2>&1 || rc=$?
  t1="$(now)"
  local wall; wall="$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}')"
  if [ "$rc" = 0 ]; then
    printf '%s\t%s\tok\n' "$name" "$wall" >>"$WORK/steps.tsv"
  else
    FAILED=1
    printf '%s\t%s\tFAILED (exit %s, see logs/%s.log)\n' "$name" "$wall" "$rc" "$name" >>"$WORK/steps.tsv"
    say "   FAILED (exit $rc): see $WORK/logs/$name.log"; tail -n 5 "$WORK/logs/$name.log" | sed 's/^/   | /'
  fi
  return 0
}
# capture stdout of a command into a file (for steps whose stdout is the result)
to_file() { local out="$1"; shift; "$@" >"$out"; }

if [ "$QUICK" = 1 ]; then
  LIMIT_FROZEN=(--limit 4); LIMIT_EVAL=(--limit 4); LIMIT_TD=(--limit 4)
  DATA="data/v2_portable_quick"; VARIANT=quick; SYNTH_FLAGS=(--quick)
else
  LIMIT_FROZEN=(); LIMIT_EVAL=(); LIMIT_TD=()
  DATA="data/v2_portable"; VARIANT=full; SYNTH_FLAGS=()
fi

# ------------------------------------------------------------------------------- 4. benchmark
step env "$PY" "$HELPER" env --out "$WORK/env.json" --label "$LABEL"

CONFIGS=()
while IFS= read -r c; do [ -n "$c" ] && CONFIGS+=("$c"); done < <("$PY" "$HELPER" engines configs/pipelines/baseline_*.yaml 2>"$WORK/skipped_configs.txt")
if [ -s "$WORK/skipped_configs.txt" ]; then sed 's/^/[m3-bench] NOTE: /' "$WORK/skipped_configs.txt"; fi
[ "${#CONFIGS[@]}" -gt 0 ] || die "no baseline config has an installed engine (see: $PY -m visrec.cli engines)"
say "configs: ${CONFIGS[*]}"
ENGINES=()
while IFS= read -r e; do [ -n "$e" ] && ENGINES+=("$e"); done < <("$PY" -c 'from visrec.engines import available_engines as a; print("\n".join(a()))')

# (a) frozen regression set: byte-identical across platforms (committed), detect + oracle modes
step hashes_frozen "$PY" "$HELPER" hashes tests/regression/frozen --variant frozen --out "$WORK/hashes/frozen.json"
for c in "${CONFIGS[@]}"; do
  n="$(basename "$c" .yaml)"
  for mode in detect oracle; do
    step "frozen_${n}_${mode}" "$PY" "$HELPER" frozen --config "$c" --mode "$mode" --out "$WORK/frozen/${n}@${mode}" ${LIMIT_FROZEN[@]+"${LIMIT_FROZEN[@]}"}
  done
done

# (b) v2_portable: generate (reused if present), hash-check, validate, split, eval val, textdet
step synth_v2 "$PY" "$HELPER" synth --config configs/synth/v2_portable.yaml --out "$DATA" ${SYNTH_FLAGS[@]+"${SYNTH_FLAGS[@]}"}
step "hashes_v2_$VARIANT" "$PY" "$HELPER" hashes "$DATA" --variant "$VARIANT" --out "$WORK/hashes/v2_portable_$VARIANT.json"
step validate_v2 "$PY" -m visrec.cli validate "$DATA"
if [ -f "$DATA/splits.json" ]; then
  say "-> split_v2 (splits.json exists, reusing)"
else
  step split_v2 "$PY" -m visrec.cli split "$DATA"
fi
for c in "${CONFIGS[@]}"; do
  n="$(basename "$c" .yaml)"
  step "eval_v2_${n}_detect" "$PY" -m visrec.cli eval "$DATA" --config "$c" --split val --input-mode camera \
       --screen-mode detect --runs "$WORK/v2_runs" ${LIMIT_EVAL[@]+"${LIMIT_EVAL[@]}"}
done
if [ "$INCLUDE_TEST" = 1 ]; then
  for c in "${CONFIGS[@]}"; do
    n="$(basename "$c" .yaml)"
    for sp in test_id test_ood; do
      step "eval_v2_${n}_detect_${sp}" "$PY" -m visrec.cli eval "$DATA" --config "$c" --split "$sp" --allow-test \
           --input-mode camera --screen-mode detect --runs "$WORK/v2_runs" ${LIMIT_EVAL[@]+"${LIMIT_EVAL[@]}"}
    done
  done
fi
for e in ${ENGINES[@]+"${ENGINES[@]}"}; do
  step "textdet_v2_$e" to_file "$WORK/textdet/$e.json" "$PY" -m visrec.cli textdet "$DATA" --engine "$e" --split val ${LIMIT_TD[@]+"${LIMIT_TD[@]}"}
done

# ------------------------------------------------------------------------------- 5. summary
"$PY" "$HELPER" summarize --work "$WORK" --report "$REPORT" --native "$NATIVE" --quick "$QUICK" \
  --run-id "$RUN_ID" --host-id "$HOST_ID" --started "$STARTED" >/dev/null

echo ""
say "done: $LABEL$([ "$QUICK" = 1 ] && echo ' (QUICK smoke test, not a benchmark)')"
say "summary:     $REPORT/summary.md"
say "             $REPORT/summary.json"
say "local runs:  $WORK   (not committed)"
if [ "$NATIVE" = 1 ]; then
  cat <<EOF

To send the results back (see docs/M3_BENCHMARK.md), either:
  git checkout -b results/m3-$(date -u +%Y%m%d)
  git add $REPORT
  git commit -m "M3 native benchmark results $RUN_ID"
  git push -u origin results/m3-$(date -u +%Y%m%d)
or send the file $REPORT/summary.md.
EOF
else
  echo ""
  echo "NON-NATIVE run: do not commit or report these numbers as Apple Silicon results."
fi
[ "$FAILED" = 0 ] || { say "one or more steps FAILED (see the Steps table in summary.md)"; exit 1; }
