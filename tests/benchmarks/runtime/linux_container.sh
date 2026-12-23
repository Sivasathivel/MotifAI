#!/usr/bin/env bash
# Run the MotifAI tests and runtime benchmarks inside a CPU- and memory-limited Linux container
# (spec T-RES-CPU).  Needs Docker (or a compatible CLI: set DOCKER=podman).  Nothing is written to
# the repository except result files under tests/benchmarks/results/linux/.
#
#   tests/benchmarks/runtime/linux_container.sh [options] COMMAND
#
# Commands
#   info    print the budgets the runtime discovers inside the container (cpu_eff must equal --cpus)
#   tests   the container tests: test_runtime_constrained.py (incl. the pinned-to-one-CPU test,
#           skipped on macOS), test_runtime_resources.py, test_cpu_permits.py, test_runtime_tuning.py
#   suite   the whole test suite
#   bench   BM-03, BM-04 (CPU permits off, then on), BM-08; results go to
#           tests/benchmarks/results/linux/<cpus>cpu-<memory>/
#   shell   a shell in the container, with the repository installed
#
# Options
#   --cpus N        CPU quota of the container (default 1; fractions allowed, e.g. 0.5)
#   --cpuset LIST   also pin to these CPUs (docker --cpuset-cpus), e.g. 0  (the taskset case)
#   --memory SIZE   memory limit, swap disabled (default 512m)
#   --reps N        repetitions per benchmark (default 5; use 5 for a baseline)
#   --image NAME    base image (default python:3.12-slim)
#   --dry-run       print the docker command and stop
#
# Typical use, in this order:
#   linux_container.sh --cpus 1 info
#   linux_container.sh --cpus 1 tests
#   linux_container.sh --cpus 1 suite
#   linux_container.sh --cpus 1 --cpuset 0 bench       # then again with --cpus 2 and --cpus 4
#
# The first run downloads the base image, the bge-small model (SHA-256 checked, from a pinned
# revision) and the dependencies; pip's cache is kept in the docker volume "motif-pip-cache".
set -euo pipefail

CPUS=1; CPUSET=""; MEMORY=512m; REPS=5; IMAGE=python:3.12-slim; DRY=0; COMMAND=""
DOCKER="${DOCKER:-docker}"

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --cpus) CPUS="$2"; shift 2 ;;
    --cpuset) CPUSET="$2"; shift 2 ;;
    --memory) MEMORY="$2"; shift 2 ;;
    --reps) REPS="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    info|tests|suite|bench|shell) COMMAND="$1"; shift ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
[ -n "$COMMAND" ] || { usage >&2; exit 2; }
case "$REPS" in ''|*[!0-9]*) echo "--reps must be a number" >&2; exit 2 ;; esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
LABEL="${CPUS}cpu-${MEMORY}"
[ -n "$CPUSET" ] && LABEL="${LABEL}-set${CPUSET//,/_}"
OUT_HOST="$ROOT/tests/benchmarks/results/linux/$LABEL"

# What runs inside the container.  $1 is the command, $2 the repetitions, $3 the result folder.
read -r -d '' INSIDE <<'INNER' || true
set -euo pipefail
export PIP_ROOT_USER_ACTION=ignore
cmd="$1"; reps="$2"; out="$3"
mkdir -p /work && cd /work
tar -C /src --exclude=.git --exclude='__pycache__' --exclude=build --exclude='*.egg-info' \
    --exclude=tests/benchmarks/results -cf - . | tar -xf -
pip install -q --disable-pip-version-check pytest pytest-asyncio >/dev/null
if ! ls packages/motif-ai-model-bge-small/motif_ai_model_bge_small/*/*.onnx >/dev/null 2>&1 \
   && ! ls packages/motif-ai-model-bge-small/motif_ai_model_bge_small/*.onnx >/dev/null 2>&1; then
  python packages/motif-ai-model-bge-small/fetch_model.py
fi
pip install -q --disable-pip-version-check -e packages/motif-ai-model-bge-small
pip install -q --disable-pip-version-check -e ".[dev]"
export PYTHONPATH=/work:/work/tests

echo "== container budget"; python -m motif_ai resources --json
( peak=0; while sleep 0.5; do a=$(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat); [ "$a" -gt "$peak" ] && { peak=$a; echo $((peak/1048576)) > /tmp/anon_peak; }; done ) &
trap 'echo "== container memory: peak anonymous (programs) $(cat /tmp/anon_peak 2>/dev/null || echo "?") MiB; peak including file cache $(( $(cat /sys/fs/cgroup/memory.peak) / 1048576 )) MiB (limit: $(( $(cat /sys/fs/cgroup/memory.max) / 1048576 )) MiB)"' EXIT
case "$cmd" in
  info) ;;
  tests) python -m pytest -q -p no:cacheprovider tests/test_runtime_constrained.py \
           tests/test_runtime_resources.py tests/test_cpu_permits.py tests/test_runtime_tuning.py ;;
  suite) if [ -n "${MEM_TRACE:-}" ]; then   # container memory every 2 s, between the test lines
           ( while sleep 2; do echo "[mem anon $(( $(awk "/^anon /{print \$2}" /sys/fs/cgroup/memory.stat) / 1048576 )) MiB, total $(( $(cat /sys/fs/cgroup/memory.current) / 1048576 )) MiB]"; done ) &
         fi
         python -m pytest -p no:cacheprovider ${PYTEST_ARGS:--q} ;;
  shell) exec bash ;;
  bench)
    permits=$(python -c "from motif_ai.runtime import tuning; from motif_ai.runtime.resources import discover; print(tuning.cpu_permit_count(discover(), load=0))")
    mkdir -p "$out"
    echo "== BM-03";  python -m tests.benchmarks.runtime.bm03_io_concurrency --reps "$reps" --out "$out"
    for setting in off "$permits"; do
      echo "== BM-04, cpu permits: $setting"
      BM_CPU_PERMITS="$setting" python -m tests.benchmarks.runtime.bm04_cpu_saturation \
          --reps "$reps" --out "$out/permits-$setting"
    done
    echo "== BM-08";  python -m tests.benchmarks.runtime.bm08_episode_rounds --reps "$reps" --out "$out"
    echo "results in $out (host: tests/benchmarks/results/linux/)" ;;
esac
INNER

ARGS=(run --rm -e PYTEST_ARGS -e MEM_TRACE --cpus "$CPUS" --memory "$MEMORY" --memory-swap "$MEMORY"
      -v "$ROOT:/src:ro" -v motif-pip-cache:/root/.cache/pip)
[ -n "$CPUSET" ] && ARGS+=(--cpuset-cpus "$CPUSET")
if [ "$COMMAND" = "bench" ]; then
  [ "$DRY" = 1 ] || mkdir -p "$OUT_HOST"
  ARGS+=(-v "$OUT_HOST:/out/$LABEL")
fi
[ "$COMMAND" = "shell" ] && ARGS+=(-it)
ARGS+=("$IMAGE" bash -c "$INSIDE" _ "$COMMAND" "$REPS" "/out/$LABEL")

if [ "$DRY" = 1 ]; then
  printf '%q ' "$DOCKER" "${ARGS[@]:0:$((${#ARGS[@]} - 8))}"
  printf '%s ' "$IMAGE bash -c <script> _ $COMMAND $REPS /out/$LABEL"; echo
  exit 0
fi
command -v "$DOCKER" >/dev/null || { echo "$DOCKER not found: install Docker, or set DOCKER=podman" >&2; exit 127; }
exec "$DOCKER" "${ARGS[@]}"
