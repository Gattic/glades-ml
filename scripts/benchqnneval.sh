#!/usr/bin/env bash
# Driver for the QNN evaluation program (rotation-augmentation ablation,
# real quantum-chemistry tasks, new modalities, compute studies).
#
# Builds the worker, runs one isolated process per (task, arm) pair in
# parallel, and writes OUT_DIR/results.json (JSON Lines, one object per pair).
# Protocol and task definitions: scripts/benchqnneval/README.md.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HARNESS_DIR="$ROOT_DIR/scripts/benchqnneval"
BUILD_DIR="$ROOT_DIR/build"
BENCH_BUILD_DIR="$BUILD_DIR/benchqnneval"
WORKER="$BENCH_BUILD_DIR/bench_qnn_eval"

TASKS_CSV="augment"
ARMS_CSV=""
SEEDS=10
EPOCH_SCALE=1
OUT_DIR=""
DATA_DIR="$ROOT_DIR/artifacts/qnn-datasets/prepared"
FIN_SPLIT="test"
FIN_FOLDS=5
OVERRIDE_STR=""
SKIP_BUILD=0
DO_LIST=0
BUILD_JOBS=3
CORES="$(nproc 2>/dev/null || echo 4)"
JOBS=$(( CORES > 1 ? CORES / 2 : 1 ))

usage() {
	cat <<USAGE
Usage: $(basename "$0") [options]

  --tasks LIST       Comma-separated task names or groups
                     (augment, tier3, tier4, scaling, financial, financial_scale, all; default: augment)
  --arms LIST        Comma-separated arm ids (default: every arm of each task)
  --seeds N          Seeds per (task, arm) pair (default: 10)
  --jobs N           Parallel worker processes (default: half the cores, so
                     wall-clock measurements are not hyper-thread limited)
  --epoch-scale F    Multiply every arm's epoch budget (smoke tests: 0.05)
  --data-dir PATH    Prepared external datasets
                     (default: artifacts/qnn-datasets/prepared)
  --fin-split MODE   Financial evaluation split: val or test (default: test)
  --fin-folds N      Number of financial walk-forward folds (default: 5)
  --override KV      Override arm hyperparameters (e.g. lr=0.003,batch=256)
  --out-dir PATH     Output directory (default: artifacts/bench_qnn_eval_<timestamp>)
  --skip-build       Do not rebuild glades or the worker
  --list             List (group, task, arm, label) and exit
  --help             Show this message
USAGE
}

while [[ $# -gt 0 ]]; do
	case "$1" in
		--tasks) TASKS_CSV="$2"; shift 2 ;;
		--arms) ARMS_CSV="$2"; shift 2 ;;
		--seeds) SEEDS="$2"; shift 2 ;;
		--jobs) JOBS="$2"; shift 2 ;;
		--epoch-scale) EPOCH_SCALE="$2"; shift 2 ;;
		--data-dir) DATA_DIR="$2"; shift 2 ;;
		--fin-split) FIN_SPLIT="$2"; shift 2 ;;
		--fin-folds) FIN_FOLDS="$2"; shift 2 ;;
		--override) OVERRIDE_STR="$2"; shift 2 ;;
		--out-dir) OUT_DIR="$2"; shift 2 ;;
		--skip-build) SKIP_BUILD=1; shift ;;
		--list) DO_LIST=1; shift ;;
		--help|-h) usage; exit 0 ;;
		*) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
	esac
done

build_worker() {
	if [[ ! -f "$BUILD_DIR/CMakeCache.txt" ]]; then
		echo "[benchqnneval] Configuring glades in $BUILD_DIR..." >&2
		cmake -S "$ROOT_DIR" -B "$BUILD_DIR" >&2
	fi
	echo "[benchqnneval] Building glades library..." >&2
	cmake --build "$BUILD_DIR" -j "$BUILD_JOBS" >&2

	local cuda_opt="OFF"
	if grep -q '^GLADES_ENABLE_CUDA:BOOL=ON$' "$BUILD_DIR/CMakeCache.txt"; then
		cuda_opt="ON"
	fi
	if [[ ! -f "$BENCH_BUILD_DIR/Makefile" ]] ||
	   ! grep -q "^GLADES_ENABLE_CUDA:BOOL=${cuda_opt}$" "$BENCH_BUILD_DIR/CMakeCache.txt"; then
		local extra=()
		local cuda_compiler cuda_archs
		cuda_compiler="$(grep -E '^CMAKE_CUDA_COMPILER:' "$BUILD_DIR/CMakeCache.txt" | head -n1 | cut -d= -f2- || true)"
		cuda_archs="$(grep -E '^CMAKE_CUDA_ARCHITECTURES:' "$BUILD_DIR/CMakeCache.txt" | head -n1 | cut -d= -f2- || true)"
		[[ -n "$cuda_compiler" ]] && extra+=("-DCMAKE_CUDA_COMPILER=$cuda_compiler")
		[[ -n "$cuda_archs" ]] && extra+=("-DCMAKE_CUDA_ARCHITECTURES=$cuda_archs")
		echo "[benchqnneval] Configuring benchmark worker (GLADES_ENABLE_CUDA=$cuda_opt)..." >&2
		cmake --fresh -S "$HARNESS_DIR" -B "$BENCH_BUILD_DIR" \
			-DCMAKE_BUILD_TYPE=Release \
			-DCMAKE_PREFIX_PATH="$BUILD_DIR" \
			-DGLADES_ENABLE_CUDA="$cuda_opt" \
			"${extra[@]}" >&2
	fi
	echo "[benchqnneval] Building benchmark worker..." >&2
	cmake --build "$BENCH_BUILD_DIR" -j "$BUILD_JOBS" >&2
}

if [[ "$SKIP_BUILD" -eq 0 ]]; then
	build_worker
fi
if [[ ! -x "$WORKER" ]]; then
	echo "ERROR: benchmark worker not found at $WORKER (run without --skip-build)." >&2
	exit 1
fi

if [[ "$DO_LIST" -eq 1 ]]; then
	"$WORKER" --list
	exit 0
fi

# Select (task, arm) pairs: a task matches by name or by group.
PAIRS_FILE="$(mktemp)"
trap 'rm -f "$PAIRS_FILE"' EXIT
"$WORKER" --list | awk -F'\t' -v tasks="$TASKS_CSV" -v arms="$ARMS_CSV" '
	BEGIN {
		nt = split(tasks, tl, ","); for (i = 1; i <= nt; i++) want_task[tl[i]] = 1
		na = split(arms, al, ","); for (i = 1; i <= na; i++) want_arm[al[i]] = 1
	}
	(("all" in want_task) || ($1 in want_task) || ($2 in want_task)) && (na == 0 || ($3 in want_arm)) {
		print $2 "\t" $3
	}' > "$PAIRS_FILE"

TOTAL="$(wc -l < "$PAIRS_FILE")"
if [[ "$TOTAL" -eq 0 ]]; then
	echo "ERROR: no (task, arm) pairs matched --tasks='$TASKS_CSV' --arms='$ARMS_CSV'." >&2
	exit 1
fi

if [[ -z "$OUT_DIR" ]]; then
	OUT_DIR="$ROOT_DIR/artifacts/bench_qnn_eval_$(date +%Y%m%d-%H%M%S)"
fi
RUN_DIR="$OUT_DIR/runs"
mkdir -p "$RUN_DIR"

echo "[benchqnneval] $TOTAL (task, arm) pairs, $SEEDS seeds, $JOBS parallel workers -> $OUT_DIR" >&2

export WORKER RUN_DIR SEEDS EPOCH_SCALE DATA_DIR ROOT_DIR FIN_SPLIT FIN_FOLDS OVERRIDE_STR
run_pair() {
	local task="$1" arm="$2"
	local base="$RUN_DIR/${task}__${arm}"
	local extra_args=(--fin-split "$FIN_SPLIT" --fin-folds "$FIN_FOLDS")
	if [[ -n "$OVERRIDE_STR" ]]; then
		extra_args+=(--override "$OVERRIDE_STR")
	fi
	# The worker resolves dataset paths relative to the repository root.
	if (cd "$ROOT_DIR" && "$WORKER" --task "$task" --arm "$arm" --seeds "$SEEDS" \
			--epoch-scale "$EPOCH_SCALE" --data-dir "$DATA_DIR" "${extra_args[@]}") > "$base.out" 2> "$base.err"; then
		grep '^{' "$base.out" > "$base.json"
		echo "[benchqnneval] done  $task / $arm" >&2
	else
		echo "[benchqnneval] FAILED $task / $arm (see $base.err)" >&2
		return 1
	fi
}
export -f run_pair

STATUS=0
xargs -P "$JOBS" -n 2 bash -c 'run_pair "$0" "$1"' < "$PAIRS_FILE" || STATUS=1

# Assemble in listing order so the output is stable across runs.
: > "$OUT_DIR/results.json"
while IFS=$'\t' read -r task arm; do
	if [[ -s "$RUN_DIR/${task}__${arm}.json" ]]; then
		cat "$RUN_DIR/${task}__${arm}.json" >> "$OUT_DIR/results.json"
	fi
done < "$PAIRS_FILE"

DONE="$(wc -l < "$OUT_DIR/results.json")"
echo "[benchqnneval] $DONE/$TOTAL pairs written to $OUT_DIR/results.json" >&2
if [[ "$STATUS" -ne 0 || "$DONE" -ne "$TOTAL" ]]; then
	exit 1
fi
