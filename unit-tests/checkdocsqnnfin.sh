#!/usr/bin/env bash
# Asserts that every generated table in docs/qnn-financial-benchmarks.md matches
# the committed QNN financial benchmark JSON snapshot.
#
# Usage:
#   bash unit-tests/checkdocsqnnfin.sh               # use the committed snapshot
#   bash unit-tests/checkdocsqnnfin.sh --json PATH   # use a specific JSON file
#
# Exit codes: 0 = every table matches, 1 = mismatch, 2 = usage error.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOC_FILE="$ROOT_DIR/docs/qnn-financial-benchmarks.md"
JSON_FILE="$ROOT_DIR/unit-tests/data/qnn_financial_benchmark.json"

while [[ $# -gt 0 ]]; do
	case "$1" in
		--json)
			JSON_FILE="$2"
			shift 2
			;;
		--help|-h)
			sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
			exit 0
			;;
		*)
			echo "Unknown option: $1" >&2
			exit 2
			;;
	esac
done

if ! command -v python3 >/dev/null 2>&1; then
	echo "ERROR: python3 is required to render the benchmark tables." >&2
	exit 2
fi
if [[ ! -f "$JSON_FILE" ]]; then
	echo "ERROR: benchmark JSON not found: $JSON_FILE" >&2
	exit 2
fi

python3 "$ROOT_DIR/scripts/benchqnneval/render_financial_tables.py" --json "$JSON_FILE" --doc "$DOC_FILE" --check
