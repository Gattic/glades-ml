#!/usr/bin/env bash
# Wrapper to forward command-line arguments to the unit-test executable.
# Resolve relative to this script so both `unit-tests/test.sh chiron-phs`
# and `cd unit-tests && ./test.sh chiron-phs` work.
#
# The documentation/benchmark consistency checks run alongside the default
# suite, `nnall`, and `qnn`, and are also available as their own selectors:
#   docs-tier2    unit-tests/checkdocstier2.sh    Tier 2 tables in docs/qnn-vs-dff.md
#   docs-qnneval  unit-tests/checkdocsqnneval.sh  tables in docs/qnn-eval-program.md
#   docs-qnnfin   unit-tests/checkdocsqnnfin.sh   tables in docs/qnn-financial-benchmarks.md
#   docs          all three
set -euo pipefail
cd "$(dirname "$0")"

run_docs_tier2_check() {
	echo "[test.sh] Verifying Tier 2 docs tables against benchmark JSON..."
	bash ./checkdocstier2.sh
}

run_docs_qnneval_check() {
	echo "[test.sh] Verifying QNN evaluation-program docs tables against benchmark JSON..."
	bash ./checkdocsqnneval.sh
}

run_docs_qnnfin_check() {
	echo "[test.sh] Verifying QNN financial-benchmark docs tables against benchmark JSON..."
	bash ./checkdocsqnnfin.sh
}

run_docs_checks() {
	run_docs_tier2_check
	run_docs_qnneval_check
	run_docs_qnnfin_check
}

if [[ "${1:-}" == "package-consumer" ]]; then
	exec cmake -P ../tests/package-consumer/run.cmake
fi

if [[ $# -eq 0 ]]; then
	./build/glades-unit-tests
	run_docs_checks
	exit 0
fi

case "$1" in
	docs-tier2)
		run_docs_tier2_check
		exit 0
		;;
	docs-qnneval)
		run_docs_qnneval_check
		exit 0
		;;
	docs-qnnfin)
		run_docs_qnnfin_check
		exit 0
		;;
	docs|qnn-docs)
		run_docs_checks
		exit 0
		;;
esac

./build/glades-unit-tests "$@"

case "$1" in
	nnall|qnn)
		run_docs_checks
		;;
esac
