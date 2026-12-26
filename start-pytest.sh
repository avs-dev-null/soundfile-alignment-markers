#!/usr/bin/env bash
# ---------------------------------------------------------------------------
#  start-pytest.sh - Runs the full pytest test suite on Linux / macOS / MSYS.
#  Suppresses __pycache__ bytecode generation, runs all test suites,
#  preserves test artifacts & spectrograms in ./test_artifacts/, and
#  generates an interactive HTML summary in ./report.html.
# ---------------------------------------------------------------------------
set -e
cd "$(dirname "$0")"

python -B -m pytest -q -p no:cacheprovider -o log_cli="false" "$@"
EXIT_CODE=$?

if [ -f "report.html" ]; then
    echo ""
    echo "HTML test report generated: report.html"
    echo "Test artifacts and spectrograms: test_artifacts/"
fi

exit $EXIT_CODE
