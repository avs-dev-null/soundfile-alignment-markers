@echo off
rem ---------------------------------------------------------------------------
rem  start-pytest.bat - Runs the full pytest test suite on Windows.
rem  Suppresses __pycache__ bytecode generation, runs all test suites,
rem  preserves test artifacts & spectrograms in ./test_artifacts/, and
rem  generates an interactive HTML summary in ./report.html.
rem ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"

python -B -m pytest -q -p no:cacheprovider -o log_cli="false" %*
set "EXIT_CODE=%ERRORLEVEL%"

if exist "report.html" (
    echo.
    echo HTML test report generated: report.html
    echo Test artifacts and spectrograms: test_artifacts\
)

exit /b %EXIT_CODE%
