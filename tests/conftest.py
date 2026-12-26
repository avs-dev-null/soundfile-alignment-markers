"""
Pytest configuration and HTML reporting plugin for audio-analyzer.

Features:
  1. Redirects test `tmp_path` to `./test_artifacts/<test_name>/` so all generated
     WAV audio files are permanently preserved for inspection.
  2. Automatically generates `<name>.wav.spectrogram.png` next to every WAV file
     created during any test using SoX.
  3. Generates a clean, standalone HTML test report at `./report.html` with a
     complete table of test results, durations, and artifact directory locations.
"""

from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pytest

# conftest now lives in tests/, so the project root is one level up.
ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "test_artifacts"
REPORT_HTML = ROOT_DIR / "report.html"

# Make the project root importable so `import audio_marker` / `import audio_compare`
# resolve no matter how pytest is launched (console script, `python -m pytest`, IDE).
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _find_sox() -> str | None:
    exe = shutil.which("sox")
    if exe:
        return exe
    for candidate in (
        "/usr/bin/sox",
        "/usr/local/bin/sox",
        "/opt/homebrew/bin/sox",
        r"C:\Soft\sox\sox.exe",
        r"C:\Program Files (x86)\sox-14-4-2\sox.exe",
        r"C:\Program Files\sox\sox.exe",
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


@pytest.fixture
def tmp_path(request: pytest.FixtureRequest):
    """
    Overrides the built-in tmp_path fixture to store all generated WAV files and
    test artifacts in ./test_artifacts/<test_name>/ for user inspection.
    On test teardown, automatically generates a spectrogram for every WAV file.
    """
    clean_name = re.sub(r"[^\w\-\.\[\]]", "_", request.node.name)
    test_dir = ARTIFACTS_DIR / clean_name
    test_dir.mkdir(parents=True, exist_ok=True)

    yield test_dir

    # Teardown: generate spectrogram for every WAV file created during the test
    sox = _find_sox()
    if sox:
        for wav_path in test_dir.rglob("*.wav"):
            if wav_path.is_file() and wav_path.stat().st_size > 44:
                png_path = wav_path.with_name(wav_path.name + ".spectrogram.png")
                if not png_path.exists():
                    try:
                        subprocess.run(
                            [sox, str(wav_path), "-n", "spectrogram", "-o", str(png_path)],
                            capture_output=True,
                            timeout=15,
                        )
                    except Exception:
                        pass


class HTMLReportPlugin:
    def __init__(self):
        self.records: list[dict] = []
        self.start_time = time.time()

    def pytest_runtest_logreport(self, report: pytest.TestReport):
        if report.when == "call" or (report.when == "setup" and report.failed):
            node_parts = report.nodeid.split("::")
            suite_file = node_parts[0] if node_parts else ""
            test_name = "::".join(node_parts[1:]) if len(node_parts) > 1 else report.nodeid

            clean_name = re.sub(r"[^\w\-\.\[\]]", "_", report.head_line or test_name)
            artifact_rel = (
                f"test_artifacts/{clean_name}"
                if (ARTIFACTS_DIR / clean_name).exists()
                else ""
            )

            failure_text = ""
            if report.failed and report.longrepr:
                failure_text = str(report.longrepr)

            self.records.append({
                "nodeid": report.nodeid,
                "suite": suite_file,
                "test": test_name,
                "outcome": report.outcome.upper(),
                "duration": report.duration,
                "artifacts": artifact_rel,
                "failure": failure_text,
            })

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int):
        total_time = time.time() - self.start_time
        _write_html_report(self.records, total_time, REPORT_HTML)


def _write_html_report(records: list[dict], total_time: float, output_path: Path):
    passed_count = sum(1 for r in records if r["outcome"] == "PASSED")
    failed_count = sum(1 for r in records if r["outcome"] == "FAILED")
    skipped_count = sum(1 for r in records if r["outcome"] == "SKIPPED")
    total_count = len(records)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    rows_html = []
    for idx, r in enumerate(records, start=1):
        outcome = r["outcome"]
        badge_class = (
            "badge-passed"
            if outcome == "PASSED"
            else ("badge-failed" if outcome == "FAILED" else "badge-skipped")
        )

        artifacts_cell = "-"
        if r["artifacts"]:
            artifacts_cell = (
                f"<a href='{html.escape(r['artifacts'])}/' target='_blank'>"
                f"<code>{html.escape(r['artifacts'])}/</code></a>"
            )

        details_html = ""
        if r["failure"]:
            details_html = (
                f"<details><summary>View Error Traceback</summary>"
                f"<pre><code>{html.escape(r['failure'])}</code></pre></details>"
            )

        rows_html.append(f"""
        <tr>
          <td>{idx}</td>
          <td><span class="badge {badge_class}">{html.escape(outcome)}</span></td>
          <td>
            <strong>{html.escape(r['test'])}</strong>
            {details_html}
          </td>
          <td><code>{html.escape(r['suite'])}</code></td>
          <td>{r['duration']:.3f} s</td>
          <td>{artifacts_cell}</td>
        </tr>""")

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Audio Analyzer - Pytest Test Report</title>
  <style>
    :root {{
      --bg: #0d1117;
      --card-bg: #161b22;
      --border: #30363d;
      --text: #c9d1d9;
      --text-muted: #8b949e;
      --accent: #58a6ff;
      --passed: #238636;
      --failed: #da3633;
      --skipped: #8b949e;
    }}
    body {{
      margin: 0;
      padding: 30px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
    }}
    .container {{
      max-width: 1200px;
      margin: 0 auto;
    }}
    header {{
      margin-bottom: 25px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 15px;
    }}
    h1 {{
      margin: 0 0 8px 0;
      color: #f0f6fc;
      font-size: 24px;
    }}
    .meta {{
      color: var(--text-muted);
      font-size: 13px;
    }}
    .summary-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 15px;
      margin-bottom: 25px;
    }}
    .card {{
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 15px;
    }}
    .card-title {{
      font-size: 12px;
      text-transform: uppercase;
      color: var(--text-muted);
      margin-bottom: 5px;
    }}
    .card-val {{
      font-size: 26px;
      font-weight: 600;
      color: #f0f6fc;
    }}
    .val-passed {{ color: #3fb950; }}
    .val-failed {{ color: #f85149; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 6px;
      overflow: hidden;
      font-size: 13px;
    }}
    th {{
      background: #21262d;
      color: #f0f6fc;
      text-align: left;
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      font-weight: 600;
    }}
    td {{
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }}
    tr:last-child td {{
      border-bottom: none;
    }}
    tr:hover td {{
      background: rgba(110, 118, 129, 0.04);
    }}
    .badge {{
      display: inline-block;
      padding: 3px 8px;
      font-size: 11px;
      font-weight: 600;
      border-radius: 12px;
      text-align: center;
    }}
    .badge-passed {{ background: var(--passed); color: #fff; }}
    .badge-failed {{ background: var(--failed); color: #fff; }}
    .badge-skipped {{ background: var(--skipped); color: #fff; }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    code {{
      font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
      font-size: 12px;
      color: #f0f6fc;
    }}
    details {{
      margin-top: 8px;
    }}
    summary {{
      color: var(--accent);
      cursor: pointer;
      font-size: 12px;
    }}
    pre {{
      background: #0d1117;
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 10px;
      overflow-x: auto;
      font-size: 11px;
      color: #f85149;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Audio Analyzer - Pytest Test Report</h1>
      <div class="meta">Generated: {timestamp} | Total execution time: {total_time:.2f} s</div>
    </header>

    <div class="summary-grid">
      <div class="card">
        <div class="card-title">Total Tests</div>
        <div class="card-val">{total_count}</div>
      </div>
      <div class="card">
        <div class="card-title">Passed</div>
        <div class="card-val val-passed">{passed_count}</div>
      </div>
      <div class="card">
        <div class="card-title">Failed</div>
        <div class="card-val val-failed">{failed_count}</div>
      </div>
      <div class="card">
        <div class="card-title">Skipped</div>
        <div class="card-val">{skipped_count}</div>
      </div>
      <div class="card">
        <div class="card-title">Execution Time</div>
        <div class="card-val">{total_time:.2f}s</div>
      </div>
    </div>

    <table>
      <thead>
        <tr>
          <th>#</th>
          <th>Result</th>
          <th>Test Name</th>
          <th>Suite</th>
          <th>Duration</th>
          <th>Artifacts &amp; Spectrograms</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
  </div>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding="utf-8")


def pytest_configure(config: pytest.Config):
    config.pluginmanager.register(HTMLReportPlugin(), "html_report_plugin")
