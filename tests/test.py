#!/usr/bin/env python3
"""
test.py - a simple end-to-end test for audio_marker.

Flow:
  1. generate a reference WAV (200-2000 Hz sweep);
  2. add markers (with silence around and fades at the "marker <-> content" junctions);
  3. simulate an analog path: the file is sped up by 0.5% (sox speed 1.005) -
     this is the "clock drift"; the markers travel along with the content;
  4. build spectrograms of all files (sox spectrogram);
  5. cut the markers out and restore the file: --original ref.wav + --correct-drift;
  6. compare the length of the restored file with the original.

The "markers -> speedup" order is essential: for drift compensation to make
sense, the markers must pass through the path together with the content
(otherwise there is nothing to drift).

Run:
    python test.py          # run it and look at the spectrograms
    pytest test.py          # the same as a pytest test

All WAV files and their spectrograms are written to ./test_artifacts/test_full_pipeline.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from scipy.io import wavfile

HERE = Path(__file__).resolve().parent.parent

# Allow running this file directly (python tests/test.py): make the project
# root importable so the `audio_marker` module resolves.
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import audio_marker as am

SR = 48000
DRIFT = 1.005  # +0.5% - the recorded file is sped up
OUT_DIR = HERE / "test_artifacts" / "test_full_pipeline"


def _find_sox() -> str:
    found = shutil.which("sox")
    if found:
        return found
    fallback = r"C:\Soft\sox\sox.exe"
    if os.name == "nt" and Path(fallback).exists():
        return fallback
    return "sox"


SOX = _find_sox()


def _run(cmd) -> None:
    subprocess.run([str(c) for c in cmd], check=True)


def _spectrogram(wav: Path) -> Path:
    """Builds a spectrogram next to the file: <name>.wav.spectrogram.png."""
    png = wav.with_name(wav.name + ".spectrogram.png")
    _run([SOX, wav, "-n", "spectrogram", "-o", png])
    assert png.exists(), png
    return png


def run_pipeline(out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    ref = out_dir / "ref.wav"
    marked = out_dir / "ref.marked.wav"
    recorded = out_dir / "recorded.wav"           # analog path: +0.5%
    content = out_dir / "recorded.content.wav"

    # 1. Generate the reference content
    _run([SOX, "-n", "-r", str(SR), "-c", "1", "-b", "16", ref, "synth", "3.0", "sine", "200-2000"])
    _spectrogram(ref)

    # 2. Markers: silence around + fades at the marker/content junctions
    am.add_markers(ref, marked, level_db=-6.0, pre_mute_sec=1.0, post_mute_sec=1.0)
    _spectrogram(marked)

    # 3. Analog path: +0.5% speedup
    _run([SOX, marked, recorded, "speed", f"{DRIFT:.6f}"])
    _spectrogram(recorded)

    # 4. Cut the markers out and restore against the original
    report = am.trim_markers(recorded, output_wav=content, original_wav=ref, correct_drift=True)
    _spectrogram(Path(report.content_path))
    assert report.corrected_path is not None
    _spectrogram(Path(report.corrected_path))

    # 5. Checks
    _, d_ref = wavfile.read(ref)
    _, d_content = wavfile.read(report.content_path)
    _, d_synced = wavfile.read(report.corrected_path)

    ref_len = len(d_ref)
    # the recorded content is shorter than the original by about 0.5%
    assert abs(len(d_content) / ref_len - 1.0 / DRIFT) < 0.002
    # the restored file matches the original in length
    assert abs(len(d_synced) - ref_len) <= 5, (len(d_synced), ref_len)

    return {
        "ref": ref,
        "marked": marked,
        "recorded": recorded,
        "content": Path(report.content_path),
        "synced": Path(report.corrected_path),
        "report": report,
        "ref_len": ref_len,
        "content_len": len(d_content),
        "synced_len": len(d_synced),
    }


def test_full_pipeline():
    result = run_pipeline()
    assert abs(result["synced_len"] - result["ref_len"]) <= 5


def main() -> int:
    if not Path(SOX).exists() and shutil.which(SOX) is None:
        print(f"SoX not found: {SOX}", file=sys.stderr)
        return 1

    result = run_pipeline()
    report = result["report"]

    print("Done. Files and spectrograms in", OUT_DIR)
    print(f"  ref:      {result['ref'].name}  ({result['ref_len']} samples)")
    print(f"  recorded: {result['recorded'].name}")
    print(f"  content:  {result['content'].name}  ({result['content_len']} samples, drift {report.drift_ppm:+.1f} ppm)")
    print(f"  synced:   {result['synced'].name}  ({result['synced_len']} samples)")
    print(f"  speedup_factor = {report.speedup_factor}")
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
