"""Extended test suite for audio_marker.

Covers:
  * end-to-end accuracy and bit-exact match of the content "middle";
  * different sample rates (11.025/16/44.1 kHz), bit depths (8/16/32 bit)
    and mono/stereo;
  * resilience to overload, hard clipping and harmonic distortion;
  * resilience to large clock drift (+/-2% speedup/slowdown);
  * the detector rejecting pure noise and a 24-bit input;
  * estimating and compensating clock drift (via --original and via
    --assumed-file-duration);
  * silence around the markers (--pre-mute-time / --post-mute-time);
  * the user-facing CLI invocation forms.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

import audio_marker as am

UTIL = Path(__file__).resolve().parent.parent / "audio_marker.py"
SOX = shutil.which("sox") or r"C:\Soft\sox\sox.exe"


def _len_tolerance(sample_rate: int) -> int:
    """Tolerance for the cut content length: ~0.5 ms (edges are detected via envelopes)."""
    return max(10, int(round(0.0005 * sample_rate)))


def _synth(path: Path, sr: int = 48000, ch: int = 2, bits: int = 16, dur: float = 2.0, freq: str = "200-2000") -> None:
    subprocess.run(
        [SOX, "-n", "-r", str(sr), "-c", str(ch), "-b", str(bits), str(path), "synth", str(dur), "sine", freq],
        check=True,
    )


def _add_noise(path: Path, ch: int, level: str) -> Path:
    sr, data = wavfile.read(path)
    dur = len(data) / sr
    noise = path.with_name(path.stem + ".noise.wav")
    out = path.with_name(path.stem + ".noised.wav")
    subprocess.run(
        [SOX, "-n", "-r", str(sr), "-c", str(ch), "-b", "16", str(noise), "synth", f"{dur:.6f}", "whitenoise", "vol", level],
        check=True,
    )
    subprocess.run([SOX, "-m", str(path), str(noise), str(out)], check=True)
    noise.unlink(missing_ok=True)
    return out


def test_tone_duration_is_integer_samples_at_standard_rates():
    """TONE_DURATION_SEC must be an exact integer number of samples at every standard rate."""
    am.validate_tone_duration()
    for sample_rate in am.SAMPLE_RATES:
        samples = am.TONE_DURATION_SEC * sample_rate
        assert abs(samples - round(samples)) < 1e-9, (sample_rate, samples)


def test_tone_duration_validation_rejects_bad_value():
    """The check must fail on a duration that is not sample-exact."""
    with pytest.raises(RuntimeError):
        am.validate_tone_duration(0.1)  # 0.1 s * 11025 Hz = 1102.5 samples


def test_roundtrip_accuracy_and_interior(tmp_path: Path):
    """Without degradation the content is restored to within samples; the middle is bit-exact."""
    ref = tmp_path / "ref.wav"
    _synth(ref, sr=48000, ch=2, bits=16, dur=2.0)

    marked = am.add_markers(ref)
    report = am.trim_markers(marked)

    _, d_ref = wavfile.read(ref)
    sr, d = wavfile.read(report.content_path)
    assert sr == 48000
    assert d.dtype == d_ref.dtype
    assert abs(len(d) - len(d_ref)) <= _len_tolerance(sr)
    # The content edges get an anti-click fade and boundaries are detected to
    # within a few samples - compare the "middle" by finding the shift.
    base, window = 30000, 20000
    chunk = d[base : base + window].astype(np.float64)
    best_err = None
    for shift in range(-32, 33):
        lo = base + shift
        hi = lo + window
        if lo < 0 or hi > len(d_ref):
            continue
        err = float(np.max(np.abs(d_ref[lo:hi].astype(np.float64) - chunk)))
        best_err = err if best_err is None else min(best_err, err)
    assert best_err == 0.0


@pytest.mark.parametrize("sr, bits, ch", [(11025, 16, 1), (16000, 8, 1), (44100, 32, 2), (48000, 16, 2)])
def test_sample_rates_channels_bit_depths(tmp_path: Path, sr: int, bits: int, ch: int):
    ref = tmp_path / f"ref_{sr}_{bits}_{ch}.wav"
    marked = tmp_path / f"marked_{sr}_{bits}_{ch}.wav"
    _synth(ref, sr=sr, ch=ch, bits=bits, dur=1.5)

    am.add_markers(ref, marked, level_db=-6.0)
    report = am.trim_markers(marked)

    _, d_ref = wavfile.read(ref)
    _, d = wavfile.read(report.content_path)
    assert abs(len(d) - len(d_ref)) <= _len_tolerance(sr)
    assert d.dtype == d_ref.dtype
    assert report.start_confidence >= am.DEFAULT_CONFIDENCE
    assert report.stop_confidence >= am.DEFAULT_CONFIDENCE


def test_polarity_inverted_channel(tmp_path: Path):
    """Inverting one channel's polarity does not break detection (envelopes are summed)."""
    ref = tmp_path / "ref.wav"
    _synth(ref, sr=48000, ch=2, bits=16, dur=2.0)
    marked = tmp_path / "marked.wav"
    am.add_markers(ref, marked)

    sr, d = wavfile.read(marked)
    d2 = d.copy()
    d2[:, 1] = (-d2[:, 1].astype(np.int32)).astype(np.int16)
    inverted = tmp_path / "inverted.wav"
    wavfile.write(inverted, sr, d2)

    report = am.trim_markers(inverted, original_wav=ref)
    _, d_ref = wavfile.read(ref)
    _, dc = wavfile.read(report.content_path)
    assert report.start_confidence >= am.DEFAULT_CONFIDENCE
    assert report.stop_confidence >= am.DEFAULT_CONFIDENCE
    assert abs(len(dc) - len(d_ref)) <= _len_tolerance(sr)


def test_rejects_pure_noise(tmp_path: Path):
    noise = tmp_path / "noise.wav"
    subprocess.run(
        [SOX, "-n", "-r", "48000", "-c", "1", "-b", "16", str(noise), "synth", "3.0", "whitenoise", "vol", "0.3"],
        check=True,
    )
    with pytest.raises(ValueError):
        am.trim_markers(noise)


def test_rejects_24bit(tmp_path: Path):
    ref24 = tmp_path / "ref24.wav"
    _synth(ref24, sr=48000, ch=1, bits=24, dur=1.0)
    with pytest.raises(ValueError, match="24"):
        am.add_markers(ref24)


@pytest.mark.parametrize("overload_cmd", [
    ["gain", "6.0"],                      # Hard clipping +6 dB over 0 dBFS
    ["gain", "12.0"],                     # Severe hard clipping +12 dB
    ["overdrive", "20", "gain", "-3.0"],  # Analog harmonic saturation / overdrive
])
def test_overload_and_clipping_resilience(tmp_path: Path, overload_cmd: list[str]):
    """
    Verifies that marker detection and drift compensation are fully resilient
    to severe overload, hard clipping distortion, and harmonic saturation.
    """
    ref = tmp_path / "ref.wav"
    _synth(ref, sr=48000, ch=2, bits=16, dur=3.0)
    marked = tmp_path / "marked.wav"
    am.add_markers(ref, marked, level_db=-6.0, pre_mute_sec=0.5, post_mute_sec=0.5)

    overloaded = tmp_path / "overloaded.wav"
    subprocess.run([SOX, str(marked), str(overloaded)] + overload_cmd, check=True)

    report = am.trim_markers(overloaded, original_wav=ref, correct_drift=True)
    assert report.start_confidence >= am.DEFAULT_CONFIDENCE
    assert report.stop_confidence >= am.DEFAULT_CONFIDENCE

    _, d_ref = wavfile.read(ref)
    _, d_sync = wavfile.read(report.corrected_path)
    assert abs(len(d_sync) - len(d_ref)) <= _len_tolerance(48000)


@pytest.mark.parametrize("speed", [0.98, 1.02])
def test_large_clock_drift_2_percent(tmp_path: Path, speed: float):
    """
    Verifies that the system handles large ADC/DAC clock drift of +/-2%
    (speedup 1.02 and slowdown 0.98) and restores exact sample length.
    """
    ref = tmp_path / "ref.wav"
    _synth(ref, sr=48000, ch=2, bits=16, dur=3.0)
    marked = tmp_path / "marked.wav"
    am.add_markers(ref, marked, level_db=-6.0, pre_mute_sec=0.5, post_mute_sec=0.5)

    drifted = tmp_path / f"drift_{speed}.wav"
    subprocess.run([SOX, str(marked), str(drifted), "speed", str(speed)], check=True)

    report = am.trim_markers(drifted, original_wav=ref, correct_drift=True)
    assert report.start_confidence >= am.DEFAULT_CONFIDENCE
    assert report.stop_confidence >= am.DEFAULT_CONFIDENCE

    _, d_ref = wavfile.read(ref)
    _, d_sync = wavfile.read(report.corrected_path)
    assert len(d_sync) == len(d_ref)


def test_clock_drift_with_noise_compensated_by_original(tmp_path: Path):
    """The path speeds the recording up by +0.5% and adds noise; --original restores the exact length."""
    drift = 1.005
    ref = tmp_path / "ref.wav"
    _synth(ref, sr=48000, ch=2, bits=16, dur=3.0)
    marked = tmp_path / "marked.wav"
    am.add_markers(ref, marked, level_db=-6.0)

    pitched = tmp_path / "pitched.wav"
    subprocess.run([SOX, str(marked), str(pitched), "gain", "-1.0", "speed", f"{drift:.6f}"], check=True)
    degraded = _add_noise(pitched, 2, "0.02")
    pitched.unlink(missing_ok=True)

    _, d_ref = wavfile.read(ref)
    ref_len = len(d_ref)

    report = am.trim_markers(degraded, original_wav=ref, correct_drift=True)

    # the recording is shorter than the original (speed 1.005) => speedup_factor ~ 1 / 1.005
    assert abs(report.speedup_factor - 1.0 / drift) < 0.002
    assert report.original_path == str(ref)

    _, d_sync = wavfile.read(report.corrected_path)
    assert abs(len(d_sync) - ref_len) <= 5


def test_compensation_is_exact_with_original(tmp_path: Path):
    """With --original the restored file length equals the original length exactly."""
    ref = tmp_path / "ref.wav"
    _synth(ref, sr=48000, ch=1, bits=16, dur=2.5)
    marked = tmp_path / "marked.wav"
    am.add_markers(ref, marked)

    recorded = tmp_path / "recorded.wav"
    subprocess.run([SOX, str(marked), str(recorded), "speed", "1.007"], check=True)

    report = am.trim_markers(recorded, original_wav=ref, correct_drift=True)
    _, d_ref = wavfile.read(ref)
    _, d_sync = wavfile.read(report.corrected_path)
    assert len(d_sync) == len(d_ref)


def test_assumed_duration_limits_search_window(tmp_path: Path):
    """Without --original the duration can be given via --assumed-file-duration."""
    ref = tmp_path / "ref.wav"
    _synth(ref, sr=48000, ch=1, bits=16, dur=4.0)
    marked = tmp_path / "marked.wav"
    am.add_markers(ref, marked)

    _, d_ref = wavfile.read(ref)
    ref_dur = len(d_ref) / 48000

    report = am.trim_markers(marked, assumed_duration=ref_dur)
    assert abs(report.content_duration_sec - ref_dur) < 0.005
    assert report.original_path is None


def test_pre_post_mute(tmp_path: Path):
    """Silence around the markers is added but does not end up in the cut content."""
    ref = tmp_path / "ref.wav"
    _synth(ref, sr=48000, ch=1, bits=16, dur=2.0)
    marked_plain = tmp_path / "plain.wav"
    marked_muted = tmp_path / "muted.wav"

    am.add_markers(ref, marked_plain)
    am.add_markers(ref, marked_muted, pre_mute_sec=1.0, post_mute_sec=1.0)

    sr, d_plain = wavfile.read(marked_plain)
    _, d_muted = wavfile.read(marked_muted)
    # 2 seconds of extra silence (1 s on each side)
    assert len(d_muted) - len(d_plain) == 2 * sr

    report = am.trim_markers(marked_muted, original_wav=ref)
    _, d_ref = wavfile.read(ref)
    _, d = wavfile.read(report.content_path)
    assert abs(len(d) - len(d_ref)) <= _len_tolerance(sr)


def test_cli_add_and_trim(tmp_path: Path):
    """Checks the user-facing CLI invocation forms."""
    ref = tmp_path / "ref.wav"
    _synth(ref, sr=48000, ch=2, bits=16, dur=2.0)
    marked = tmp_path / "marked.wav"

    subprocess.run(
        [sys.executable, str(UTIL), str(ref), "--add-markers", "-o", str(marked),
         "--pre-mute-time", "0.5", "--post-mute-time", "0.5"],
        check=True,
    )
    assert marked.exists()

    proc = subprocess.run(
        [sys.executable, str(UTIL), str(marked), "--trim-markers", "--original", str(ref), "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert Path(payload["content_path"]).exists()
    assert payload["start_confidence"] >= am.DEFAULT_CONFIDENCE
    assert payload["original_path"] == str(ref)
