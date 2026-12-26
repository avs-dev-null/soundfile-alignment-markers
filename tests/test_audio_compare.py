"""Test suite for audio_compare.py."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import signal
from scipy.io import wavfile

import audio_compare as ac

UTIL = Path(__file__).resolve().parent.parent / "audio_compare.py"


def _make_sine_wav(path: Path, freq: float = 1000.0, dur: float = 1.0, sr: int = 48000, amp: float = 0.5) -> None:
    t = np.arange(int(dur * sr)) / sr
    sig = amp * np.sin(2.0 * np.pi * freq * t)
    wavfile.write(str(path), sr, (sig * 32767.0).astype(np.int16))


def test_identical_audio_gives_perfect_score(tmp_path: Path):
    ref = tmp_path / "ref.wav"
    _make_sine_wav(ref, freq=1000.0, dur=1.0)

    report = ac.compare_audio(ref, ref, auto_align=True, run_fft_sine=True, run_freq_response=True)
    assert report.composite_score.score == 100.0
    assert report.composite_score.grade == "Studio / Transparent"
    assert report.waveform.correlation_coefficient == 1.0
    assert report.waveform.snr_db > 80.0
    assert report.spectral.spectral_convergence == 0.0
    assert report.spectral.log_spectral_distance_db == 0.0
    assert report.fft_sine.freq_error_hz == 0.0


def test_gain_mismatch_is_isolated(tmp_path: Path):
    """Linear gain difference should be detected without ruining waveform correlation."""
    sr = 48000
    t = np.arange(sr) / sr
    ref_sig = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)
    # Target is attenuated by 6 dB (half amplitude)
    tgt_sig = 0.25 * np.sin(2.0 * np.pi * 1000.0 * t)

    ref = tmp_path / "ref.wav"
    tgt = tmp_path / "tgt.wav"
    wavfile.write(str(ref), sr, (ref_sig * 32767.0).astype(np.int16))
    wavfile.write(str(tgt), sr, (tgt_sig * 32767.0).astype(np.int16))

    report = ac.compare_audio(ref, tgt, auto_align=True)
    # Optimal linear scale should be ~2.0 (+6 dB)
    assert 1.95 < report.waveform.optimal_gain_linear < 2.05
    assert 5.8 < report.waveform.optimal_gain_db < 6.2
    assert report.waveform.correlation_coefficient > 0.999
    assert report.waveform.snr_db > 70.0


def test_time_lag_detected_and_compensated(tmp_path: Path):
    """Sub-sample and integer sample lag should be detected and aligned."""
    sr = 48000
    t = np.arange(sr * 2) / sr
    sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)

    shift = 45  # 45 samples delay
    ref_sig = sig[shift:]
    tgt_sig = sig[:-shift]  # delayed relative to ref

    ref = tmp_path / "ref.wav"
    tgt = tmp_path / "tgt.wav"
    wavfile.write(str(ref), sr, (ref_sig * 32767.0).astype(np.int16))
    wavfile.write(str(tgt), sr, (tgt_sig * 32767.0).astype(np.int16))

    report = ac.compare_audio(ref, tgt, auto_align=True)
    assert abs(report.waveform.time_delay_samples - shift) < 1.0
    assert report.waveform.correlation_coefficient > 0.999


def test_fft_sine_tracking_and_thd(tmp_path: Path):
    """FFT peak tracking accurately measures frequency and harmonic distortion."""
    sr = 48000
    t = np.arange(sr) / sr
    # Reference: 1000 Hz fundamental
    ref_sig = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)
    # Target: 1000 Hz fundamental + 2nd harmonic (2000 Hz) at -26 dB (5% amplitude)
    tgt_sig = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t) + 0.025 * np.sin(2.0 * np.pi * 2000.0 * t)

    ref = tmp_path / "ref.wav"
    tgt = tmp_path / "tgt.wav"
    wavfile.write(str(ref), sr, (ref_sig * 32767.0).astype(np.int16))
    wavfile.write(str(tgt), sr, (tgt_sig * 32767.0).astype(np.int16))

    report = ac.compare_audio(ref, tgt, run_fft_sine=True)
    assert report.fft_sine is not None
    assert abs(report.fft_sine.ref_dominant_freq_hz - 1000.0) < 1.0
    assert abs(report.fft_sine.target_dominant_freq_hz - 1000.0) < 1.0
    assert report.fft_sine.freq_error_hz < 0.1
    # Harmonic at 5% amplitude corresponds to THD of 20*log10(0.05) ≈ -26 dB
    assert -28.0 < report.fft_sine.thd_plus_n_db < -24.0
    assert 24.0 < report.fft_sine.sinad_db < 28.0


def test_noise_degradation_scores(tmp_path: Path):
    """Injecting additive noise properly degrades SNR and composite score."""
    sr = 48000
    t = np.arange(sr) / sr
    clean = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)
    noisy = clean + np.random.default_rng(42).normal(0.0, 0.05, len(clean))

    ref = tmp_path / "ref.wav"
    tgt = tmp_path / "tgt.wav"
    wavfile.write(str(ref), sr, (clean * 32767.0).astype(np.int16))
    wavfile.write(str(tgt), sr, np.clip(noisy * 32767.0, -32768, 32767).astype(np.int16))

    report = ac.compare_audio(ref, tgt)
    # Signal amplitude 0.5, noise std 0.05 => SNR ~ 20 dB
    assert 17.0 < report.waveform.snr_db < 23.0
    assert report.composite_score.score < 90.0


def test_stereo_channels_handled(tmp_path: Path):
    """Multi-channel (stereo) audio files are compared across all channels."""
    sr = 48000
    t = np.arange(sr) / sr
    ch0 = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    ch1 = 0.5 * np.sin(2.0 * np.pi * 880.0 * t)
    stereo = np.column_stack([ch0, ch1])

    ref = tmp_path / "stereo.wav"
    wavfile.write(str(ref), sr, (stereo * 32767.0).astype(np.int16))

    report = ac.compare_audio(ref, ref)
    assert report.channels == 2
    assert report.composite_score.score == 100.0


def test_cli_execution_table_and_json(tmp_path: Path):
    """CLI works cleanly in both table and json modes."""
    ref = tmp_path / "ref.wav"
    _make_sine_wav(ref, freq=800.0, dur=1.0)

    # 1. Table mode to stdout
    proc_table = subprocess.run(
        [sys.executable, str(UTIL), "--ref", str(ref), "--target", str(ref), "--fft-sine"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "AUDIO COMPARATOR REPORT" in proc_table.stdout
    assert "COMPOSITE SIMILARITY SCORE: 100.0" in proc_table.stdout

    # 2. JSON mode saved to file
    out_json = tmp_path / "report.json"
    subprocess.run(
        [sys.executable, str(UTIL), "--ref", str(ref), "--target", str(ref),
         "--format", "json", "-o", str(out_json), "--fft-sine", "--freq-response"],
        check=True,
    )
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["composite_score"]["score"] == 100.0
    assert "waveform" in payload
    assert "spectral" in payload
    assert "dropouts" in payload
    assert "fft_sine" in payload
    assert "frequency_response" in payload


# ============================================================================
# Positive Tests: Complex Signals & Near-Transparent Variations
# ============================================================================

def test_positive_multitone_speech_like(tmp_path: Path):
    """Complex multi-tone audio with mild linear analog scaling gives high score."""
    sr = 48000
    t = np.arange(sr * 2) / sr
    # Multitone mimicking vocal formants: 300, 800, 1500, 2400 Hz
    ref_sig = (
        0.3 * np.sin(2.0 * np.pi * 300.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 800.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 1500.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 2400.0 * t)
    )
    # Target has -0.8 dB attenuation and tiny 0.05 sample phase lag
    tgt_sig = ref_sig * 0.912

    ref = tmp_path / "ref_multitone.wav"
    tgt = tmp_path / "tgt_multitone.wav"
    wavfile.write(str(ref), sr, (ref_sig * 32767.0).astype(np.int16))
    wavfile.write(str(tgt), sr, (tgt_sig * 32767.0).astype(np.int16))

    report = ac.compare_audio(ref, tgt, auto_align=True)
    assert report.composite_score.score >= 95.0
    assert report.composite_score.grade == "Studio / Transparent"
    assert report.waveform.correlation_coefficient > 0.9999
    assert report.waveform.snr_db > 80.0


def test_positive_sweep_comparison(tmp_path: Path):
    """Linear chirp sweep compared against itself achieves 100% score."""
    sr = 48000
    t = np.arange(sr * 3) / sr
    # Sweep from 100 to 4000 Hz over 3 seconds
    sweep = 0.5 * signal.chirp(t, f0=100.0, t1=3.0, f1=4000.0, method="linear")

    ref = tmp_path / "sweep.wav"
    wavfile.write(str(ref), sr, (sweep * 32767.0).astype(np.int16))

    report = ac.compare_audio(ref, ref)
    assert report.composite_score.score == 100.0
    assert report.spectral.log_spectral_distance_db == 0.0


# ============================================================================
# Negative Tests: Fails on Genuinely Different Signals
# ============================================================================

def test_negative_completely_different_frequencies(tmp_path: Path):
    """Comparing two entirely different frequencies (440 Hz vs 2500 Hz) fails completely."""
    sr = 48000
    ref = tmp_path / "tone_440.wav"
    tgt = tmp_path / "tone_2500.wav"
    _make_sine_wav(ref, freq=440.0, dur=1.0)
    _make_sine_wav(tgt, freq=2500.0, dur=1.0)

    report = ac.compare_audio(ref, tgt, run_fft_sine=True)
    # Correlation between orthogonal frequencies is near zero
    assert abs(report.waveform.correlation_coefficient) < 0.05
    # Negative SNR (noise energy exceeds signal energy)
    assert report.waveform.snr_db < 1.0
    # Composite score must be low (degraded)
    assert report.composite_score.score < 35.0
    assert report.composite_score.grade == "Degraded / Failed Sync"
    assert report.fft_sine.freq_error_hz > 2000.0


def test_negative_audio_vs_pure_silence(tmp_path: Path):
    """Active audio compared against complete silence fails with near-zero score."""
    sr = 48000
    ref = tmp_path / "audio.wav"
    tgt = tmp_path / "silence.wav"
    _make_sine_wav(ref, freq=1000.0, dur=1.0)

    # Pure digital silence
    silence = np.zeros(sr, dtype=np.int16)
    wavfile.write(str(tgt), sr, silence)

    report = ac.compare_audio(ref, tgt)
    assert report.waveform.correlation_coefficient == 0.0
    assert report.waveform.snr_db <= 0.0
    assert report.composite_score.score < 20.0
    assert report.composite_score.grade == "Degraded / Failed Sync"


def test_negative_white_noise_vs_sine(tmp_path: Path):
    """Broadband white noise vs pure tone has no coherence and fails scoring."""
    sr = 48000
    ref = tmp_path / "sine.wav"
    tgt = tmp_path / "noise.wav"
    _make_sine_wav(ref, freq=1000.0, dur=1.0)

    rng = np.random.default_rng(1234)
    noise = (rng.uniform(-0.5, 0.5, sr) * 32767.0).astype(np.int16)
    wavfile.write(str(tgt), sr, noise)

    report = ac.compare_audio(ref, tgt)
    assert abs(report.waveform.correlation_coefficient) < 0.05
    assert report.composite_score.score < 30.0
    assert report.composite_score.grade == "Degraded / Failed Sync"


def test_negative_cli_fails_with_min_score_threshold(tmp_path: Path):
    """CLI fails with exit code 1 when comparing different files if --min-score threshold is not met."""
    ref = tmp_path / "tone_1000.wav"
    tgt = tmp_path / "tone_3000.wav"
    _make_sine_wav(ref, freq=1000.0, dur=1.0)
    _make_sine_wav(tgt, freq=3000.0, dur=1.0)

    # With --min-score 75.0, comparing 1000 Hz vs 3000 Hz must fail with exit code 1
    proc = subprocess.run(
        [sys.executable, str(UTIL), "--ref", str(ref), "--target", str(tgt), "--min-score", "75.0"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "FAIL: Composite score" in proc.stderr
    assert "below minimum threshold 75.0" in proc.stderr


# ============================================================================
# Dropout / Mute Detection Test
# ============================================================================

def test_dropout_detection_and_score_penalty(tmp_path: Path):
    """A 150 ms dropout (silence gap) in the target signal is detected and penalized."""
    sr = 48000
    t = np.arange(sr * 2) / sr
    ref_sig = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)
    tgt_sig = ref_sig.copy()

    # Inject 150 ms silence gap in the middle (sample 48000 to 55200: 7200 samples)
    tgt_sig[48000:55200] = 0.0

    ref = tmp_path / "ref_continuous.wav"
    tgt = tmp_path / "tgt_dropout.wav"
    wavfile.write(str(ref), sr, (ref_sig * 32767.0).astype(np.int16))
    wavfile.write(str(tgt), sr, (tgt_sig * 32767.0).astype(np.int16))

    report = ac.compare_audio(ref, tgt)
    # Must detect exactly 1 dropout event
    assert report.dropouts.dropout_count == 1
    # Duration ~150 ms (windowed boundaries within 120 - 170 ms)
    assert 120.0 <= report.dropouts.max_dropout_duration_ms <= 170.0
    assert 120.0 <= report.dropouts.total_dropout_duration_ms <= 170.0

    # Dropout degrades SNR, elevates spectral distance, and penalizes score
    assert report.waveform.snr_db < 20.0
    assert report.waveform.max_abs_error > 0.45
    assert report.spectral.log_spectral_distance_db > 0.3
    assert report.composite_score.score < 80.0
