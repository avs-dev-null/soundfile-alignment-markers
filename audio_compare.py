#!/usr/bin/env python3
"""
audio_compare.py - Audio quality comparator and similarity analyzer.

Compares a reference audio file (ref.wav) against a target/recorded audio file
(e.g., recorded.synced.wav) and computes objective waveform, spectral, harmonic
(THD+N / SINAD), and perceptual similarity metrics.

Key features:
  - Sub-sample cross-correlation lag estimation and alignment.
  - Optimal least-squares linear gain matching (isolates volume knob differences).
  - Waveform metrics: SNR, SDR, correlation coefficient (rho), RMSE, peak error.
  - Spectral metrics: Spectral Convergence, Log-Spectral Distance (LSD),
    and Log-Mel filterbank distance.
  - FFT Sine / harmonic distortion tracking: dominant peak frequency, error (Hz/ppm),
    THD+N (dB), and SINAD (dB).
  - Empirical transfer function H(f) estimation via Welch cross-spectral density.
  - Composite similarity score (0 to 100%) with grading: Studio, Broadcast, Codec, Degraded.
  - Formats: clean ASCII table or machine-readable JSON.

Usage:
  python audio_compare.py --ref ref.wav --target recorded.synced.wav
  python audio_compare.py --ref ref.wav --target recorded.synced.wav --format json -o report.json
  python audio_compare.py --ref ref.wav --target recorded.synced.wav --fft-sine --freq-response
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.fft import rfft, rfftfreq
from scipy.io import wavfile


# ============================================================================
# Data Structures
# ============================================================================

@dataclass
class WaveformMetrics:
    optimal_gain_linear: float
    optimal_gain_db: float
    time_delay_samples: float
    time_delay_ms: float
    correlation_coefficient: float
    snr_db: float
    sdr_db: float
    rmse: float
    max_abs_error: float


@dataclass
class FFTSineMetrics:
    ref_dominant_freq_hz: float
    target_dominant_freq_hz: float
    freq_error_hz: float
    freq_error_ppm: float
    fundamental_level_db: float
    thd_plus_n_db: float
    sinad_db: float


@dataclass
class SpectralMetrics:
    spectral_convergence: float
    log_spectral_distance_db: float
    mel_spectral_distance_db: float


@dataclass
class DropoutMetrics:
    dropout_count: int
    total_dropout_duration_ms: float
    max_dropout_duration_ms: float


@dataclass
class FrequencyResponseSummary:
    min_magnitude_db: float
    max_magnitude_db: float
    mean_magnitude_db: float
    gain_flatness_db: float


@dataclass
class CompositeScore:
    score: float
    grade: str


@dataclass
class ComparisonReport:
    reference_file: str
    target_file: str
    sample_rate: int
    channels: int
    analyzed_samples: int
    duration_sec: float
    waveform: WaveformMetrics
    spectral: SpectralMetrics
    dropouts: DropoutMetrics
    fft_sine: FFTSineMetrics | None
    frequency_response: FrequencyResponseSummary | None
    composite_score: CompositeScore


# ============================================================================
# Audio Loading & Preprocessing
# ============================================================================

def _to_float(data: np.ndarray) -> np.ndarray:
    """Converts integer or float WAV audio to float64 in range [-1.0, 1.0]."""
    if data.dtype == np.uint8:
        norm = (data.astype(np.float64) - 127.5) / 127.5
    elif data.dtype == np.int16:
        norm = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        norm = data.astype(np.float64) / 2147483648.0
    elif data.dtype in (np.float32, np.float64):
        norm = data.astype(np.float64)
    else:
        raise ValueError(f"Unsupported audio dtype: {data.dtype}")

    if norm.ndim == 1:
        return norm[np.newaxis, :]  # shape: (1, samples)
    return norm.T  # shape: (channels, samples)


def load_audio(path: Path | str) -> tuple[int, np.ndarray]:
    """
    Reads a WAV file and returns (sample_rate, channels_float),
    where channels_float has shape (channels, samples) in [-1.0, 1.0].
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    sr, data = wavfile.read(str(p))
    return int(sr), _to_float(data)


def remove_dc_offset(audio: np.ndarray) -> np.ndarray:
    """Subtracts the mean along the sample axis (per channel)."""
    return audio - np.mean(audio, axis=-1, keepdims=True)


# ============================================================================
# Waveform Alignment & Metrics
# ============================================================================

def find_subsample_delay(ref: np.ndarray, target: np.ndarray, max_lag_samples: int = 4800) -> float:
    """
    Computes sub-sample time delay using FFT cross-correlation and parabolic peak interpolation.
    Positive delay means target is lagging behind ref.
    """
    r = ref if ref.ndim == 1 else np.mean(ref, axis=0)
    t = target if target.ndim == 1 else np.mean(target, axis=0)

    n = min(len(r), len(t))
    r = r[:n]
    t = t[:n]

    corr = signal.correlate(t, r, mode="full", method="fft")
    lags = signal.correlation_lags(len(t), len(r), mode="full")

    valid = np.abs(lags) <= max_lag_samples
    corr_win = corr[valid]
    lags_win = lags[valid]

    peak_idx = int(np.argmax(corr_win))
    best_lag = float(lags_win[peak_idx])

    # Parabolic sub-sample peak refinement
    if 0 < peak_idx < len(corr_win) - 1:
        alpha = float(corr_win[peak_idx - 1])
        beta = float(corr_win[peak_idx])
        gamma = float(corr_win[peak_idx + 1])
        denom = 2.0 * (alpha - 2.0 * beta + gamma)
        if abs(denom) > 1e-12:
            delta = (alpha - gamma) / denom
            return float(best_lag + delta)

    return best_lag


def compute_optimal_gain(ref: np.ndarray, target: np.ndarray) -> float:
    """Computes least-squares linear scale factor alpha that minimizes ||ref - alpha * target||^2."""
    denom = float(np.sum(target ** 2))
    if denom < 1e-12:
        return 1.0
    numer = float(np.sum(ref * target))
    return numer / denom


def align_and_compute_waveform(
    ref: np.ndarray, target: np.ndarray, sample_rate: int, auto_align: bool = True
) -> tuple[np.ndarray, np.ndarray, WaveformMetrics]:
    """
    Pre-aligns target to reference (sub-sample delay & optimal gain),
    and computes waveform domain similarity metrics.
    """
    r = remove_dc_offset(ref)
    t = remove_dc_offset(target)

    # Truncate to common length
    min_len = min(r.shape[-1], t.shape[-1])
    r = r[:, :min_len]
    t = t[:, :min_len]

    if auto_align and min_len > 16:
        delay_samples = find_subsample_delay(r, t)
        int_delay = int(round(delay_samples))
        if int_delay > 0:
            t = t[:, int_delay:]
            r = r[:, :t.shape[-1]]
        elif int_delay < 0:
            shift = abs(int_delay)
            r = r[:, shift:]
            t = t[:, :r.shape[-1]]
    else:
        delay_samples = 0.0

    delay_ms = (delay_samples / sample_rate) * 1000.0

    # Ensure matching length after shifting
    min_len = min(r.shape[-1], t.shape[-1])
    r = r[:, :min_len]
    t = t[:, :min_len]

    if auto_align:
        alpha = compute_optimal_gain(r, t)
    else:
        alpha = 1.0

    gain_db = 20.0 * np.log10(max(abs(alpha), 1e-9))
    t_scaled = alpha * t

    diff = r - t_scaled
    noise_power = float(np.mean(diff ** 2))
    signal_power = float(np.mean(r ** 2))

    snr_db = 10.0 * np.log10(max(signal_power, 1e-12) / max(noise_power, 1e-12))
    rmse = float(np.sqrt(noise_power))
    max_err = float(np.max(np.abs(diff)))

    r_flat = r.flatten()
    t_flat = t_scaled.flatten()
    std_prod = float(np.std(r_flat) * np.std(t_flat))
    if std_prod > 1e-12:
        cov = float(np.cov(r_flat, t_flat)[0, 1])
        rho = float(np.clip(cov / std_prod, -1.0, 1.0))
    else:
        rho = 0.0

    metrics = WaveformMetrics(
        optimal_gain_linear=round(alpha, 6),
        optimal_gain_db=round(gain_db, 3),
        time_delay_samples=round(delay_samples, 3),
        time_delay_ms=round(delay_ms, 4),
        correlation_coefficient=round(rho, 6),
        snr_db=round(snr_db, 2),
        sdr_db=round(snr_db, 2),
        rmse=round(rmse, 6),
        max_abs_error=round(max_err, 6),
    )
    return r, t_scaled, metrics


# ============================================================================
# FFT Sine & Harmonic Distortion (THD+N / SINAD)
# ============================================================================

def compute_fft_sine_metrics(
    ref: np.ndarray, target: np.ndarray, sample_rate: int
) -> FFTSineMetrics:
    """
    Computes spectral peak tracking, frequency error (Hz/ppm), and THD+N / SINAD
    using Blackman-Harris windowed FFT.
    """
    r = ref if ref.ndim == 1 else np.mean(ref, axis=0)
    t = target if target.ndim == 1 else np.mean(target, axis=0)
    n = len(r)

    if n < 32:
        return FFTSineMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    window = signal.windows.blackmanharris(n)
    r_fft = np.abs(rfft(r * window))
    t_fft = np.abs(rfft(t * window))
    freqs = rfftfreq(n, d=1.0 / sample_rate)

    ref_peak_bin = int(np.argmax(r_fft))
    tgt_peak_bin = int(np.argmax(t_fft))

    def _parabolic_freq(peak_bin: int, spectrum: np.ndarray) -> float:
        if 0 < peak_bin < len(spectrum) - 1:
            a = float(spectrum[peak_bin - 1])
            b = float(spectrum[peak_bin])
            c = float(spectrum[peak_bin + 1])
            denom = a - 2.0 * b + c
            if abs(denom) > 1e-12:
                delta = 0.5 * (a - c) / denom
                return float(freqs[peak_bin] + delta * (freqs[1] - freqs[0]))
        return float(freqs[peak_bin])

    ref_freq = _parabolic_freq(ref_peak_bin, r_fft)
    tgt_freq = _parabolic_freq(tgt_peak_bin, t_fft)

    freq_err = abs(tgt_freq - ref_freq)
    freq_err_ppm = (freq_err / max(ref_freq, 1.0)) * 1e6

    bin_width = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    peak_band = max(3, int(round(5.0 / max(bin_width, 1e-3))))
    f_low = max(0, tgt_peak_bin - peak_band)
    f_high = min(len(t_fft), tgt_peak_bin + peak_band + 1)

    fundamental_energy = float(np.sum(t_fft[f_low:f_high] ** 2))
    total_energy = float(np.sum(t_fft ** 2))
    distortion_energy = max(total_energy - fundamental_energy, 1e-12)

    thd_n = 10.0 * np.log10(distortion_energy / max(fundamental_energy, 1e-12))
    sinad = -thd_n

    peak_mag_db = 20.0 * np.log10(max(float(t_fft[tgt_peak_bin]), 1e-12) / (n / 2.0))

    return FFTSineMetrics(
        ref_dominant_freq_hz=round(ref_freq, 2),
        target_dominant_freq_hz=round(tgt_freq, 2),
        freq_error_hz=round(freq_err, 4),
        freq_error_ppm=round(freq_err_ppm, 2),
        fundamental_level_db=round(peak_mag_db, 2),
        thd_plus_n_db=round(thd_n, 2),
        sinad_db=round(sinad, 2),
    )


# ============================================================================
# Spectral Distances (SC, LSD, Mel Filterbank)
# ============================================================================

def _compute_stft_mag(audio: np.ndarray, sample_rate: int, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    x = audio if audio.ndim == 1 else np.mean(audio, axis=0)
    actual_nperseg = min(n_fft, len(x))
    actual_noverlap = min(n_fft - hop, actual_nperseg // 2)
    _, _, zxx = signal.stft(x, fs=sample_rate, nperseg=actual_nperseg, noverlap=actual_noverlap)
    return np.abs(zxx) + 1e-12


def _create_mel_filterbank(sample_rate: int, num_bins: int, n_mels: int = 32) -> np.ndarray:
    """Pure NumPy triangular Mel filterbank matrix without external dependencies."""
    f_min = 0.0
    f_max = sample_rate / 2.0

    mel_min = 2595.0 * np.log10(1.0 + f_min / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + f_max / 700.0)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)

    n_fft = (num_bins - 1) * 2
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    bins = np.clip(bins, 0, num_bins - 1)

    weights = np.zeros((n_mels, num_bins), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left = bins[m - 1]
        center = bins[m]
        right = bins[m + 1]
        for k in range(left, center):
            weights[m - 1, k] = (k - left) / max(center - left, 1)
        for k in range(center, right):
            weights[m - 1, k] = (right - k) / max(right - center, 1)

    return weights


def compute_spectral_metrics(
    ref: np.ndarray, target: np.ndarray, sample_rate: int, floor_db: float = -80.0
) -> SpectralMetrics:
    """Computes Spectral Convergence (SC), Log-Spectral Distance (LSD), and Mel Spectral Distance."""
    stft_ref = _compute_stft_mag(ref, sample_rate)
    stft_tgt = _compute_stft_mag(target, sample_rate)

    min_frames = min(stft_ref.shape[1], stft_tgt.shape[1])
    min_bins = min(stft_ref.shape[0], stft_tgt.shape[0])
    stft_ref = stft_ref[:min_bins, :min_frames]
    stft_tgt = stft_tgt[:min_bins, :min_frames]

    # 1. Spectral Convergence
    diff_norm = float(np.linalg.norm(stft_ref - stft_tgt, ord="fro"))
    ref_norm = float(np.linalg.norm(stft_ref, ord="fro"))
    sc = diff_norm / max(ref_norm, 1e-12)

    # 2. Log-Spectral Distance (LSD) in dB (floored to avoid quantization noise bias in silent bins)
    log_ref = np.maximum(20.0 * np.log10(stft_ref), floor_db)
    log_tgt = np.maximum(20.0 * np.log10(stft_tgt), floor_db)
    frame_lsd = np.sqrt(np.mean((log_ref - log_tgt) ** 2, axis=0))
    lsd_db = float(np.mean(frame_lsd))

    # 3. Log-Mel Filterbank Distance
    mel_bank = _create_mel_filterbank(sample_rate, num_bins=min_bins, n_mels=32)
    mel_ref = np.maximum(20.0 * np.log10(np.dot(mel_bank, stft_ref) + 1e-6), floor_db)
    mel_tgt = np.maximum(20.0 * np.log10(np.dot(mel_bank, stft_tgt) + 1e-6), floor_db)
    mel_dist_db = float(np.mean(np.sqrt(np.mean((mel_ref - mel_tgt) ** 2, axis=0))))

    return SpectralMetrics(
        spectral_convergence=round(sc, 4),
        log_spectral_distance_db=round(lsd_db, 2),
        mel_spectral_distance_db=round(mel_dist_db, 2),
    )


# ============================================================================
# Frequency Response H(f)
# ============================================================================

def estimate_frequency_response_summary(
    ref: np.ndarray, target: np.ndarray, sample_rate: int
) -> FrequencyResponseSummary:
    """Estimates empirical transfer function H(f) and returns magnitude tilt statistics."""
    r = ref if ref.ndim == 1 else np.mean(ref, axis=0)
    t = target if target.ndim == 1 else np.mean(target, axis=0)
    nperseg = min(2048, len(r))

    _, p_xx = signal.welch(r, fs=sample_rate, nperseg=nperseg)
    _, p_xy = signal.csd(r, t, fs=sample_rate, nperseg=nperseg)

    h_complex = p_xy / np.maximum(p_xx, 1e-12)
    h_mag_db = 20.0 * np.log10(np.maximum(np.abs(h_complex), 1e-6))

    # Restrict to meaningful frequencies (above DC and below 90% Nyquist)
    valid_idx = slice(1, int(len(h_mag_db) * 0.9))
    valid_mag = h_mag_db[valid_idx]

    min_db = float(np.min(valid_mag))
    max_db = float(np.max(valid_mag))
    mean_db = float(np.mean(valid_mag))
    flatness_db = max_db - min_db

    return FrequencyResponseSummary(
        min_magnitude_db=round(min_db, 2),
        max_magnitude_db=round(max_db, 2),
        mean_magnitude_db=round(mean_db, 2),
        gain_flatness_db=round(flatness_db, 2),
    )


def detect_dropouts(
    ref: np.ndarray,
    target: np.ndarray,
    sample_rate: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    silence_threshold_db: float = -45.0,
    drop_threshold_ratio: float = 0.08,
) -> DropoutMetrics:
    """
    Detects audio dropouts and cutouts where reference is active but target drops to silence.
    """
    r = ref if ref.ndim == 1 else np.mean(ref, axis=0)
    t = target if target.ndim == 1 else np.mean(target, axis=0)

    frame_len = int(round(frame_ms * sample_rate / 1000.0))
    hop = int(round(hop_ms * sample_rate / 1000.0))

    if len(r) < frame_len:
        return DropoutMetrics(0, 0.0, 0.0)

    num_frames = (len(r) - frame_len) // hop
    if num_frames <= 0:
        return DropoutMetrics(0, 0.0, 0.0)

    silence_thresh_lin = 10.0 ** (silence_threshold_db / 10.0)
    dropout_flags: list[bool] = []

    for i in range(num_frames):
        beg = i * hop
        end = beg + frame_len
        r_energy = float(np.mean(r[beg:end] ** 2))
        t_energy = float(np.mean(t[beg:end] ** 2))

        # Ref is audibly active, but target dropped significantly or is silent
        is_active = r_energy > silence_thresh_lin
        is_dropped = t_energy < (r_energy * drop_threshold_ratio) or t_energy < 1e-6
        dropout_flags.append(is_active and is_dropped)

    # Cluster contiguous dropout frames into events
    events: list[float] = []
    in_event = False
    cur_len = 0

    for flag in dropout_flags:
        if flag:
            if not in_event:
                in_event = True
                cur_len = 1
            else:
                cur_len += 1
        else:
            if in_event:
                in_event = False
                dur_ms = ((cur_len - 1) * hop + frame_len) / sample_rate * 1000.0
                events.append(dur_ms)

    if in_event:
        dur_ms = ((cur_len - 1) * hop + frame_len) / sample_rate * 1000.0
        events.append(dur_ms)

    count = len(events)
    total_ms = float(np.sum(events)) if count > 0 else 0.0
    max_ms = float(np.max(events)) if count > 0 else 0.0

    return DropoutMetrics(
        dropout_count=count,
        total_dropout_duration_ms=round(total_ms, 2),
        max_dropout_duration_ms=round(max_ms, 2),
    )


# ============================================================================
# Composite Score & Report
# ============================================================================

def compute_composite_score(
    rho: float, snr_db: float, lsd_db: float, dropouts: DropoutMetrics | None = None
) -> CompositeScore:
    """
    Computes weighted normalized score (0 - 100%):
      Score = 0.40 * S_rho + 0.35 * S_snr + 0.25 * S_lsd - DropoutPenalty
    """
    s_rho = max(0.0, rho) * 100.0
    s_snr = float(np.clip((snr_db / 40.0) * 100.0, 0.0, 100.0))
    s_lsd = float(np.clip(100.0 - (lsd_db / 12.0) * 100.0, 0.0, 100.0))

    base_score = 0.40 * s_rho + 0.35 * s_snr + 0.25 * s_lsd

    # Penalize dropouts / audio cutouts
    penalty = 0.0
    if dropouts and dropouts.dropout_count > 0:
        penalty = dropouts.dropout_count * 15.0 + min(dropouts.total_dropout_duration_ms * 0.1, 40.0)

    score = round(float(np.clip(base_score - penalty, 0.0, 100.0)), 1)

    if score >= 95.0:
        grade = "Studio / Transparent"
    elif score >= 85.0:
        grade = "Broadcast Quality"
    elif score >= 70.0:
        grade = "Acceptable (Codec / Telecom)"
    else:
        grade = "Degraded / Failed Sync"

    return CompositeScore(score=score, grade=grade)


def compare_audio(
    ref_path: Path | str,
    target_path: Path | str,
    auto_align: bool = True,
    run_fft_sine: bool = False,
    run_freq_response: bool = False,
) -> ComparisonReport:
    """Runs full comparative analysis between reference and target audio files."""
    sr_ref, ref_data = load_audio(ref_path)
    sr_tgt, tgt_data = load_audio(target_path)

    if sr_ref != sr_tgt:
        print(
            f"Warning: sample rates differ (ref: {sr_ref} Hz, target: {sr_tgt} Hz). "
            f"Metrics will be evaluated at target sample rate.",
            file=sys.stderr,
        )

    channels = min(ref_data.shape[0], tgt_data.shape[0])
    ref_matched = ref_data[:channels]
    tgt_matched = tgt_data[:channels]

    # Waveform domain
    r_aligned, t_aligned, wave_metrics = align_and_compute_waveform(
        ref_matched, tgt_matched, sample_rate=sr_tgt, auto_align=auto_align
    )

    # Spectral domain
    spec_metrics = compute_spectral_metrics(r_aligned, t_aligned, sample_rate=sr_tgt)

    # Dropout / mute detection
    dropout_metrics = detect_dropouts(r_aligned, t_aligned, sample_rate=sr_tgt)

    # Optional FFT Sine analysis
    fft_metrics = (
        compute_fft_sine_metrics(r_aligned, t_aligned, sample_rate=sr_tgt)
        if run_fft_sine
        else None
    )

    # Optional Frequency Response analysis
    fr_summary = (
        estimate_frequency_response_summary(r_aligned, t_aligned, sample_rate=sr_tgt)
        if run_freq_response
        else None
    )

    # Composite score
    composite = compute_composite_score(
        wave_metrics.correlation_coefficient,
        wave_metrics.snr_db,
        spec_metrics.log_spectral_distance_db,
        dropouts=dropout_metrics,
    )

    analyzed_samples = r_aligned.shape[-1]
    duration_sec = round(analyzed_samples / sr_tgt, 6)

    return ComparisonReport(
        reference_file=str(ref_path),
        target_file=str(target_path),
        sample_rate=sr_tgt,
        channels=channels,
        analyzed_samples=analyzed_samples,
        duration_sec=duration_sec,
        waveform=wave_metrics,
        spectral=spec_metrics,
        dropouts=dropout_metrics,
        fft_sine=fft_metrics,
        frequency_response=fr_summary,
        composite_score=composite,
    )


# ============================================================================
# Output Formatting
# ============================================================================

def format_ascii_table(report: ComparisonReport) -> str:
    """Formats comparison report into clean terminal ASCII table."""
    lines = [
        "=" * 78,
        f"AUDIO COMPARATOR REPORT: {Path(report.reference_file).name} vs {Path(report.target_file).name}",
        "=" * 78,
        f"Sample Rate: {report.sample_rate:,} Hz | Channels: {report.channels} | "
        f"Samples: {report.analyzed_samples:,} ({report.duration_sec:.3f} s)",
        "",
        "[ALIGNMENT & GAIN]",
        f"  Optimal Scale Gain : {report.waveform.optimal_gain_linear:.6f} "
        f"({report.waveform.optimal_gain_db:+.2f} dB)",
        f"  Residual Time Lag  : {report.waveform.time_delay_samples:+.3f} samples "
        f"({report.waveform.time_delay_ms:+.4f} ms)",
        "",
        "[WAVEFORM METRICS]",
        f"  Correlation (rho)  : {report.waveform.correlation_coefficient:.6f}",
        f"  Signal-to-Noise    : {report.waveform.snr_db:.2f} dB",
        f"  Signal-to-Distort  : {report.waveform.sdr_db:.2f} dB",
        f"  RMSE               : {report.waveform.rmse:.6f}",
        f"  Peak Abs Error     : {report.waveform.max_abs_error:.6f}",
        "",
        "[SPECTRAL & PERCEPTUAL]",
        f"  Spectral Conv.     : {report.spectral.spectral_convergence:.4f}",
        f"  Log-Spectral Dist. : {report.spectral.log_spectral_distance_db:.2f} dB",
        f"  Mel-Filterbank Dist: {report.spectral.mel_spectral_distance_db:.2f} dB",
        "",
        "[DROPOUTS & SILENCE GAPS]",
        f"  Dropout Count      : {report.dropouts.dropout_count}",
        f"  Total Duration     : {report.dropouts.total_dropout_duration_ms:.2f} ms",
        f"  Max Single Gap     : {report.dropouts.max_dropout_duration_ms:.2f} ms",
    ]

    if report.fft_sine:
        lines.extend([
            "",
            "[FFT SINE / HARMONIC DISTORTION]",
            f"  Ref Dominant Freq  : {report.fft_sine.ref_dominant_freq_hz:.2f} Hz",
            f"  Target Dominant    : {report.fft_sine.target_dominant_freq_hz:.2f} Hz "
            f"(Error: {report.fft_sine.freq_error_hz:.2f} Hz, {report.fft_sine.freq_error_ppm:+.1f} ppm)",
            f"  Fundamental Level  : {report.fft_sine.fundamental_level_db:.2f} dBFS",
            f"  THD+N              : {report.fft_sine.thd_plus_n_db:.2f} dB",
            f"  SINAD              : {report.fft_sine.sinad_db:.2f} dB",
        ])

    if report.frequency_response:
        lines.extend([
            "",
            "[FREQUENCY RESPONSE H(f)]",
            f"  Mean Level Offset  : {report.frequency_response.mean_magnitude_db:+.2f} dB",
            f"  Gain Flatness (P-P): {report.frequency_response.gain_flatness_db:.2f} dB "
            f"[{report.frequency_response.min_magnitude_db:+.1f} .. {report.frequency_response.max_magnitude_db:+.1f} dB]",
        ])

    lines.extend([
        "-" * 78,
        f"COMPOSITE SIMILARITY SCORE: {report.composite_score.score:.1f} / 100.0 "
        f"({report.composite_score.grade})",
        "=" * 78,
    ])
    return "\n".join(lines)


# ============================================================================
# CLI Entrypoint
# ============================================================================

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio_compare.py",
        description="Audio quality comparator and similarity analyzer.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python audio_compare.py --ref ref.wav --target rec.synced.wav\n"
            "  python audio_compare.py --ref ref.wav --target rec.synced.wav --format json -o report.json\n"
            "  python audio_compare.py --ref ref.wav --target rec.synced.wav --fft-sine --freq-response\n"
        ),
    )
    parser.add_argument("--ref", type=Path, required=True, help="path to reference clean WAV file")
    parser.add_argument("--target", type=Path, required=True, help="path to target/recorded WAV file")
    parser.add_argument(
        "--format", choices=["table", "json"], default="table", help="output format (default: table)"
    )
    parser.add_argument("-o", "--output", type=Path, default=None, help="optional path to save output")
    parser.add_argument(
        "--fft-sine", action="store_true", help="run detailed peak FFT sine tracking & THD+N analysis"
    )
    parser.add_argument(
        "--freq-response", action="store_true", help="estimate empirical frequency response H(f) curve"
    )
    parser.add_argument(
        "--no-auto-align",
        action="store_true",
        help="disable sub-sample lag and optimal gain pre-alignment",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        metavar="SCORE",
        help="minimum composite score required; exits with code 1 if score is lower",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    args = _build_parser().parse_args(argv)

    try:
        report = compare_audio(
            ref_path=args.ref,
            target_path=args.target,
            auto_align=not args.no_auto_align,
            run_fft_sine=args.fft_sine,
            run_freq_response=args.freq_response,
        )
    except Exception as exc:
        print(f"Error during comparison: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        output_text = json.dumps(asdict(report), indent=2, ensure_ascii=False)
    else:
        output_text = format_ascii_table(report)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output_text, encoding="utf-8")
        print(f"Report saved to: {args.output}")
    else:
        print(output_text)

    if args.min_score is not None and report.composite_score.score < args.min_score:
        print(
            f"FAIL: Composite score {report.composite_score.score:.1f} is below minimum threshold {args.min_score:.1f}",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
