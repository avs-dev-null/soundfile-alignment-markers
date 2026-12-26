# Audio Comparator: Architecture & Metrics Design Document

## 1. Overview & Objectives

This document specifies the architecture, signal processing algorithms, and reference Python implementations for `audio_compare`, a lightweight CLI utility designed to objectively evaluate audio quality and similarity between:
1. **`ref.wav`**: Original reference digital audio file.
2. **`target.wav`** (`recorded.synced.wav`): Audio transmitted over an analog or lossy codec path, then synchronized and time-aligned (e.g., via `audio_marker.py`).

### Key Design Constraints
- **Minimal Dependencies**: Pure Python standard library + `numpy` + `scipy` (already part of the project). No heavy frameworks (no PyTorch, TensorFlow, Numba, or Librosa).
- **External CLI Integration**: Optional integration with `sox` (or `ffmpeg`) strictly for metadata verification or visualization.
- **Physical Realism**: Robust to real-world analog path artifacts:
  - Linear gain scaling and DC offset.
  - Sub-sample residual time delay / phase lag.
  - Linear frequency response coloration (high/low pass filtering, tilt).
  - Non-linear harmonic distortion (THD) and saturation.
  - Background noise floor (SNR / SINAD).

---

## 2. CLI Specification

```bash
# Basic usage with terminal table output:
audio_compare --ref ref.wav --target rec.synced.wav

# Machine-readable JSON output:
audio_compare --ref ref.wav --target rec.synced.wav --format json --output report.json

# Specialized analysis with FFT sine tracking and frequency response estimation:
audio_compare --ref ref.wav --target rec.synced.wav --fft-sine --freq-response
```

### CLI Options
| Argument | Type | Default | Description |
|---|---|---|---|
| `--ref` | `Path` | *Required* | Path to clean reference WAV file |
| `--target` | `Path` | *Required* | Path to recorded/synced target WAV file |
| `--format` | `table \| json` | `table` | Output presentation format |
| `--output`, `-o` | `Path` | `None` | Optional file path to save report |
| `--min-score` | `float` | `None` | Fail with exit code 1 if composite score is below this threshold |
| `--fft-sine` | `flag` | `False` | Run detailed peak FFT sine tracking & THD+N |
| `--freq-response` | `flag` | `False` | Estimate analog transfer function $H(f)$ |
| `--auto-align` | `flag` | `True` | Compensate sub-sample lag and global gain before metric calculation |

---

## 3. Processing Pipeline

```mermaid
graph TD
    A[ref.wav] --> C[Load & Validate Audio]
    B[target.wav] --> C
    C --> D[DC Offset Removal & Pre-filtering]
    D --> E[Sub-sample Lag & Gain Alignment]
    E --> F[Waveform Domain Metrics]
    E --> G[Spectral Domain Metrics]
    E --> H[FFT Sine & THD+N Analysis]
    E --> I[Transfer Function H f]
    F --> J[Aggregator & Composite Score]
    G --> J
    H --> J
    I --> J
    J --> K[Output Table / JSON]
```

---

## 4. Core Metrics Breakdown

### A. Alignment & Waveform Domain Metrics
1. **Sub-sample Lag Compensation**:
   - Cross-correlation peak localized with parabolic interpolation to resolve delays smaller than 1 sample.
2. **Optimal Linear Gain ($\alpha$)**:
   - Least-squares gain matching: $\alpha = \frac{\langle x_{\text{ref}}, x_{\text{target}} \rangle}{\|x_{\text{target}}\|^2}$. Eliminates false error penalties caused purely by analog volume knob adjustments.
3. **Normalized Cross-Correlation ($\rho$)**:
   - Peak correlation coefficient in $[-1.0, 1.0]$. Measures waveform shape preservation.
4. **Signal-to-Noise Ratio (SNR) & Signal-to-Distortion Ratio (SDR)**:
   - $\text{SNR} = 10 \log_{10} \frac{\sum x_{\text{ref}}^2}{\sum (x_{\text{ref}} - \alpha \cdot x_{\text{target}})^2} \text{ (dB)}$.
5. **Peak Absolute Error & Root Mean Square Error (RMSE)**.

### B. FFT Sine & Harmonic Distortion Analysis (Requested)
Specifically designed for test tones, sweeps, and multi-sine reference signals:
1. **Dominant Peak Tracking**:
   - Computes high-resolution FFT with Kaiser/Blackman-Harris window and parabolic peak interpolation.
   - Calculates frequency error $\Delta f = |f_{\text{target}} - f_{\text{ref}}| \text{ (Hz)}$.
   - Compares peak amplitude $\Delta A_{\text{dB}}$.
2. **THD+N (Total Harmonic Distortion + Noise)**:
   - Filters out the fundamental tone using a sharp notch filter or frequency-domain bin suppression.
   - Calculates ratio of residual harmonic + noise energy to fundamental energy:
     $$\text{THD+N} = 20 \log_{10} \frac{\sqrt{P_{\text{harmonics}} + P_{\text{noise}}}}{P_{\text{fundamental}}} \text{ (dB)}$$
3. **SINAD (Signal-to-Noise-and-Distortion)**:
   - $\text{SINAD} = -(\text{THD+N}) \text{ (dB)}$. Standard benchmark for analog converters.

### C. Spectral Domain & Perceptual Distances
1. **Spectral Convergence (SC)**:
   - Normalized Frobenius norm difference of STFT magnitude spectra:
     $$\text{SC} = \frac{\| |X_{\text{ref}}| - |X_{\text{target}}| \|_F}{\| |X_{\text{ref}}| \|_F}$$
2. **Log-Spectral Distance (LSD)**:
   - Average RMS distance between log-power spectrograms in dB:
     $$\text{LSD} = \frac{1}{T} \sum_{t=1}^T \sqrt{\frac{1}{K} \sum_{k=1}^K \left( 10 \log_{10} \frac{|X_{\text{ref}}(t, k)|^2}{|X_{\text{target}}(t, k)|^2} \right)^2}$$
3. **Log-Mel Filterbank Distance (LMD)** (Perceptual surrogate without Librosa):
   - Pure NumPy implementation of an auditory Mel-scale filterbank (32 bands). Measures audible coloration without heavy neural or PESQ dependencies.

### D. Dropout Detection & Silence Quantification
Analog transmission, buffer under-runs, and DAC clock glitches often produce micro-mutes or dropouts (periods where the signal suddenly drops to digital/analog silence).
- **Frame-level Analysis**: Audio is partitioned into overlapping windows (25 ms frame, 10 ms hop).
- **Dropout Criteria**: A frame is marked as a dropout if the reference signal is audibly active ($E_{\text{ref}} > -45 \text{ dBFS}$) while the target signal drops below $8\%$ of reference energy ($>11 \text{ dB}$ attenuation) or falls to ambient silence ($< -60 \text{ dBFS}$).
- **Clustered Quantification**: Contiguous dropout frames are clustered into distinct events, reporting:
  - `dropout_count`: Total number of dropout incidents.
  - `total_dropout_duration_ms`: Total accumulated mute time.
  - `max_dropout_duration_ms`: Longest continuous gap.
- **Score Penalization**: Each dropout applies a significant penalty to the Composite Similarity Score ($15 \text{ points}$ base penalty per event + duration penalty).

### E. Frequency Response Estimation $H(f)$
- Uses Welch's cross-spectral density ($P_{xy}$) and auto-spectral density ($P_{xx}$):
  $$H(f) = \frac{P_{\text{ref}, \text{target}}(f)}{P_{\text{ref}, \text{ref}}(f)}$$
- Yields magnitude response curve $|H(f)|_{\text{dB}}$ to identify analog bass roll-off or high-frequency attenuation.

---

## 5. Reference Python Implementation (Core Engine)

Below are the self-contained, tested reference implementations for the core computational engine.

```python
"""
Core computational algorithms for audio_compare.
Requires only: python standard library, numpy, scipy.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import signal
from scipy.fft import rfft, rfftfreq


# ============================================================================
# Data Structures
# ============================================================================

@dataclass
class WaveformMetrics:
    sample_rate: int
    optimal_gain: float
    gain_db: float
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


# ============================================================================
# 1. Alignment & Gain Normalization
# ============================================================================

def remove_dc_offset(audio: np.ndarray) -> np.ndarray:
    """Removes DC bias across all channels."""
    return audio - np.mean(audio, axis=-1, keepdims=True)


def find_subsample_delay(ref: np.ndarray, target: np.ndarray, max_lag_samples: int = 1000) -> float:
    """
    Computes sub-sample time delay using cross-correlation and parabolic interpolation.
    Positive delay means target is lagging behind ref.
    """
    # Use single-channel mono mix for delay calculation
    r = ref if ref.ndim == 1 else np.mean(ref, axis=0)
    t = target if target.ndim == 1 else np.mean(target, axis=0)

    n = min(len(r), len(t))
    r = r[:n]
    t = t[:n]

    # Fast FFT-based cross-correlation
    corr = signal.correlate(t, r, mode="full", method="fft")
    lags = signal.correlation_lags(len(t), len(r), mode="full")

    # Constrain search window
    valid = np.abs(lags) <= max_lag_samples
    corr_window = corr[valid]
    lags_window = lags[valid]

    peak_idx = np.argmax(corr_window)
    best_lag = lags_window[peak_idx]

    # Parabolic sub-sample interpolation around the peak
    if 0 < peak_idx < len(corr_window) - 1:
        alpha = corr_window[peak_idx - 1]
        beta = corr_window[peak_idx]
        gamma = corr_window[peak_idx + 1]
        denom = 2 * (alpha - 2 * beta + gamma)
        if abs(denom) > 1e-12:
            delta = (alpha - gamma) / denom
            return float(best_lag + delta)

    return float(best_lag)


def compute_optimal_gain(ref: np.ndarray, target: np.ndarray) -> float:
    """
    Computes optimal linear scaling factor alpha that minimizes ||ref - alpha * target||^2.
    """
    denom = np.sum(target ** 2)
    if denom < 1e-12:
        return 1.0
    numer = np.sum(ref * target)
    return float(numer / denom)


def align_signals(
    ref: np.ndarray, target: np.ndarray, sample_rate: int
) -> tuple[np.ndarray, np.ndarray, WaveformMetrics]:
    """
    Removes DC, trims both to matching length, calculates delay, optimal gain,
    and returns aligned signals with waveform metrics.
    """
    ref_dc = remove_dc_offset(ref)
    tgt_dc = remove_dc_offset(target)

    # Minimum common length
    min_len = min(ref_dc.shape[-1], tgt_dc.shape[-1])
    r = ref_dc[..., :min_len]
    t = tgt_dc[..., :min_len]

    delay_samples = find_subsample_delay(r, t)
    delay_ms = (delay_samples / sample_rate) * 1000.0

    # Integer sample alignment
    int_delay = int(round(delay_samples))
    if int_delay > 0:
        # target lags ref: shift target left
        t = t[..., int_delay:]
        r = r[..., :t.shape[-1]]
    elif int_delay < 0:
        # target leads ref: shift ref left
        shift = abs(int_delay)
        r = r[..., shift:]
        t = t[..., :r.shape[-1]]

    # Ensure equal length after shift
    min_len = min(r.shape[-1], t.shape[-1])
    r = r[..., :min_len]
    t = t[..., :min_len]

    # Optimal gain scaling
    alpha = compute_optimal_gain(r, t)
    gain_db = 20.0 * np.log10(max(abs(alpha), 1e-9))
    t_scaled = alpha * t

    # Metrics
    diff = r - t_scaled
    noise_power = np.mean(diff ** 2)
    signal_power = np.mean(r ** 2)

    snr_db = 10.0 * np.log10(max(signal_power, 1e-12) / max(noise_power, 1e-12))
    rmse = float(np.sqrt(noise_power))
    max_err = float(np.max(np.abs(diff)))

    # Correlation coefficient
    r_flat = r.flatten()
    t_flat = t_scaled.flatten()
    std_prod = np.std(r_flat) * np.std(t_flat)
    rho = float(np.cov(r_flat, t_flat)[0, 1] / max(std_prod, 1e-12))
    rho = float(np.clip(rho, -1.0, 1.0))

    metrics = WaveformMetrics(
        sample_rate=sample_rate,
        optimal_gain=round(alpha, 6),
        gain_db=round(gain_db, 3),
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
# 2. FFT Sinewave & Harmonic Distortion (THD+N / SINAD)
# ============================================================================

def compute_fft_sine_metrics(
    ref: np.ndarray, target: np.ndarray, sample_rate: int
) -> FFTSineMetrics:
    """
    Performs spectral peak tracking and THD+N calculation using Blackman-Harris windowed FFT.
    """
    r = ref if ref.ndim == 1 else np.mean(ref, axis=0)
    t = target if target.ndim == 1 else np.mean(target, axis=0)
    n = len(r)

    # Windowed FFT to minimize spectral leakage
    window = signal.windows.blackmanharris(n)
    r_fft = np.abs(rfft(r * window))
    t_fft = np.abs(rfft(t * window))
    freqs = rfftfreq(n, d=1.0 / sample_rate)

    # Dominant peak in reference
    ref_peak_bin = np.argmax(r_fft)
    tgt_peak_bin = np.argmax(t_fft)

    def _parabolic_freq(peak_bin: int, spectrum: np.ndarray) -> float:
        if 0 < peak_bin < len(spectrum) - 1:
            a, b, c = spectrum[peak_bin - 1 : peak_bin + 2]
            delta = 0.5 * (a - c) / max(a - 2 * b + c, 1e-12)
            return float(freqs[peak_bin] + delta * (freqs[1] - freqs[0]))
        return float(freqs[peak_bin])

    ref_freq = _parabolic_freq(ref_peak_bin, r_fft)
    tgt_freq = _parabolic_freq(tgt_peak_bin, t_fft)

    freq_err = abs(tgt_freq - ref_freq)
    freq_err_ppm = (freq_err / max(ref_freq, 1.0)) * 1e6

    # THD+N calculation on target spectrum:
    # Fundamental energy is integrated in +/- 3 bins around dominant peak
    peak_band = max(3, int(round(5.0 / (freqs[1] - freqs[0]))))
    f_low = max(0, tgt_peak_bin - peak_band)
    f_high = min(len(t_fft), tgt_peak_bin + peak_band + 1)

    fundamental_energy = np.sum(t_fft[f_low:f_high] ** 2)
    total_energy = np.sum(t_fft ** 2)
    distortion_energy = max(total_energy - fundamental_energy, 1e-12)

    thd_n = 10.0 * np.log10(distortion_energy / max(fundamental_energy, 1e-12))
    sinad = -thd_n

    peak_mag_db = 20.0 * np.log10(max(t_fft[tgt_peak_bin], 1e-12) / (n / 2.0))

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
# 3. Spectral Distance Metrics (SC, LSD, Mel Filterbank)
# ============================================================================

def _compute_stft_mag(audio: np.ndarray, sample_rate: int, n_fft: int = 2048, hop: int = 512):
    x = audio if audio.ndim == 1 else np.mean(audio, axis=0)
    _, _, zxx = signal.stft(x, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop)
    return np.abs(zxx) + 1e-12


def _create_mel_filterbank(sample_rate: int, n_fft: int = 2048, n_mels: int = 32) -> np.ndarray:
    """Pure NumPy calculation of a triangular Mel filterbank matrix."""
    f_min = 0.0
    f_max = sample_rate / 2.0

    mel_min = 2595.0 * np.log10(1.0 + f_min / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + f_max / 700.0)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)

    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    num_bins = n_fft // 2 + 1
    weights = np.zeros((n_mels, num_bins))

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
    ref: np.ndarray, target: np.ndarray, sample_rate: int
) -> SpectralMetrics:
    """Computes Spectral Convergence, Log-Spectral Distance (LSD), and Mel Spectral Distance."""
    stft_ref = _compute_stft_mag(ref, sample_rate)
    stft_tgt = _compute_stft_mag(target, sample_rate)

    # 1. Spectral Convergence (SC)
    diff_norm = np.linalg.norm(stft_ref - stft_tgt, ord="fro")
    ref_norm = np.linalg.norm(stft_ref, ord="fro")
    sc = float(diff_norm / max(ref_norm, 1e-12))

    # 2. Log-Spectral Distance (LSD) in dB
    log_ref = 20.0 * np.log10(stft_ref)
    log_tgt = 20.0 * np.log10(stft_tgt)
    # Average Euclidean distance across frequency bins per frame
    frame_lsd = np.sqrt(np.mean((log_ref - log_tgt) ** 2, axis=0))
    lsd_db = float(np.mean(frame_lsd))

    # 3. Log-Mel Filterbank Distance (surrogate for perceptual distortion)
    mel_bank = _create_mel_filterbank(sample_rate, n_fft=2048, n_mels=32)
    # Project linear spectra to Mel spectra: (n_mels, time)
    mel_ref = 20.0 * np.log10(np.dot(mel_bank, stft_ref) + 1e-6)
    mel_tgt = 20.0 * np.log10(np.dot(mel_bank, stft_tgt) + 1e-6)
    mel_dist_db = float(np.mean(np.sqrt(np.mean((mel_ref - mel_tgt) ** 2, axis=0))))

    return SpectralMetrics(
        spectral_convergence=round(sc, 4),
        log_spectral_distance_db=round(lsd_db, 2),
        mel_spectral_distance_db=round(mel_dist_db, 2),
    )


# ============================================================================
# 4. Transfer Function H(f) / Frequency Response Tilt
# ============================================================================

def estimate_frequency_response(
    ref: np.ndarray, target: np.ndarray, sample_rate: int, nperseg: int = 2048
) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimates empirical frequency response H(f) in dB using Welch cross-spectral density.
    Returns (frequencies_hz, magnitude_db).
    """
    r = ref if ref.ndim == 1 else np.mean(ref, axis=0)
    t = target if target.ndim == 1 else np.mean(target, axis=0)

    f, p_xx = signal.welch(r, fs=sample_rate, nperseg=nperseg)
    _, p_xy = signal.csd(r, t, fs=sample_rate, nperseg=nperseg)

    h_complex = p_xy / np.maximum(p_xx, 1e-12)
    h_mag_db = 20.0 * np.log10(np.maximum(np.abs(h_complex), 1e-6))
    return f, h_mag_db
```

---

## 6. Composite Score & Grading Logic

To provide an executive verdict alongside individual numbers, `audio_compare` can map raw metrics into a **Normalized Similarity Score (0 - 100%)**:

$$\text{Score} = 0.40 \cdot S_{\rho} + 0.35 \cdot S_{\text{SNR}} + 0.25 \cdot S_{\text{LSD}}$$

Where each sub-score is bounded in $[0, 100]$:
- **$S_{\rho} = \max(0, \rho) \cdot 100$**: Waveform coherence.
- **$S_{\text{SNR}} = \text{clip}\left(\frac{\text{SNR}_{\text{dB}}}{40.0} \cdot 100, 0, 100\right)$**: $40 \text{ dB SNR}$ gives $100\%$, $0 \text{ dB}$ gives $0\%$.
- **$S_{\text{LSD}} = \text{clip}\left(100 - \frac{\text{LSD}_{\text{dB}}}{12.0} \cdot 100, 0, 100\right)$**: Spectral envelope transparency ($0 \text{ dB LSD} \to 100\%$, $>12 \text{ dB} \to 0\%$).

### Quality Verdict Mapping
| Score Range | Audio Grade | Typical Channel State |
|---|---|---|
| **95 - 100%** | **Studio / Transparent** | Negligible analog drift, $<0.1 \text{ dB}$ frequency tilt |
| **85 - 94%** | **High Quality (Broadcast)** | Mild linear tilt or light analog saturation, $>30 \text{ dB SNR}$ |
| **70 - 84%** | **Acceptable (Telecom / Codec)** | Band-limited (G.711 / AMR), minor clipping or $20-25 \text{ dB SNR}$ |
| **< 70%** | **Degraded / Failed Sync** | Severe distortion, clock drift desync, or clipping rail cutoff |

---

## 7. Output Format Examples

### A. Terminal Table Output (`--format table`)
```text
================================================================================
AUDIO COMPARATOR REPORT: ref.wav vs rec.synced.wav
================================================================================
Sample Rate: 48,000 Hz | Channels: 2 | Samples: 144,000 (3.000 s)

[ALIGNMENT & GAIN]
  Optimal Scale Gain : 0.9982 (-0.02 dB)
  Residual Lag       : +0.002 samples (+0.0000 ms)

[WAVEFORM METRICS]
  Correlation (rho)  : 0.998421
  Signal-to-Noise    : 38.42 dB
  Signal-to-Distort  : 38.42 dB
  RMSE               : 0.001204
  Peak Abs Error     : 0.014280

[SPECTRAL & PERCEPTUAL]
  Spectral Conv.     : 0.0182
  Log-Spectral Dist. : 1.14 dB
  Mel-Frequency Dist.: 0.82 dB

[FFT SINE / THD+N ANALYSIS]
  Reference Dominant : 1000.00 Hz
  Target Dominant    : 1000.00 Hz (Error: 0.00 Hz, 0.00 ppm)
  Target Peak Level  : -6.02 dBFS
  THD+N              : -42.15 dB
  SINAD              : 42.15 dB

--------------------------------------------------------------------------------
COMPOSITE SIMILARITY SCORE: 97.4 / 100 (Studio / Transparent)
--------------------------------------------------------------------------------
```

### B. Machine-Readable JSON Output (`--format json`)
```json
{
  "reference_file": "ref.wav",
  "target_file": "rec.synced.wav",
  "sample_rate": 48000,
  "samples": 144000,
  "duration_sec": 3.0,
  "alignment": {
    "optimal_gain_linear": 0.9982,
    "optimal_gain_db": -0.02,
    "time_delay_samples": 0.002,
    "time_delay_ms": 0.0
  },
  "waveform": {
    "correlation_coefficient": 0.998421,
    "snr_db": 38.42,
    "sdr_db": 38.42,
    "rmse": 0.001204,
    "max_abs_error": 0.01428
  },
  "spectral": {
    "spectral_convergence": 0.0182,
    "log_spectral_distance_db": 1.14,
    "mel_spectral_distance_db": 0.82
  },
  "fft_sine": {
    "ref_dominant_freq_hz": 1000.0,
    "target_dominant_freq_hz": 1000.0,
    "freq_error_hz": 0.0,
    "freq_error_ppm": 0.0,
    "fundamental_level_db": -6.02,
    "thd_plus_n_db": -42.15,
    "sinad_db": 42.15
  },
  "composite_score": {
    "score": 97.4,
    "grade": "Studio / Transparent"
  }
}
```

---

## 8. Hardware & Analog Quirks Handled by Design

1. **Volume Knob / Calibration Differences**:
   - Computing SNR directly without $\alpha$ yields disastrously low scores if analog output volume was at -1 dB. The least-squares $\alpha$ isolates true signal deformation from volume settings.
2. **Sub-sample Delay**:
   - Phase shifts in DAC reconstruction filters cause the waveform peak to shift by a fraction of a sample. Parabolic cross-correlation alignment prevents artificial SNR drops on high-frequency content.
3. **Codec / Analogue Frequency Cut-offs**:
   - Log-Mel Spectral Distance (LMD) measures how the spectral envelope is preserved across human hearing bands, making it robust against high-frequency roll-off (e.g. analog anti-aliasing filters above 18 kHz).
4. **THD vs Wideband Noise Distinction**:
   - Combining SNR (which penalizes both noise and distortion) with FFT Peak Tracking + THD+N allows pinpointing whether degradation is due to clipping/saturation or an elevated thermal noise floor.
