#!/usr/bin/env python3
"""
audio_marker.py - audio marking and synchronization for an analog signal path.

The tool covers two tasks:

  1. --add-markers
     Wraps a WAV file with audio markers built from five prime frequencies:
     one sequence at the beginning of the recording and its inversion at the
     end. Short fades are applied between the markers and the content
     (click-free), and silence can be added around the markers
     (--pre-mute-time / --post-mute-time).

  2. --trim-markers
     Locates the markers in a recording that went through an analog path
     (ADC/DAC, codecs, noise, clock drift), cuts them out and returns the clean
     content. To compensate for clock drift pass the original file (--original):
     its exact sample count/duration is read without analyzing the content, and
     --correct-drift stretches the result exactly to the original length.

Marker design (see ADVICES.md):

  * five prime, mutually non-multiple frequencies in the 600-2800 Hz speech
    band almost eliminate false positives on music and hum;
  * the energy of narrow-band tones survives a +/-0.5% clock drift and
    low-bitrate speech codecs, unlike M-sequences, which fall apart under such
    drift;
  * a non-monotonic sequence at the start and its inversion at the end rule out
    confusing the beginning and the end of the recording;
  * detection runs on energy envelopes in five bands (a filter bank) rather than
    on cross-correlation with a reference, so it is insensitive to phase shifts
    and survives frequency drift.

The tool is cross-platform; SoX (sox) is only needed for --correct-drift and is
looked up in PATH (on Linux an installed sox is enough).

Note: 24-bit WAV is rejected on purpose (see the comment near _SUPPORTED_BITS);
16- and 32-bit PCM plus float are supported.

Examples:

  python audio_marker.py ref.wav --add-markers --pre-mute-time 1 --post-mute-time 1
  python audio_marker.py record.wav --trim-markers --original ref.wav --correct-drift
  python audio_marker.py record.wav --trim-markers --assumed-file-duration 42.5
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import wave
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, hilbert, sosfiltfilt

# ---------------------------------------------------------------------------
# Marker parameters
# ---------------------------------------------------------------------------

# Five prime (mutually non-multiple) frequencies in the codec-safe 600-2800 Hz band.
MARKER_FREQS: tuple[int, ...] = (809, 997, 1201, 1399, 1597)
# Non-monotonic start sequence and its exact inversion for the stop marker.
# Reversed, it unambiguously marks the end of the recording.
START_SEQUENCE: tuple[int, ...] = (2, 0, 4, 1, 3)
STOP_SEQUENCE: tuple[int, ...] = tuple(reversed(START_SEQUENCE))

# 120 ms is exactly representable as an integer number of samples at every
# standard sample rate (8000...192000 Hz), so quantization accumulates no error.
TONE_DURATION_SEC: float = 0.12
FADE_SEC: float = 0.005           # Tukey window on each tone (anti-click)
JUNCTION_FADE_SEC: float = 0.005  # content fade at the marker junction
DEFAULT_LEVEL_DB: float = -6.0    # default marker level

# Detection parameters.
DEFAULT_CONFIDENCE: float = 0.5        # confidence threshold (0..1)
DEFAULT_FREQ_TOLERANCE: float = 0.02   # relative half-width of the filter band
DEFAULT_STRETCH: float = 0.02          # drift search range inside the marker (+/-2%)
DEFAULT_SEARCH_TOLERANCE: float = 0.05 # stop-marker search window around the expected position
DEFAULT_START_SEARCH_LIMIT: float = 30.0  # seconds; beyond that, fall back to the whole file
STRETCH_RESOLUTION: float = 0.001      # drift grid step (0.1%)

# Sample rates the marker must stay sample-exact at. TONE_DURATION_SEC is a
# multiple of 1/25 s and every rate below is divisible by 25, so the tone length
# is always an integer number of samples (see validate_tone_duration).
SAMPLE_RATES: tuple[int, ...] = (
    8000, 11025, 16000, 22050, 32000, 44100, 48000, 88200, 96000, 176400, 192000
)

# Supported PCM bit depths. 24-bit is deliberately rejected: scipy.io.wavfile
# reads 24-bit PCM as int32 (left-shifted by 8, i.e. scaled into the 32-bit
# range) but cannot WRITE 24-bit - writing an int32 array produces a 32-bit
# file. A read/modify/write round-trip would therefore silently change the
# container from 24- to 32-bit, so we refuse it explicitly instead (see
# _validate_wav).
#
# To add 24-bit support later, pick one of:
#   1) No new dependency: read via the stdlib `wave` module (it supports 24-bit
#      natively, sampwidth == 3) or scipy + `>> 8`, and write 24-bit manually by
#      packing each sample into 3 little-endian bytes (wave.setsampwidth(3), or a
#      small custom writer).
#   2) New dependency: use `soundfile` (libsndfile), which reads and writes
#      24-bit (and float) natively, so _to_float/_from_float can map the dtype
#      directly.
_SUPPORTED_BITS = (8, 16, 32)


def validate_tone_duration(
    tone_duration_sec: float = TONE_DURATION_SEC,
    sample_rates: tuple[int, ...] = SAMPLE_RATES,
) -> None:
    """
    Asserts that the tone duration is an exact integer number of samples at every
    standard sample rate, so marker boundaries never accumulate a fractional-sample
    error. Raises RuntimeError if TONE_DURATION_SEC drifts away from a
    representable value (guards against accidental edits).
    """
    for sample_rate in sample_rates:
        samples = tone_duration_sec * sample_rate
        if abs(samples - round(samples)) > 1e-6:
            raise RuntimeError(
                f"TONE_DURATION_SEC={tone_duration_sec} is not an integer number of "
                f"samples at {sample_rate} Hz ({samples}); use a multiple of 1/25 s "
                "(for example 0.08 or 0.12)."
            )


# Fail fast: a non-representable tone duration would break sample-exact boundaries.
validate_tone_duration()


@dataclass
class TrimReport:
    """Result of --trim-markers."""

    sample_rate: int
    channels: int
    start_confidence: float
    stop_confidence: float
    content_beg_sample: int
    content_end_sample: int
    content_beg_sec: float
    content_end_sec: float
    content_duration_sec: float
    reference_duration_sec: float | None
    original_path: str | None
    speedup_factor: float | None
    drift_ppm: float | None
    content_path: str
    corrected_path: str | None


# ---------------------------------------------------------------------------
# WAV reading / writing
# ---------------------------------------------------------------------------

def _validate_wav(path: Path) -> None:
    """Parses the RIFF/WAVE header and rejects unreadable formats."""
    with open(path, "rb") as f:
        header = f.read(12)
        if len(header) < 12 or header[0:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise ValueError(f"Invalid WAV file: {path}")
        while True:
            chunk = f.read(8)
            if len(chunk) < 8:
                raise ValueError(f"fmt chunk not found in file {path}")
            chunk_id, chunk_size = struct.unpack("<4sI", chunk)
            if chunk_id == b"fmt ":
                fmt = f.read(chunk_size)
                audio_format, _ch, _sr, _br, _ba, bits = struct.unpack("<HHIIHH", fmt[:16])
                if audio_format == 0xFFFE and chunk_size >= 26:  # WAVE_FORMAT_EXTENSIBLE
                    audio_format = struct.unpack("<H", fmt[24:26])[0]
                if bits == 24:
                    raise ValueError(
                        f"24-bit WAV is not supported ({path.name}); "
                        "re-save the file as 16 or 32 bit."
                    )
                if bits not in _SUPPORTED_BITS:
                    raise ValueError(f"Unsupported bit depth: {bits}-bit")
                return
            f.seek(chunk_size + (chunk_size % 2), 1)


def _read_raw(path: Path) -> tuple[int, np.ndarray]:
    _validate_wav(path)
    sample_rate, data = wavfile.read(str(path))
    return int(sample_rate), data


def _wav_length(path: Path) -> tuple[int, int]:
    """Quickly reads (sample rate, sample count) from the header without loading data."""
    try:
        with wave.open(str(path), "rb") as w:
            return int(w.getframerate()), int(w.getnframes())
    except Exception:
        sample_rate, data = wavfile.read(str(path))
        return int(sample_rate), int(data.shape[0])


def _to_float(data: np.ndarray) -> np.ndarray:
    """Converts an integer/float array to shape (channels, samples) in [-1, 1]."""
    if data.dtype == np.uint8:
        norm = (data.astype(np.float64) - 127.5) / 127.5
    elif data.dtype == np.int16:
        norm = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        norm = data.astype(np.float64) / 2147483648.0
    elif data.dtype in (np.float32, np.float64):
        norm = data.astype(np.float64)
    else:
        raise ValueError(f"Unsupported WAV data type: {data.dtype}")
    if norm.ndim == 1:
        return norm[np.newaxis, :]
    return norm.T


def _from_float(signal: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Converts a normalized float [-1, 1] back to the original dtype."""
    clipped = np.clip(signal, -1.0, 1.0)
    if dtype == np.uint8:
        return np.round((clipped + 1.0) * 127.5).astype(np.uint8)
    if dtype == np.int16:
        return np.round(clipped * 32767.0).astype(np.int16)
    if dtype == np.int32:
        return np.round(clipped * 2147483647.0).astype(np.int32)
    if dtype == np.float32:
        return clipped.astype(np.float32)
    if dtype == np.float64:
        return clipped.astype(np.float64)
    raise ValueError(f"Unsupported WAV data type: {dtype}")


def _default_output(input_path: Path, tag: str) -> Path:
    return input_path.with_name(f"{input_path.stem}.{tag}{input_path.suffix}")


def _fade_edges(data: np.ndarray, sample_rate: int, dtype: np.dtype, fade_sec: float) -> np.ndarray:
    """Cosine fade in/out at the content edges (data of shape (samples, channels))."""
    fade_len = int(round(fade_sec * sample_rate))
    n = data.shape[0]
    if fade_len <= 0 or n < 2 * fade_len:
        return data
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_len) / fade_len))
    out = data.copy()
    out[:fade_len] = _from_float(_to_float(out[:fade_len]) * ramp, dtype).T
    out[n - fade_len:] = _from_float(_to_float(out[n - fade_len:]) * ramp[::-1], dtype).T
    return out


# ---------------------------------------------------------------------------
# Marker generation
# ---------------------------------------------------------------------------

def _tukey(n: int, fade: int) -> np.ndarray:
    """Tukey window: a flat top with cosine edges of length `fade`."""
    n = int(n)
    if n <= 1:
        return np.ones(max(n, 0))
    window = np.ones(n)
    f = int(min(fade, n // 2))
    if f > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(f) / f))
        window[:f] = ramp
        window[-f:] = ramp[::-1]
    return window


def _tone(freq: float, duration_sec: float, sample_rate: int, amplitude: float) -> np.ndarray:
    n = int(round(duration_sec * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    envelope = _tukey(n, int(round(FADE_SEC * sample_rate)))
    return amplitude * envelope * np.sin(2.0 * np.pi * freq * t)


def _marker_waveform(sequence: tuple[int, ...], sample_rate: int, amplitude: float) -> np.ndarray:
    return np.concatenate(
        [_tone(MARKER_FREQS[i], TONE_DURATION_SEC, sample_rate, amplitude) for i in sequence]
    )


def add_markers(
    input_wav: str | Path,
    output_wav: str | Path | None = None,
    level_db: float = DEFAULT_LEVEL_DB,
    pre_mute_sec: float = 0.0,
    post_mute_sec: float = 0.0,
    junction_fade_sec: float = JUNCTION_FADE_SEC,
) -> Path:
    """
    Wraps the content with markers.

    Result layout: [pre-mute] + start-marker + content + stop-marker + [post-mute].
    At the "marker <-> content" junctions the content gets a short fade in/out,
    and the tones themselves already carry a Tukey window, so there are no clicks.
    """
    in_path = Path(input_wav)
    sample_rate, raw = _read_raw(in_path)
    was_mono = raw.ndim == 1
    data = raw[:, np.newaxis] if was_mono else raw
    dtype = data.dtype
    n_channels = data.shape[1]

    out_path = Path(output_wav) if output_wav is not None else _default_output(in_path, "marked")
    amplitude = 10.0 ** (level_db / 20.0)

    content = _fade_edges(data, sample_rate, dtype, junction_fade_sec)

    start = _from_float(_marker_waveform(START_SEQUENCE, sample_rate, amplitude), dtype)[:, np.newaxis]
    stop = _from_float(_marker_waveform(STOP_SEQUENCE, sample_rate, amplitude), dtype)[:, np.newaxis]
    if n_channels > 1:
        start = np.repeat(start, n_channels, axis=1)
        stop = np.repeat(stop, n_channels, axis=1)

    parts = []
    if pre_mute_sec > 0:
        parts.append(np.zeros((int(round(pre_mute_sec * sample_rate)), n_channels), dtype=dtype))
    parts.extend([start, content, stop])
    if post_mute_sec > 0:
        parts.append(np.zeros((int(round(post_mute_sec * sample_rate)), n_channels), dtype=dtype))

    result = np.concatenate(parts, axis=0)
    if was_mono:
        result = result[:, 0]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out_path), sample_rate, result)
    return out_path


# ---------------------------------------------------------------------------
# Marker detection
# ---------------------------------------------------------------------------

def _bandpass_envelope(sig: np.ndarray, low_hz: float, high_hz: float, sample_rate: int, order: int = 3) -> np.ndarray:
    """Envelope of the signal in the band [low_hz, high_hz] with edge protection."""
    nyquist = 0.5 * sample_rate
    low = max(low_hz / nyquist, 1e-4)
    high = min(high_hz / nyquist, 0.999)
    if high <= low:
        high = min(low + 1e-3, 0.999)
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    pad = min(int(round(0.05 * sample_rate)), max(len(sig) - 1, 1))
    filtered = sosfiltfilt(sos, np.pad(sig, (pad, pad), mode="edge"))
    return np.abs(hilbert(filtered))[pad : pad + len(sig)]


def _moving_average(arr: np.ndarray, win: int) -> np.ndarray:
    win = int(win)
    csum = np.concatenate(([0.0], np.cumsum(arr, dtype=np.float64)))
    return (csum[win:] - csum[:-win]) / win


def _combined_band_envelope(channels: np.ndarray, low_hz: float, high_hz: float, sample_rate: int) -> np.ndarray:
    """
    Sum of the band envelopes across all channels.

    Band-pass filtering is linear and is done per channel, and it is the
    envelopes that are summed; the result is therefore insensitive to a
    polarity/phase inversion of individual channels (unlike summing signals).
    """
    env: np.ndarray | None = None
    for channel in channels:
        part = _bandpass_envelope(channel, low_hz, high_hz, sample_rate)
        env = part if env is None else env + part
    return env if env is not None else np.zeros(0)


def _ratio_envelopes(channels: np.ndarray, sample_rate: int, freq_tol: float) -> dict[int, np.ndarray]:
    """Normalized energy envelopes in the five bands (robust to level and noise)."""
    win = int(round(TONE_DURATION_SEC * sample_rate))
    envelopes: dict[int, np.ndarray] = {}
    for freq in MARKER_FREQS:
        bandwidth = max(freq * freq_tol, 20.0)
        envelopes[freq] = _combined_band_envelope(channels, freq - bandwidth, freq + bandwidth, sample_rate)
    total = np.sqrt(sum(env * env for env in envelopes.values())) + 1e-12
    return {freq: _moving_average(env / total, win) for freq, env in envelopes.items()}


def _stretch_grid(stretch: float) -> np.ndarray:
    stretch = float(stretch)
    if stretch <= 0:
        return np.array([1.0])
    steps = max(3, min(int(round(2.0 * stretch / STRETCH_RESOLUTION)) + 1, 401))
    return np.linspace(1.0 - stretch, 1.0 + stretch, steps)


def _locate_sequence(
    channels: np.ndarray,
    sample_rate: int,
    sequence: tuple[int, ...],
    freq_tol: float,
    start_lo: int,
    start_hi: int,
    stretch: float,
) -> tuple[float, int, float]:
    """
    Finds the start position of a tone sequence.

    Returns (confidence, start_position, tone_duration_scale). The scale accounts
    for clock drift: the position of the k-th tone is k * tone_len * scale.
    """
    ratios = _ratio_envelopes(channels, sample_rate, freq_tol)
    tone_len = int(round(TONE_DURATION_SEC * sample_rate))
    m = len(sequence)
    nvalid = min(len(r) for r in ratios.values())

    best_conf, best_pos, best_scale = -1.0, max(int(start_lo), 0), 1.0
    for scale in _stretch_grid(stretch):
        shifts = [int(round(k * tone_len * scale)) for k in range(m)]
        hi = min(int(start_hi), nvalid - 1 - shifts[-1])
        lo = max(int(start_lo), 0)
        if hi < lo:
            continue
        acc = np.zeros(hi - lo + 1, dtype=np.float64)
        for k, idx in enumerate(sequence):
            band = ratios[MARKER_FREQS[idx]]
            acc += band[lo + shifts[k] : hi + shifts[k] + 1]
        acc /= m
        j = int(np.argmax(acc))
        if acc[j] > best_conf:
            best_conf, best_pos, best_scale = float(acc[j]), lo + j, float(scale)
    return best_conf, best_pos, best_scale


def _edge_compensation(sample_rate: int) -> int:
    """Half of the Tukey edge: the tone level crosses 50% at its midpoint."""
    return int(round(FADE_SEC * sample_rate / 2.0))


def _refine_leading(channels: np.ndarray, sample_rate: int, freq: float, approx: int, tone_len: int) -> int | None:
    """
    Refines the leading edge of a tone (before it is silence/content, after it is the tone).

    Returns the tone start position, or None if the level contrast is too low.
    """
    length = channels.shape[1]
    reg_beg = max(0, approx - int(round(tone_len)))
    reg_end = min(length, approx + int(round(tone_len)))
    if reg_end - reg_beg < 16:
        return None
    env = _combined_band_envelope(channels[:, reg_beg:reg_end], freq - 250.0, freq + 250.0, sample_rate)
    cp = approx - reg_beg

    b0 = max(0, cp + int(round(0.2 * tone_len)))
    b1 = min(len(env), cp + int(round(0.7 * tone_len)))
    n0 = max(0, cp - int(round(0.7 * tone_len)))
    n1 = max(0, cp - int(round(0.2 * tone_len)))
    if b1 - b0 < 8 or n1 - n0 < 8:
        return None
    level = float(np.median(env[b0:b1]))
    noise = float(np.median(env[n0:n1]))
    if level < 2.0 * noise + 1e-9:
        return None

    threshold = noise + 0.5 * (level - noise)
    w0 = max(0, cp - int(round(0.4 * tone_len)))
    w1 = min(len(env), cp + int(round(0.4 * tone_len)))
    above = np.flatnonzero(env[w0:w1] >= threshold)
    if not above.size:
        return None
    refined = reg_beg + w0 + int(above[0]) - _edge_compensation(sample_rate)
    return int(max(0, min(refined, length)))


def _refine_trailing(channels: np.ndarray, sample_rate: int, freq: float, approx: int, tone_len: int) -> int | None:
    """
    Refines the trailing edge of a tone (before it is the tone, after it is silence/content).

    Returns the tone end position, or None if the level contrast is too low.
    """
    length = channels.shape[1]
    reg_beg = max(0, approx - int(round(tone_len)))
    reg_end = min(length, approx + int(round(tone_len)))
    if reg_end - reg_beg < 16:
        return None
    env = _combined_band_envelope(channels[:, reg_beg:reg_end], freq - 250.0, freq + 250.0, sample_rate)
    cp = approx - reg_beg

    b0 = max(0, cp - int(round(0.7 * tone_len)))
    b1 = max(0, cp - int(round(0.2 * tone_len)))
    n0 = min(len(env), cp + int(round(0.2 * tone_len)))
    n1 = min(len(env), cp + int(round(0.7 * tone_len)))
    if b1 - b0 < 8 or n1 - n0 < 8:
        return None
    level = float(np.median(env[b0:b1]))
    noise = float(np.median(env[n0:n1]))
    if level < 2.0 * noise + 1e-9:
        return None

    threshold = noise + 0.5 * (level - noise)
    w0 = max(0, cp - int(round(0.4 * tone_len)))
    w1 = min(len(env), cp + int(round(0.4 * tone_len)))
    above = np.flatnonzero(env[w0:w1] >= threshold)
    if not above.size:
        return None
    refined = reg_beg + w0 + int(above[-1]) + 1 + _edge_compensation(sample_rate)
    return int(max(0, min(refined, length)))


def _resolve_boundary(inner: int | None, outer: int, marker_len: int) -> int:
    """
    Content boundary: the inner edge if it agrees with the outer one.

    The inner edge is the actual "marker <-> content" boundary, so with enough
    contrast it is more accurate than the outer edge plus the computed marker
    length (which carries the drift-estimate error).
    """
    expected = outer + marker_len
    if inner is not None and abs(inner - expected) <= 0.15 * abs(marker_len):
        return inner
    return expected


def trim_markers(
    input_wav: str | Path,
    output_wav: str | Path | None = None,
    original_wav: str | Path | None = None,
    assumed_duration: float | None = None,
    confidence: float = DEFAULT_CONFIDENCE,
    freq_tol: float = DEFAULT_FREQ_TOLERANCE,
    stretch: float = DEFAULT_STRETCH,
    search_tolerance: float = DEFAULT_SEARCH_TOLERANCE,
    correct_drift: bool = False,
    start_search_limit: float | None = DEFAULT_START_SEARCH_LIMIT,
) -> TrimReport:
    """
    Locates the markers, cuts out the content and optionally compensates clock drift.

    original_wav is the source file before the analog path: its exact sample count
    and duration are read (without analyzing the content); they serve both as a
    hint for the stop-marker search and as the target for --correct-drift.
    """
    if correct_drift and not (original_wav or assumed_duration):
        raise ValueError("--correct-drift requires --original or --assumed-file-duration.")

    in_path = Path(input_wav)
    sample_rate, raw = _read_raw(in_path)
    was_mono = raw.ndim == 1
    data = raw[:, np.newaxis] if was_mono else raw
    n_samples = data.shape[0]
    n_channels = data.shape[1]
    channels = _to_float(data)

    # Convert to the recording's frame grid once, rounding only at the end.
    assumed_frames = None
    if assumed_duration is not None:
        if not np.isfinite(assumed_duration) or assumed_duration <= 0:
            raise ValueError("--assumed-file-duration must be finite and positive.")
        assumed_frames = round(Fraction(str(assumed_duration)) * sample_rate)
        if assumed_frames < 1:
            raise ValueError("--assumed-file-duration must round to at least one sample.")

    target_frames = assumed_frames
    reference = assumed_duration
    original_path: Path | None = None
    if original_wav is not None:
        original_path = Path(original_wav)
        orig_sr, orig_n = _wav_length(original_path)
        if orig_sr <= 0 or orig_n <= 0:
            raise ValueError("Original WAV must have a positive sample rate and frame count.")
        target_frames = round(Fraction(orig_n * sample_rate, orig_sr))
        if target_frames < 1:
            raise ValueError("Original WAV is too short at the recording sample rate.")
        reference = orig_n / orig_sr
        if orig_sr != sample_rate:
            print(
                f"Warning: original sample rate {orig_sr} Hz differs from the recording "
                f"{sample_rate} Hz; length compensation may be inaccurate.",
                file=sys.stderr,
            )

    # An explicit search hint does not override the original's correction target.
    expected_frames = assumed_frames if assumed_frames is not None else target_frames

    tone_len = int(round(TONE_DURATION_SEC * sample_rate))
    m = len(START_SEQUENCE)
    nominal_marker = m * tone_len
    if n_samples < 2 * nominal_marker:
        raise ValueError("File is too short to search for markers.")

    # --- start marker: search near the beginning, otherwise over the whole file
    limit = n_samples if start_search_limit is None else min(n_samples, int(round(start_search_limit * sample_rate)))
    limit = max(limit, nominal_marker + 1)
    s_conf, s_pos, s_scale = _locate_sequence(channels[:, :limit], sample_rate, START_SEQUENCE, freq_tol, 0, limit, stretch)
    if s_conf < confidence and limit < n_samples:
        s_conf, s_pos, s_scale = _locate_sequence(channels, sample_rate, START_SEQUENCE, freq_tol, 0, n_samples, stretch)
    if s_conf < confidence:
        raise ValueError(
            f"Start marker not found (confidence={s_conf:.3f} < {confidence}); "
            "check that the file contains markers."
        )

    tone_len_start = int(round(tone_len * s_scale))
    marker_len_start = round(nominal_marker * s_scale)
    start_outer = _refine_leading(channels, sample_rate, MARKER_FREQS[START_SEQUENCE[0]], s_pos, tone_len_start)
    start_inner = _refine_trailing(
        channels, sample_rate, MARKER_FREQS[START_SEQUENCE[-1]], s_pos + marker_len_start, tone_len_start
    )
    outer_beg = start_outer if start_outer is not None else s_pos
    content_beg = _resolve_boundary(start_inner, outer_beg, marker_len_start)

    # --- stop marker: window around the expected position (if the duration is known)
    if expected_frames is not None:
        expected = content_beg + expected_frames
        margin = max(sample_rate, round(expected_frames * search_tolerance))
        win_lo = max(content_beg, expected - margin)
        win_hi = min(n_samples, expected + margin)
    else:
        win_lo = content_beg
        win_hi = n_samples

    guard = int(round(0.05 * sample_rate))
    slice_beg = max(0, win_lo - guard)
    slice_end = min(n_samples, win_hi + nominal_marker + int(round(0.1 * sample_rate)))
    if slice_end - slice_beg < nominal_marker + 8:
        slice_end = min(n_samples, slice_beg + nominal_marker + int(round(0.2 * sample_rate)))
    stop_slice = channels[:, slice_beg:slice_end]

    lo_local = max(0, win_lo - slice_beg)
    hi_local = max(lo_local + 1, min(stop_slice.shape[1], win_hi - slice_beg))
    e_conf, e_pos_local, e_scale = _locate_sequence(
        stop_slice, sample_rate, STOP_SEQUENCE, freq_tol, lo_local, hi_local, stretch
    )
    if e_conf < confidence:
        hint = "in the expected window" if expected_frames is not None else "in the file"
        raise ValueError(
            f"Stop marker not found {hint} (confidence={e_conf:.3f} < {confidence}); "
            "increase --search-tolerance or check --original / --assumed-file-duration."
        )

    e_pos = slice_beg + e_pos_local
    tone_len_stop = int(round(tone_len * e_scale))
    marker_len_stop = round(nominal_marker * e_scale)
    stop_outer = _refine_trailing(
        channels, sample_rate, MARKER_FREQS[STOP_SEQUENCE[-1]], e_pos + marker_len_stop, tone_len_stop
    )
    stop_inner = _refine_leading(channels, sample_rate, MARKER_FREQS[STOP_SEQUENCE[0]], e_pos, tone_len_stop)
    outer_end = stop_outer if stop_outer is not None else e_pos + marker_len_stop
    content_end = _resolve_boundary(stop_inner, outer_end, -marker_len_stop)

    if content_end <= content_beg:
        raise ValueError(f"Invalid content boundaries: beg={content_beg}, end={content_end}.")

    content = data[content_beg:content_end]
    measured_frames = content.shape[0]
    measured = measured_frames / sample_rate
    speedup = drift_ppm = None
    if target_frames is not None:
        speedup = measured_frames / target_frames
        drift_ppm = (measured_frames - target_frames) * 1_000_000 / target_frames

    out_path = Path(output_wav) if output_wav is not None else _default_output(in_path, "content")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out_path), sample_rate, content[:, 0] if was_mono else content)

    corrected_path: Path | None = None
    if correct_drift and speedup is not None:
        corrected_path = out_path.with_name(f"{out_path.stem}.synced{out_path.suffix}")
        _sox_speed(out_path, corrected_path, speedup)

    return TrimReport(
        sample_rate=sample_rate,
        channels=n_channels,
        start_confidence=round(s_conf, 4),
        stop_confidence=round(e_conf, 4),
        content_beg_sample=int(content_beg),
        content_end_sample=int(content_end),
        content_beg_sec=round(content_beg / sample_rate, 6),
        content_end_sec=round(content_end / sample_rate, 6),
        content_duration_sec=round(measured, 6),
        reference_duration_sec=round(reference, 6) if reference is not None else None,
        original_path=str(original_path) if original_path is not None else None,
        speedup_factor=round(speedup, 8) if speedup is not None else None,
        drift_ppm=round(drift_ppm, 2) if drift_ppm is not None else None,
        content_path=str(out_path),
        corrected_path=str(corrected_path) if corrected_path is not None else None,
    )


# ---------------------------------------------------------------------------
# SoX: clock-drift compensation
# ---------------------------------------------------------------------------

def _find_sox() -> str:
    """Finds sox in PATH, then in typical install locations (Windows/Linux/macOS)."""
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
    raise RuntimeError(
        "SoX (sox) not found. Install it or add it to PATH -"
        " it is only needed for --correct-drift."
    )


def _sox_speed(input_wav: Path, output_wav: Path, factor: float) -> None:
    sox = _find_sox()
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sox, str(input_wav), str(output_wav), "speed", repr(factor)],
        check=True,
        capture_output=True,
        text=True,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio_marker.py",
        description="Audio marking and synchronization for an analog signal path.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python audio_marker.py ref.wav --add-markers --pre-mute-time 1 --post-mute-time 1\n"
            "  python audio_marker.py record.wav --trim-markers --original ref.wav --correct-drift\n"
            "  python audio_marker.py record.wav --trim-markers --assumed-file-duration 42.5\n"
        ),
    )
    parser.add_argument("filepath", type=Path, help="input WAV file")

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--add-markers", action="store_true", help="wrap the content with markers")
    mode.add_argument("--trim-markers", action="store_true", help="cut the markers out and return the content")

    parser.add_argument("-o", "--output", type=Path, default=None, help="path for the main result")
    parser.add_argument("--level-db", type=float, default=DEFAULT_LEVEL_DB, help="marker level, dBFS (--add-markers)")
    parser.add_argument(
        "--pre-mute-time", type=float, default=0.0, metavar="SEC",
        help="silence before the start marker, seconds (--add-markers)",
    )
    parser.add_argument(
        "--post-mute-time", type=float, default=0.0, metavar="SEC",
        help="silence after the stop marker, seconds (--add-markers)",
    )
    parser.add_argument(
        "--original", type=Path, default=None, metavar="PATH",
        help="source file before the analog path; gives the exact length for compensation (--trim-markers)",
    )
    parser.add_argument(
        "--assumed-file-duration", type=float, default=None, metavar="SEC",
        help="expected content duration, seconds; speeds up the stop-marker search (--trim-markers)",
    )
    parser.add_argument(
        "--search-tolerance", type=float, default=DEFAULT_SEARCH_TOLERANCE,
        help="relative tolerance of the stop-marker search window around the expected position (default 0.05)",
    )
    parser.add_argument("--correct-drift", action="store_true", help="compensate clock drift via SoX (SoX required)")
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE, help="detector confidence threshold (0..1)")
    parser.add_argument("--freq-tolerance", type=float, default=DEFAULT_FREQ_TOLERANCE, help="relative half-width of the filter band")
    parser.add_argument("--stretch", type=float, default=DEFAULT_STRETCH, help="drift search range inside the marker, e.g. 0.02 = +/-2%%")
    parser.add_argument(
        "--start-search-limit", type=float, default=DEFAULT_START_SEARCH_LIMIT,
        help="how many seconds from the start to search for the start marker (default 30)",
    )
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    args = _build_parser().parse_args(argv)

    if not args.filepath.exists():
        print(f"File not found: {args.filepath}", file=sys.stderr)
        return 1

    try:
        if args.add_markers:
            out = add_markers(
                args.filepath,
                args.output,
                level_db=args.level_db,
                pre_mute_sec=args.pre_mute_time,
                post_mute_sec=args.post_mute_time,
            )
            if args.json:
                print(json.dumps({"mode": "add-markers", "output": str(out)}, ensure_ascii=False, indent=2))
            else:
                print(f"Markers added: {out}")
            return 0

        report = trim_markers(
            args.filepath,
            output_wav=args.output,
            original_wav=args.original,
            assumed_duration=args.assumed_file_duration,
            confidence=args.confidence,
            freq_tol=args.freq_tolerance,
            stretch=args.stretch,
            search_tolerance=args.search_tolerance,
            correct_drift=args.correct_drift,
            start_search_limit=args.start_search_limit,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
    else:
        print(f"Content cut out: {report.content_path}")
        print(
            f"  boundaries: {report.content_beg_sec:.6f} ... {report.content_end_sec:.6f} s "
            f"(duration {report.content_duration_sec:.6f} s)"
        )
        print(f"  confidence: start {report.start_confidence:.3f}, stop {report.stop_confidence:.3f}")
        if report.speedup_factor is not None:
            print(
                f"  clock drift: {report.drift_ppm:+.1f} ppm "
                f"(speedup {report.speedup_factor:.6f} against reference {report.reference_duration_sec} s)"
            )
        if report.corrected_path:
            print(f"  synchronized: {report.corrected_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
