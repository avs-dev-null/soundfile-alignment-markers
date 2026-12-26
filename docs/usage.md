# Usage

The project ships two command-line tools:

| Tool | Module | Console script | Purpose |
|------|--------|----------------|---------|
| Markers | `audio_marker.py` | `audio-marker` | Add / trim drift-resilient markers around WAV content |
| Comparator | `audio_compare.py` | `audio-compare` | Objective audio-quality comparison of two WAV files |

Examples below call the modules with `python <module>`; the installed console
scripts (`audio-marker`, `audio-compare`) accept exactly the same arguments.

## audio_marker

### Add markers

Wrap a reference file with a start and a stop marker:

```
python audio_marker.py ref.wav --add-markers -o ref.marked.wav
```

Add silence around the markers (e.g. to give a player/recorder lead-in and
lead-out) and use a quieter marker level:

```
python audio_marker.py ref.wav --add-markers -o ref.marked.wav \
    --pre-mute-time 1.0 --post-mute-time 1.0 --level-db -12
```

### Trim markers back out

After the file has gone through an analog/loopback path, cut the markers out and
return the clean content:

```
python audio_marker.py recorded.wav --trim-markers -o recorded.content.wav
```

Compensate clock drift against the original file — restores the exact sample
count by resampling via SoX (`--correct-drift` requires SoX):

```
python audio_marker.py recorded.wav --trim-markers --original ref.wav --correct-drift \
    -o recorded.content.wav
```

Without a reference, supply the expected content duration instead:

```
python audio_marker.py recorded.wav --trim-markers --assumed-file-duration 42.5
```

Emit a machine-readable report (boundaries, confidence, drift, output paths):

```
python audio_marker.py recorded.wav --trim-markers --original ref.wav --correct-drift --json
```

### Exit codes

| Code | Meaning |
|------|---------|
| 0 | success |
| 1 | input file not found |
| 2 | processing error (24-bit input, markers not found, SoX missing, …) |

## audio_compare

Print the comparison report table:

```
python audio_compare.py --ref ref.wav --target recorded.content.synced.wav
```

Save a machine-readable JSON report:

```
python audio_compare.py --ref ref.wav --target out.wav --format json -o report.json
```

Add FFT sine / THD+N tracking and the empirical frequency-response curve:

```
python audio_compare.py --ref ref.wav --target out.wav --fft-sine --freq-response
```

Fail the command when the match is too poor (gating in scripts/CI):

```
python audio_compare.py --ref ref.wav --target out.wav --min-score 75.0
```

Compare raw, without sub-sample lag / gain pre-alignment:

```
python audio_compare.py --ref ref.wav --target out.wav --no-auto-align
```

### Exit codes

| Code | Meaning |
|------|---------|
| 0 | success (and, with `--min-score`, the score met the threshold) |
| 1 | composite score below `--min-score` |
| 2 | comparison error |

## Where it applies

### QA of audio hardware

- **Analog loopback / signal-path verification.** Play `ref.marked.wav` through
  the device under test (DAC → cable → ADC), record it, then run
  `--trim-markers --original ref.wav --correct-drift` to recover the content and
  `audio_compare` to score waveform fidelity.
- **Clock-drift measurement.** Player and recorder run on separate clocks; the
  drift-resilient markers survive the mismatch and `--correct-drift` reports the
  drift in ppm — an indirect measure of the device's clock accuracy.
- **Codec / low-bitrate transmission.** The narrow-band tone markers are designed
  to survive lossy codecs, so recovering them proves the pipeline preserved
  timing through the codec.
- **Level / gain calibration.** `audio_compare` isolates the optimal linear gain
  (`optimal_gain_db`), separating a volume-knob difference from real distortion.
- **Dropout, click and discontinuity detection.** The comparator detects silence
  gaps (dropouts) and their duration, and catches clipping/overload.
- **Distortion and frequency response.** `--fft-sine` measures dominant-frequency
  error and THD+N / SINAD; `--freq-response` estimates the device's H(f) and its
  gain flatness.

### QA of audio software

- **Regression testing of DSP** (resamplers, mixers, effects, encoders): compare
  the output to a golden reference; a `--min-score` gate turns it into a
  pass/fail check.
- **Verifying "transparent" processing** — an untouched path should score ~100
  ("Studio / Transparent").
- **Catching unintended gain, phase or latency changes** that a plain checksum
  would miss.

### CLI autotests and CI

- Both tools are pure CLI, deterministic and signal results through exit codes,
  so they drop straight into pytest or a CI pipeline.
- `audio_compare --min-score` returns exit 1 on failure — use it as a quality
  gate in a shell `if` / `&&` chain.
- Use `--json` / `--format json` to archive the metrics as CI artifacts or to
  feed a dashboard.
- A full end-to-end marker round-trip (add → simulate the analog path → trim →
  compare) is exactly the smoke test exercised by `tests/test.py`.
