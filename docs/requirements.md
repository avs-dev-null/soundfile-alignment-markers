# Requirements and limitations

## Dependencies

- Python >= 3.9
- numpy >= 1.24 and scipy >= 1.10 (runtime)
- pytest >= 7.0 (test suite only)

### SoX

SoX (`sox`) is required **only** for clock-drift compensation in the
`--trim-markers --correct-drift` path of `audio_marker.py`, which resamples the
result to the original length via `sox speed`. Marker detection,
`--add-markers` and the comparator work without it. The test suite additionally
uses SoX to synthesise test signals and to render spectrograms.

SoX is looked up in `PATH` first, then in the usual install locations
(`/usr/bin`, `/usr/local/bin`, `/opt/homebrew/bin`, and on Windows
`C:\Soft\sox\sox.exe`, `C:\Program Files\sox\sox.exe`,
`C:\Program Files (x86)\sox-14-4-2\sox.exe`). Install it with your package
manager (`apt install sox`, `brew install sox`, `choco install sox`) or put the
executable on `PATH`.

## Limitations

- **WAV (PCM) input only.** Files are read with `scipy.io.wavfile`; other
  containers and compressed formats are not supported.
- **24-bit WAV is rejected on purpose** by `audio_marker.py`. Supported PCM
  depths are 8, 16 and 32 bit (plus 32-bit float). `scipy` reads 24-bit as
  32-bit but cannot write it back, so a read/modify/write round-trip would
  silently promote a 24-bit file to 32-bit; the tool refuses it instead. Re-save
  24-bit material as 16- or 32-bit first.
- **Clock-drift compensation requires SoX.** Without it the `--correct-drift`
  path raises an error (see Dependencies / SoX above).
- **Both markers must be present** and the file long enough to hold them
  (>= 2 markers, i.e. about 1.2 s); otherwise detection fails with a
  "file is too short" or a confidence error.
