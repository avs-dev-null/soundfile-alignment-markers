# soundfile-markers

CLI tool for framing WAV files with drift-resilient multi-tone audio markers and
automatically trimming them after analog loopback recording, with optional
clock-drift compensation. It also ships an objective audio-quality comparator.

## Quick start

```
# 1. wrap the reference with markers (optionally with silence around each marker)
python audio_marker.py ref.wav --add-markers -o ref.marked.wav --pre-mute-time 1 --post-mute-time 1

# 2. after the analog/loopback path, cut the markers out and restore the length
python audio_marker.py recorded.wav --trim-markers --original ref.wav --correct-drift

# 3. score the restored audio against the reference
python audio_compare.py --ref ref.wav --target recorded.content.synced.wav
```

More examples and where this applies in audio-hardware / software QA and CLI
autotests: [docs/usage.md](docs/usage.md).

## Marker structure

### Frequencies and sequences

    index :   0      1      2       3       4
    freq  :  809    997    1201    1399    1597      (Hz, all prime)

    START sequence :  2 -> 0 -> 4 -> 1 -> 3
             freqs : 1201  809 1597  997 1399

    STOP  sequence :  3 -> 1 -> 4 -> 0 -> 2          (exact reverse of START)
             freqs : 1399  997 1597  809 1201

The START sequence is non-monotonic; STOP is its exact inversion, so the two
ends of the recording can never be confused.

### One marker = 5 tones x 120 ms = 600 ms

    +---------+---------+---------+---------+---------+
    | 1201 Hz |  809 Hz | 1597 Hz |  997 Hz | 1399 Hz |   <- start marker
    |  120ms  |  120ms  |  120ms  |  120ms  |  120ms  |
    +---------+---------+---------+---------+---------+
      Tukey window (~5 ms) at the edges of every tone  ->  click-free

### Wrapped file (--add-markers)

    [--pre-mute--] [- start marker 600 ms -] [- content (as-is) -] [- stop marker 600 ms -] [--post-mute--]
       silence        1201 809 1597              original             1399 997 1597              silence
                      997 1399                    audio               809 1201
                      <-- 5 x 120 ms -->                             <-- 5 x 120 ms -->

    pre-mute  = optional silence before the start marker (--pre-mute-time)
    post-mute = optional silence after the stop marker   (--post-mute-time)

    Each "marker <-> content" junction carries a short (~5 ms) fade, so the
    tone edge and the content edge never produce a click.

### What --trim-markers returns

    [--pre-mute--] [- start marker -] [- CONTENT -] [- stop marker -] [--post-mute--]
                                      ^^^^^^^^^^^
                                      cut out and written to the output file

    The content is written bit-exact. With --original + --correct-drift it is
    also resampled ("sox speed") so its length matches the original file exactly.

## Documentation

- [docs/markers.md](docs/markers.md) — marker layout in detail
- [docs/compare.md](docs/compare.md) — comparator architecture & metrics
- [docs/usage.md](docs/usage.md) — usage examples & use cases
- [docs/requirements.md](docs/requirements.md) — dependencies & limitations
