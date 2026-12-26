# Marker layout

`audio_marker.py` frames the content with two audio markers. Each marker is a
sequence of five prime-frequency tones from the codec-safe 600-2800 Hz band.
One tone lasts `TONE_DURATION_SEC = 120 ms`, so one marker is 5 x 120 = 600 ms.

## Frequencies and sequences

    index :   0      1      2       3       4
    freq  :  809    997    1201    1399    1597      (Hz, all prime)

    START sequence :  2 -> 0 -> 4 -> 1 -> 3
             freqs : 1201  809 1597  997 1399

    STOP  sequence :  3 -> 1 -> 4 -> 0 -> 2          (exact reverse of START)
             freqs : 1399  997 1597  809 1201

The START sequence is non-monotonic; STOP is its exact inversion, so the two
ends of the recording can never be confused.

## One marker = 5 tones x 120 ms = 600 ms

    +---------+---------+---------+---------+---------+
    | 1201 Hz |  809 Hz | 1597 Hz |  997 Hz | 1399 Hz |   <- start marker
    |  120ms  |  120ms  |  120ms  |  120ms  |  120ms  |
    +---------+---------+---------+---------+---------+
      Tukey window (~5 ms) at the edges of every tone  ->  click-free

## Wrapped file (--add-markers)

    [--pre-mute--] [- start marker 600 ms -] [- content (as-is) -] [- stop marker 600 ms -] [--post-mute--]
       silence        1201 809 1597              original             1399 997 1597              silence
                      997 1399                    audio               809 1201
                      <-- 5 x 120 ms -->                             <-- 5 x 120 ms -->

    pre-mute  = optional silence before the start marker (--pre-mute-time)
    post-mute = optional silence after the stop marker   (--post-mute-time)

    Each "marker <-> content" junction carries a short (~5 ms) fade, so the
    tone edge and the content edge never produce a click.

## What --trim-markers returns

    [--pre-mute--] [- start marker -] [- CONTENT -] [- stop marker -] [--post-mute--]
                                      ^^^^^^^^^^^
                                      cut out and written to the output file

    The content is written bit-exact. With --original + --correct-drift it is
    also resampled ("sox speed") so its length matches the original file exactly.
