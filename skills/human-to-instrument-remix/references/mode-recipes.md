# Mode Recipes & Verification Tuning Guide

## Mode A: `dialogue_musical` (JFF / 제프프 Style)
- Use `musical_110` preset when no backing track is provided.
- Keep `pitch_mode: "preserve_contour"` so the speaker's original emotional inflection survives while landing in key.
- Prefer clips with `duration_ms` between `350ms` and `1400ms`.

## Mode B: `melodic_instrument` (YTPMV / 음MAD / 함정카드 Style)
- Use `ytpmv_150` or `ode_128` (Beethoven Ode to Joy — easiest melody to hear if pitch is dead-on).
- Use `pitch_mode: "flatten_and_shift"` on `lead` and `bass` tracks so WORLD vocoder locks F0 strictly onto MIDI targets.
- Alternate `flip_h: true / false` on consecutive notes and keep `zoom_punch: 1.06..1.12` for crisp beat-synced visual energy.

## Mode C: `flow_mashup` (4-Bar Funk / Rap Sentence Mix)
- Use `funk_130` or `boombap_95` or user-supplied reference music.
- Follow the 4-bar comedic formula: Bar 1 dry quote → Bar 2 1/8-note stutter → Bar 3 `+4 st` lift → Bar 4 syncopated vowel chops.

## Fixing Common Stage 1 Verification Failures
- **`beat_drift` > 35ms**: Advance `clip_start_ms` forward by the reported `delta` ms to trim leading silence/breath.
- **`pitch_error` > 40 cents**: Switch `pitch_mode` to `"flatten_and_shift"` and adjust `pitch_shift_st` by `-delta / 100`.
- **Muddy mix / clipping**: Lower `backing_track.gain_db` to `-5.5` or `-6.5`.
