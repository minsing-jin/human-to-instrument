# Canonical EDL JSON Schema (`*.h2i.json`)

Every surface — CLI, MCP server, Cross-LLM Skill, and Web Timeline Editor — shares this exact JSON contract.

## Top-Level Fields
- `version`: `"1.0"`
- `mode`: `"dialogue_musical" | "melodic_instrument" | "flow_mashup"`
- `bpm`: float (e.g. `130.0`)
- `key`: string (e.g. `"C minor"`)
- `aspect_ratio`: `"9:16" | "1:1" | "16:9"`
- `duration_ms`: int
- `backing_track`: `{ type: "preset" | "user" | "none", preset_id, path, gain_db, beat_offset_ms }`
- `tracks[]`:
  - `id`, `role` (`melody | phrase | bass | percussion`)
  - `panel`: `{ x, y, w, h }` normalized `0.0..1.0`
  - `events[]`:
    - `id`, `source_id`, `clip_id`
    - `clip_start_ms`, `clip_end_ms` (slice inside source video)
    - `timeline_start_ms`, `timeline_end_ms` (placement on music timeline)
    - `source_f0_hz`, `target_midi` (int or null), `pitch_mode` (`flatten_and_shift | preserve_contour | none`), `pitch_shift_st`
    - `gain_db`, `pan` (`-1.0..1.0`)
    - `visual_fx`: `{ flip_h, reverse, zoom_punch, flash }`
- `captions[]`: `{ start_ms, end_ms, text, style }`

## Patch Operations (`patch_remix_edl`)
```json
[
  {"op": "update_event", "event_id": "lead_004", "fields": {"clip_start_ms": 1450, "pitch_shift_st": 3.0, "flip_h": true}},
  {"op": "delete_event", "event_id": "perc_009"},
  {"op": "set_backing", "gain_db": -5.5, "beat_offset_ms": 0}
]
```
