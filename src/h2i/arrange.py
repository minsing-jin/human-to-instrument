"""Arrange a ClipBank into an editable Canonical EDL across Mode A, B, and C."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from h2i.presets import PRESETS, hz_to_midi
from h2i.schema import (
    AspectRatio,
    BackingTrack,
    Caption,
    ClipBank,
    ClipCandidate,
    EDL,
    PanelRect,
    RemixMode,
    TimelineEvent,
    Track,
    VisualFX,
)


def _pick_clips(bank: ClipBank, role: str, fallback_all: bool = True) -> list[ClipCandidate]:
    picked = [c for c in bank.clips if c.role == role]
    if not picked and fallback_all:
        picked = list(bank.clips)
    if role == "vowel":
        picked.sort(key=lambda c: (c.f0_confidence, c.rms_db), reverse=True)
    elif role == "percussion":
        picked.sort(key=lambda c: (-c.duration_ms, c.rms_db), reverse=True)
    else:
        picked.sort(key=lambda c: (c.rms_db, c.duration_ms), reverse=True)
    return picked


def _pitch_shift_for(clip: ClipCandidate, target_midi: int) -> float:
    if clip.f0_hz <= 0:
        return 0.0
    src_midi = hz_to_midi(clip.f0_hz)
    # Keep shift musical within reasonable octave fold (-14..+14 st)
    diff = target_midi - src_midi
    while diff > 14.0:
        diff -= 12.0
    while diff < -14.0:
        diff += 12.0
    return round(diff, 2)

def _interleave_by_source(clips: list[ClipCandidate]) -> list[ClipCandidate]:
    """Ensure clips from all input videos (e.g., 3 Gamst videos) alternate evenly."""
    buckets: dict[str, list[ClipCandidate]] = {}
    for c in clips:
        buckets.setdefault(c.source_id, []).append(c)
    out: list[ClipCandidate] = []
    keys = list(buckets.keys())
    idx = 0
    while any(buckets.values()):
        k = keys[idx % len(keys)]
        if buckets[k]:
            out.append(buckets[k].pop(0))
        idx += 1
    return out


def generate_edl(
    bank: ClipBank,
    mode: RemixMode = "melodic_instrument",
    preset_id: str | None = None,
    aspect_ratio: AspectRatio = "9:16",
    loops: int = 1,
) -> EDL:
    """Create a complete initial EDL from an analyzed ClipBank."""
    if not bank.clips:
        raise ValueError("ClipBank has zero usable clips. Check input audio volume/content.")

    default_preset = {
        "rap_beat": "boombap_95",
        "dialogue_musical": "musical_110",
        "melodic_instrument": "ytpmv_150",
        "flow_mashup": "funk_130",
    }[mode]
    pid = preset_id or default_preset
    if pid not in PRESETS:
        raise ValueError(f"Unknown preset '{pid}'. Available: {list(PRESETS)}")
    preset = PRESETS[pid]

    use_user_music = bank.reference_music is not None
    bpm = bank.reference_music.bpm if use_user_music else preset.bpm
    beat_ms = (60.0 / bpm) * 1000.0
    step_ms = beat_ms / 4.0  # 16th-note grid

    if use_user_music and bank.reference_music:
        # For user-supplied music, span the actual music duration (up to 30s default or loops * 4 bars)
        target_bars_ms = int(round(preset.bars * 4 * beat_ms * max(loops, 2 if mode == "rap_beat" else loops)))
        duration_ms = min(bank.reference_music.duration_ms, max(target_bars_ms, min(bank.reference_music.duration_ms, 22000)))
        backing = BackingTrack(type="user", path=bank.reference_music.path, gain_db=-5.0)
    else:
        duration_ms = int(round(preset.bars * 16 * step_ms * loops))
        backing = BackingTrack(type="preset", preset_id=pid, gain_db=-4.5)

    vowels = _interleave_by_source(_pick_clips(bank, "vowel"))
    phrases = _interleave_by_source(_pick_clips(bank, "phrase"))
    percs = _interleave_by_source(_pick_clips(bank, "percussion"))

    tracks: list[Track] = []
    captions: list[Caption] = []

    if mode == "rap_beat":
        # Mode R ("말하는데 비트를 깔면 / 경매인 랩 배틀"):
        # Lock natural energetic speech phrases from ALL input videos directly onto the real music beat grid!
        if use_user_music and bank.reference_music and len(bank.reference_music.beat_times_ms) >= 8:
            beats = [b for b in bank.reference_music.beat_times_ms if b < duration_ms - 300]
        else:
            beats = [int(round(i * beat_ms)) for i in range(int(duration_ms / beat_ms))]

        # Prefer punchy phrases (350ms..1900ms, loudest first, interleaved across all input videos)
        rap_pool = [c for c in phrases if 320 <= c.duration_ms <= 2200]
        if len(rap_pool) < 4:
            rap_pool = list(phrases)
        # Prefer clips with real transcribed speech text when available
        with_text = [c for c in rap_pool if c.text and not c.text.startswith(("phrase_", "vowel_", "percussion_"))]
        if len(with_text) >= 4:
            rap_pool = _interleave_by_source(with_text)
        short_hits = _interleave_by_source([c for c in bank.clips if 90 <= c.duration_ms <= 340] or vowels)

        rap_events: list[TimelineEvent] = []
        ev_num = 0
        b_idx = 0
        clip_cursor = 0
        bar_num = 0

        while b_idx + 2 < len(beats):
            bar_num += 1
            t0 = beats[b_idx]
            # Every 4th slot, insert a hyped hip-hop 2-beat stutter turnaround ("어-어-어!")
            if bar_num % 4 == 0 and b_idx + 2 < len(beats):
                hit = short_hits[clip_cursor % len(short_hits)]
                clip_cursor += 1
                sub_beat = max(120, (beats[b_idx + 1] - beats[b_idx]) // 2)
                for s in range(4):
                    ev_num += 1
                    st0 = t0 + s * sub_beat
                    st1 = min(duration_ms, st0 + sub_beat - 10)
                    rap_events.append(TimelineEvent(
                        id=f"rap_{ev_num:03d}",
                        source_id=hit.source_id,
                        clip_id=hit.id,
                        clip_start_ms=hit.vowel_start_ms,
                        clip_end_ms=min(hit.vowel_end_ms, hit.vowel_start_ms + max(110, sub_beat)),
                        timeline_start_ms=st0,
                        timeline_end_ms=st1,
                        text=hit.text,
                        source_f0_hz=hit.f0_hz,
                        target_midi=None,
                        pitch_mode="none",
                        pitch_shift_st=0.0,
                        fit_duration=False,
                        gain_db=2.0,
                        visual_fx=VisualFX(flip_h=(s % 2 == 1), zoom_punch=1.14),
                    ))
                b_idx += 2
                continue

            clip = rap_pool[clip_cursor % len(rap_pool)]
            clip_cursor += 1
            # Choose 2-beat or 3-beat pocket matching the phrase's natural length
            span_beats = 3 if (clip.duration_ms > beat_ms * 2.1 and b_idx + 3 < len(beats)) else 2
            t1 = min(duration_ms, beats[b_idx + span_beats] - 15)
            slot_ms = max(250, t1 - t0)
            ev_num += 1
            rap_events.append(TimelineEvent(
                id=f"rap_{ev_num:03d}",
                source_id=clip.source_id,
                clip_id=clip.id,
                clip_start_ms=clip.vowel_start_ms,
                clip_end_ms=min(clip.end_ms, clip.vowel_start_ms + min(clip.duration_ms + 80, int(slot_ms * 1.28))),
                timeline_start_ms=t0,
                timeline_end_ms=t1,
                text=clip.text,
                source_f0_hz=clip.f0_hz,
                target_midi=None,
                pitch_mode="none",
                pitch_shift_st=0.0,
                fit_duration=True,
                gain_db=2.5,
                visual_fx=VisualFX(flip_h=(bar_num % 3 == 0), zoom_punch=1.08),
            ))
            if clip.text and not clip.text.startswith(("phrase_", "vowel_", "percussion_")):
                captions.append(Caption(start_ms=t0, end_ms=t1, text=clip.text, style="impact_pop"))
            b_idx += span_beats

        tracks = [
            Track(id="rap_lead", role="phrase", panel=PanelRect(x=0.0, y=0.0, w=1.0, h=1.0), events=rap_events),
        ]
        return EDL(
            mode=mode,
            bpm=round(bpm, 2),
            key="Natural Speech",
            aspect_ratio=aspect_ratio,
            duration_ms=duration_ms,
            sources=bank.sources,
            backing_track=backing,
            tracks=tracks,
            captions=captions,
        )
    if mode == "melodic_instrument":
        # Mode B (함정카드 / YTPMV): 2x2 Multi-panel instrument ensemble
        lead_clip = vowels[0]
        harmony_clip = vowels[min(1, len(vowels) - 1)]
        bass_clip = min(vowels[: max(1, min(4, len(vowels)))], key=lambda c: c.f0_hz or 999.0)
        kick_clip = percs[0]
        snare_clip = percs[min(1, len(percs) - 1)]

        lead_events: list[TimelineEvent] = []
        bass_events: list[TimelineEvent] = []
        perc_events: list[TimelineEvent] = []

        if use_user_music and bank.reference_music and bank.reference_music.melody_notes:
            note_schedule = [
                (n["start_ms"], n["end_ms"], n["midi"])
                for n in bank.reference_music.melody_notes
                if n["start_ms"] < duration_ms
            ]
        else:
            note_schedule = []
            for lp in range(loops):
                off = lp * preset.bars * 16
                for st, dur, midi in preset.melody:
                    t0 = int(round((off + st) * step_ms))
                    t1 = int(round((off + st + dur) * step_ms))
                    note_schedule.append((t0, t1, midi))

        for idx, (t0, t1, midi) in enumerate(note_schedule):
            clip = lead_clip if idx % 4 != 3 else harmony_clip
            lead_events.append(TimelineEvent(
                id=f"lead_{idx + 1:03d}",
                source_id=clip.source_id,
                clip_id=clip.id,
                clip_start_ms=clip.vowel_start_ms,
                clip_end_ms=clip.vowel_end_ms,
                timeline_start_ms=t0,
                timeline_end_ms=max(t0 + 60, t1),
                text=clip.text,
                source_f0_hz=clip.f0_hz,
                target_midi=midi,
                pitch_mode="flatten_and_shift",
                pitch_shift_st=_pitch_shift_for(clip, midi),
                gain_db=0.0,
                pan=-0.12 if idx % 2 == 0 else 0.12,
                visual_fx=VisualFX(flip_h=(idx % 2 == 1), zoom_punch=1.08),
            ))

        for lp in range(loops):
            off = lp * preset.bars * 16
            for idx, (st, dur, midi) in enumerate(preset.bass):
                t0 = int(round((off + st) * step_ms))
                t1 = int(round((off + st + dur) * step_ms))
                bass_events.append(TimelineEvent(
                    id=f"bass_{lp}_{idx + 1:03d}",
                    source_id=bass_clip.source_id,
                    clip_id=bass_clip.id,
                    clip_start_ms=bass_clip.vowel_start_ms,
                    clip_end_ms=bass_clip.vowel_end_ms,
                    timeline_start_ms=t0,
                    timeline_end_ms=max(t0 + 80, t1),
                    text=bass_clip.text,
                    source_f0_hz=bass_clip.f0_hz,
                    target_midi=midi + 12,  # readable vocal-bass register
                    pitch_mode="flatten_and_shift",
                    pitch_shift_st=_pitch_shift_for(bass_clip, midi + 12),
                    gain_db=-4.0,
                    pan=0.0,
                    visual_fx=VisualFX(flip_h=(idx % 2 == 0), zoom_punch=1.04),
                ))

            for bar in range(preset.bars):
                b_off = off + bar * 16
                for st in preset.kick_steps:
                    t0 = int(round((b_off + st) * step_ms))
                    dur = min(180, int(step_ms * 1.8))
                    perc_events.append(TimelineEvent(
                        id=f"kick_{lp}_{bar}_{st}",
                        source_id=kick_clip.source_id,
                        clip_id=kick_clip.id,
                        clip_start_ms=kick_clip.vowel_start_ms,
                        clip_end_ms=min(kick_clip.vowel_end_ms, kick_clip.vowel_start_ms + dur),
                        timeline_start_ms=t0,
                        timeline_end_ms=t0 + dur,
                        text="KICK",
                        source_f0_hz=kick_clip.f0_hz,
                        target_midi=None,
                        pitch_mode="none",
                        pitch_shift_st=-3.0,
                        gain_db=-2.0,
                        visual_fx=VisualFX(zoom_punch=1.12),
                    ))
                for st in preset.snare_steps:
                    t0 = int(round((b_off + st) * step_ms))
                    dur = min(160, int(step_ms * 1.5))
                    perc_events.append(TimelineEvent(
                        id=f"snare_{lp}_{bar}_{st}",
                        source_id=snare_clip.source_id,
                        clip_id=snare_clip.id,
                        clip_start_ms=snare_clip.vowel_start_ms,
                        clip_end_ms=min(snare_clip.vowel_end_ms, snare_clip.vowel_start_ms + dur),
                        timeline_start_ms=t0,
                        timeline_end_ms=t0 + dur,
                        text="SNARE",
                        source_f0_hz=snare_clip.f0_hz,
                        target_midi=None,
                        pitch_mode="none",
                        pitch_shift_st=2.0,
                        gain_db=-2.5,
                        visual_fx=VisualFX(flip_h=True, zoom_punch=1.10),
                    ))

        tracks = [
            Track(id="lead", role="melody", panel=PanelRect(x=0.0, y=0.0, w=0.5, h=0.5), events=lead_events),
            Track(id="bass", role="bass", panel=PanelRect(x=0.5, y=0.0, w=0.5, h=0.5), events=bass_events),
            Track(id="perc", role="percussion", panel=PanelRect(x=0.0, y=0.5, w=1.0, h=0.5), events=perc_events),
        ]

    elif mode == "dialogue_musical":
        # Mode A (제프프 스타일): Keep recognizable dialogue intact, snap to beat bars + gentle pitch + comic captions
        phrase_events: list[TimelineEvent] = []
        melody_targets = [m for _, _, m in preset.melody]
        bar_ms = int(round(16 * step_ms))
        half_bar_ms = int(round(8 * step_ms))
        total_slots = preset.bars * 2 * loops

        for slot in range(total_slots):
            clip = phrases[slot % len(phrases)]
            t0 = slot * half_bar_ms
            t1 = min(duration_ms, t0 + min(max(clip.duration_ms, int(step_ms * 4)), half_bar_ms))
            target_midi = melody_targets[slot % len(melody_targets)]
            phrase_events.append(TimelineEvent(
                id=f"phrase_{slot + 1:03d}",
                source_id=clip.source_id,
                clip_id=clip.id,
                clip_start_ms=clip.vowel_start_ms,
                clip_end_ms=min(clip.end_ms, clip.vowel_start_ms + (t1 - t0)),
                timeline_start_ms=t0,
                timeline_end_ms=t1,
                text=clip.text,
                source_f0_hz=clip.f0_hz,
                target_midi=target_midi if clip.f0_hz > 0 else None,
                pitch_mode="preserve_contour" if clip.f0_hz > 0 else "none",
                pitch_shift_st=_pitch_shift_for(clip, target_midi) if clip.f0_hz > 0 else 0.0,
                gain_db=1.0,
                visual_fx=VisualFX(flip_h=(slot % 2 == 1), zoom_punch=1.06),
            ))
            captions.append(Caption(start_ms=t0, end_ms=t1, text=clip.text, style="impact_pop"))

        tracks = [
            Track(id="dialogue_lead", role="phrase", panel=PanelRect(x=0.0, y=0.0, w=1.0, h=1.0), events=phrase_events),
        ]

    else:
        # Mode C (Flow Mashup / 4-Bar Funk Formula: Bar1 Setup -> Bar2 Stutter -> Bar3 +4st Lift -> Bar4 Chop Slam)
        flow_events: list[TimelineEvent] = []
        hero = phrases[0]
        chop_clips = vowels[:3] if len(vowels) >= 2 else [hero]
        ev_num = 0
        for lp in range(loops):
            base = lp * 64
            # Bar 1: Dry setup on beat 1
            ev_num += 1
            t0 = int(round(base * step_ms))
            t1 = int(round((base + 12) * step_ms))
            flow_events.append(TimelineEvent(
                id=f"flow_{ev_num:03d}", source_id=hero.source_id, clip_id=hero.id,
                clip_start_ms=hero.vowel_start_ms,
                clip_end_ms=min(hero.end_ms, hero.vowel_start_ms + (t1 - t0)),
                timeline_start_ms=t0, timeline_end_ms=t1,
                text=hero.text, source_f0_hz=hero.f0_hz, target_midi=60 if hero.f0_hz > 0 else None,
                pitch_mode="preserve_contour" if hero.f0_hz > 0 else "none",
                pitch_shift_st=_pitch_shift_for(hero, 60) if hero.f0_hz > 0 else 0.0,
                gain_db=1.0, visual_fx=VisualFX(flip_h=False, zoom_punch=1.05),
            ))
            captions.append(Caption(start_ms=t0, end_ms=t1, text=hero.text, style="impact_pop"))

            # Bar 2: 1/8-note opening syllable stutter (steps 16,18,20,22) then full line (24..32)
            for s_idx, st in enumerate((16, 18, 20, 22)):
                ev_num += 1
                t0 = int(round((base + st) * step_ms))
                t1 = int(round((base + st + 2) * step_ms))
                flow_events.append(TimelineEvent(
                    id=f"flow_{ev_num:03d}", source_id=hero.source_id, clip_id=hero.id,
                    clip_start_ms=hero.vowel_start_ms,
                    clip_end_ms=min(hero.vowel_end_ms, hero.vowel_start_ms + (t1 - t0)),
                    timeline_start_ms=t0, timeline_end_ms=t1,
                    text=f"{hero.text[:3]}-", source_f0_hz=hero.f0_hz,
                    target_midi=60 if hero.f0_hz > 0 else None,
                    pitch_mode="flatten_and_shift" if hero.f0_hz > 0 else "none",
                    pitch_shift_st=_pitch_shift_for(hero, 60) if hero.f0_hz > 0 else 0.0,
                    gain_db=0.5, visual_fx=VisualFX(flip_h=(s_idx % 2 == 1), zoom_punch=1.12),
                ))
            ev_num += 1
            t0 = int(round((base + 24) * step_ms))
            t1 = int(round((base + 32) * step_ms))
            flow_events.append(TimelineEvent(
                id=f"flow_{ev_num:03d}", source_id=hero.source_id, clip_id=hero.id,
                clip_start_ms=hero.vowel_start_ms,
                clip_end_ms=min(hero.end_ms, hero.vowel_start_ms + (t1 - t0)),
                timeline_start_ms=t0, timeline_end_ms=t1,
                text=hero.text, source_f0_hz=hero.f0_hz, target_midi=63 if hero.f0_hz > 0 else None,
                pitch_mode="preserve_contour" if hero.f0_hz > 0 else "none",
                pitch_shift_st=_pitch_shift_for(hero, 63) if hero.f0_hz > 0 else 0.0,
                gain_db=1.0, visual_fx=VisualFX(flip_h=False, zoom_punch=1.08),
            ))

            # Bar 3: Pitched up +4 semitones comic tension lift (steps 32..44)
            ev_num += 1
            t0 = int(round((base + 32) * step_ms))
            t1 = int(round((base + 44) * step_ms))
            flow_events.append(TimelineEvent(
                id=f"flow_{ev_num:03d}", source_id=hero.source_id, clip_id=hero.id,
                clip_start_ms=hero.vowel_start_ms,
                clip_end_ms=min(hero.end_ms, hero.vowel_start_ms + (t1 - t0)),
                timeline_start_ms=t0, timeline_end_ms=t1,
                text=f"{hero.text} (+4)", source_f0_hz=hero.f0_hz, target_midi=64 if hero.f0_hz > 0 else None,
                pitch_mode="preserve_contour" if hero.f0_hz > 0 else "none",
                pitch_shift_st=_pitch_shift_for(hero, 64) if hero.f0_hz > 0 else 4.0,
                gain_db=1.0, visual_fx=VisualFX(flip_h=True, zoom_punch=1.10),
            ))
            captions.append(Caption(start_ms=t0, end_ms=t1, text=f"{hero.text}!!", style="impact_pop"))

            # Bar 4: Syncopated transient vowel chop slam (steps 48, 51, 54, 58, 60, 62)
            slam_notes = [(48, 3, 72), (51, 3, 70), (54, 4, 67), (58, 2, 65), (60, 2, 63), (62, 2, 60)]
            for s_idx, (st, dur, midi) in enumerate(slam_notes):
                ev_num += 1
                c = chop_clips[s_idx % len(chop_clips)]
                t0 = int(round((base + st) * step_ms))
                t1 = int(round((base + st + dur) * step_ms))
                flow_events.append(TimelineEvent(
                    id=f"flow_{ev_num:03d}", source_id=c.source_id, clip_id=c.id,
                    clip_start_ms=c.vowel_start_ms,
                    clip_end_ms=min(c.vowel_end_ms, c.vowel_start_ms + (t1 - t0)),
                    timeline_start_ms=t0, timeline_end_ms=t1,
                    text=c.text, source_f0_hz=c.f0_hz, target_midi=midi,
                    pitch_mode="flatten_and_shift" if c.f0_hz > 0 else "none",
                    pitch_shift_st=_pitch_shift_for(c, midi) if c.f0_hz > 0 else 0.0,
                    gain_db=0.5, visual_fx=VisualFX(flip_h=(s_idx % 2 == 1), zoom_punch=1.15),
                ))

        tracks = [
            Track(id="flow_lead", role="phrase", panel=PanelRect(x=0.0, y=0.0, w=1.0, h=1.0), events=flow_events),
        ]

    return EDL(
        mode=mode,
        bpm=round(bpm, 2),
        key=preset.key,
        aspect_ratio=aspect_ratio,
        duration_ms=duration_ms,
        sources=bank.sources,
        backing_track=backing,
        tracks=tracks,
        captions=captions,
    )


def apply_edl_patches(edl: EDL, patches: list[dict[str, Any]]) -> EDL:
    """Apply targeted per-event or global patches to an EDL without regenerating it.

    Supported patch keys:
      - {"op": "update_event", "event_id": "lead_003", "fields": {"pitch_shift_st": 3.5, "timeline_start_ms": 1200, "flip_h": true}}
      - {"op": "delete_event", "event_id": "lead_003"}
      - {"op": "set_backing", "gain_db": -6.0, "beat_offset_ms": 10}
    """
    updated = edl.model_copy(deep=True)
    for patch in patches:
        op = patch.get("op", "update_event")
        if op == "set_backing":
            if "gain_db" in patch:
                updated.backing_track.gain_db = float(patch["gain_db"])
            if "beat_offset_ms" in patch:
                updated.backing_track.beat_offset_ms = int(patch["beat_offset_ms"])
        elif op == "delete_event":
            eid = patch.get("event_id")
            for tr in updated.tracks:
                tr.events = [e for e in tr.events if e.id != eid]
        elif op == "update_event":
            eid = patch.get("event_id")
            fields = patch.get("fields", {})
            for tr in updated.tracks:
                for ev in tr.events:
                    if ev.id != eid:
                        continue
                    for k, v in fields.items():
                        if k in ("flip_h", "reverse", "zoom_punch", "flash"):
                            setattr(ev.visual_fx, k, v)
                        elif hasattr(ev, k):
                            setattr(ev, k, v)
    return updated


def save_edl(edl: EDL, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(edl.model_dump_json(indent=2), encoding="utf-8")
    return path
