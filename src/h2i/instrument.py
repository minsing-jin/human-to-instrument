"""Generalized Human-to-Instrument Architecture.

Compiles ANY 1..N human videos into a structured, key-aware `HumanInstrumentProfile`
(Signature Catchphrases + Natural-Pitch Melodic Vowels + Human Percussion Kit) and
automatically maps them onto ANY input song's real beat grid & harmonic key with
minimal pitch-shift (<= ±3.5 st) so Rubber Band R3 produces ZERO metallic artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
import librosa
import numpy as np
from pydantic import BaseModel, Field

from h2i.analyze import analyze_sources
from h2i.presets import SR, hz_to_midi
from h2i.schema import (
    AspectRatio,
    BackingTrack,
    Caption,
    ClipBank,
    ClipCandidate,
    EDL,
    PanelRect,
    SourceMedia,
    TimelineEvent,
    Track,
    VisualFX,
)
from h2i.verify import _extract_backing_subbeats_ms


NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
def find_silence_bounded_phrase(
    audio_path: str | Path,
    approx_start_ms: int,
    approx_end_ms: int,
    max_expand_ms: int = 450,
    tail_pad_ms: int = 95,
) -> tuple[int, int, float]:
    """Generalized Full-Phrase Boundary Detector: never cut mid-word or drop final syllables!

    Given an approximate speech window, scans outward up to `max_expand_ms` until vocal RMS
    cleanly drops into silence (<16% of phrase RMS for >=40ms), then adds `tail_pad_ms` breath tail.
    Returns (clean_start_ms, clean_end_ms, median_f0_hz); median_f0_hz is 0.0 when the phrase is unvoiced (shout/whisper/noise).
    """
    import soundfile as sf
    import pyworld as pw

    y, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    total_ms = int(len(y) * 1000 / sr)
    s0 = max(0, int(approx_start_ms * sr / 1000))
    s1 = min(len(y), int(approx_end_ms * sr / 1000))
    core = y[s0:s1]
    if len(core) < int(sr * 0.05):
        return max(0, approx_start_ms), min(total_ms, approx_end_ms), 0.0

    hop = max(128, int(sr * 0.010))
    core_rms = float(np.sqrt(np.mean(core ** 2) + 1e-12))
    thresh = max(0.008, core_rms * 0.16)

    win_s0 = max(0, s0 - int(max_expand_ms * sr / 1000))
    win_s1 = min(len(y), s1 + int(max_expand_ms * sr / 1000))
    end_samp = s1
    quiet_run = 0
    for p in range(s1, win_s1 - hop, hop):
        fr_rms = float(np.sqrt(np.mean(y[p : p + hop] ** 2) + 1e-12))
        if fr_rms < thresh:
            quiet_run += 1
            if quiet_run >= 4:
                end_samp = p - 3 * hop
                break
        else:
            quiet_run = 0
            end_samp = p + hop

    start_samp = s0
    for p in range(s0, min(end_samp - hop, s0 + int(0.45 * sr)), hop):
        fr_rms = float(np.sqrt(np.mean(y[p : p + hop] ** 2) + 1e-12))
        if fr_rms >= thresh * 1.1:
            start_samp = max(win_s0, p - int(0.035 * sr))
            break

    clean_s = max(0, int(start_samp * 1000 / sr))
    clean_e = min(total_ms, int(end_samp * 1000 / sr) + tail_pad_ms)
    if clean_e <= clean_s + 120:
        clean_e = min(total_ms, clean_s + max(180, approx_end_ms - approx_start_ms))

    sub = y[int(clean_s * sr / 1000) : int(clean_e * sr / 1000)].astype(np.float64)
    med_f0 = 0.0
    if len(sub) >= int(sr * 0.06):
        f0, t = pw.dio(sub, sr, f0_floor=75.0, f0_ceil=650.0, frame_period=5.0)
        f0 = pw.stonemask(sub, f0, t, sr)
        v = f0[f0 > 0]
        if len(v) >= 4 and len(v) >= 0.12 * len(f0):
            med_f0 = float(np.median(v))
    return clean_s, clean_e, round(med_f0, 1)


class SongKeyProfile(BaseModel):
    path: str
    duration_ms: int
    bpm: float
    beats_ms: list[int] = Field(default_factory=list)
    subbeats_ms: list[int] = Field(default_factory=list)
    scale_pitch_classes: list[int] = Field(default_factory=list)  # 0..11 sorted strongest first
    key_label: str = "Unknown"


class HumanInstrumentProfile(BaseModel):
    version: str = "1.0"
    sources: list[SourceMedia] = Field(default_factory=list)
    signatures: list[ClipCandidate] = Field(default_factory=list)
    melodic_notes: list[ClipCandidate] = Field(default_factory=list)
    kick_clips: list[ClipCandidate] = Field(default_factory=list)
    snare_clips: list[ClipCandidate] = Field(default_factory=list)
    hat_clips: list[ClipCandidate] = Field(default_factory=list)
    median_midi: float = 58.0


def analyze_song_key_and_grid(music_path: Path) -> SongKeyProfile:
    """Extract authoritative BPM, real beat/sub-beat grid, and top 7 harmonic pitch classes from any song."""
    y, sr = librosa.load(str(music_path), sr=SR, mono=True)
    dur_ms = int(len(y) * 1000 / sr)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=512)
    bpm = float(np.atleast_1d(tempo)[0]) if np.size(tempo) > 0 else 120.0
    if bpm < 70:
        bpm *= 2.0
    elif bpm > 175:
        bpm /= 2.0

    beats_f, subs_f = _extract_backing_subbeats_ms(y, bpm)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    ranked = [int(i) for i in np.argsort(-chroma)[:7]]
    top_names = [NOTE_NAMES[i] for i in ranked[:4]]

    return SongKeyProfile(
        path=str(music_path.resolve()),
        duration_ms=dur_ms,
        bpm=round(bpm, 2),
        beats_ms=[int(round(x)) for x in beats_f],
        subbeats_ms=[int(round(x)) for x in subs_f],
        scale_pitch_classes=ranked,
        key_label=f"{top_names[0]} ({'/'.join(top_names)})",
    )


def _interleave(clips: list[ClipCandidate]) -> list[ClipCandidate]:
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


def compile_human_instrument(
    bank: ClipBank,
    priority_keywords: list[str] | None = None,
    max_per_bank: int = 24,
) -> HumanInstrumentProfile:
    """Compile a raw ClipBank from 1..N human videos into a structured playable HumanInstrumentProfile."""
    kws = [k.strip().lower() for k in (priority_keywords or []) if k.strip()]

    def _sig_score(c: ClipCandidate) -> tuple[int, int, float, float]:
        txt = (c.text or "").lower()
        has_kw = 1 if (kws and any(k in txt for k in kws)) else 0
        has_real_text = 1 if (txt and not txt.startswith(("phrase_", "vowel_", "percussion_"))) else 0
        ideal_len = 1.0 - min(1.0, abs(c.duration_ms - 780) / 1400.0)
        return (has_kw, has_real_text, round(c.rms_db + 3.0 * ideal_len, 2), c.f0_confidence)

    # 1) Signature catchphrases (240ms..1900ms, expressive loud lines, keyword-boosted, interleaved across all people)
    sig_cands = [c for c in bank.clips if 220 <= c.duration_ms <= 2000 and c.rms_db >= -34.0]
    sig_cands.sort(key=_sig_score, reverse=True)
    # Deduplicate overlapping windows within same source
    dedup_sigs: list[ClipCandidate] = []
    for c in sig_cands:
        if any(
            d.source_id == c.source_id
            and not (c.vowel_end_ms < d.vowel_start_ms + 80 or c.vowel_start_ms > d.vowel_end_ms - 80)
            for d in dedup_sigs
        ):
            continue
        dedup_sigs.append(c)
        if len(dedup_sigs) >= max_per_bank * 2:
            break
    signatures = _interleave(dedup_sigs)[:max_per_bank]

    # 2) Clean pitched melodic samples (sustained vowels/exclamations with strong F0 stability)
    mel_cands = [
        c for c in bank.clips
        if c.f0_hz >= 80.0 and c.f0_confidence >= 0.48 and 110 <= c.duration_ms <= 950 and c.rms_db >= -34.0
    ]
    mel_cands.sort(key=lambda c: (c.f0_confidence, c.rms_db), reverse=True)
    melodic_notes = _interleave(mel_cands)[:max_per_bank]

    # 3) Human Percussion Kit (Kick = low centroid, Snare = mid, Hat = high ZCR)
    perc_cands = [c for c in bank.clips if 55 <= c.duration_ms <= 240 and c.rms_db >= -34.0]
    perc_cands.sort(key=lambda c: c.spectral_centroid)
    n_p = len(perc_cands)
    kick_clips = perc_cands[: max(1, n_p // 3)] if n_p else signatures[:2]
    snare_clips = perc_cands[n_p // 3: max(n_p // 3 + 1, 2 * n_p // 3)] if n_p >= 2 else signatures[:2]
    hat_clips = sorted(perc_cands, key=lambda c: c.zcr, reverse=True)[:4] if n_p else signatures[:2]

    voiced_midis = [c.f0_midi for c in (melodic_notes or signatures) if c.f0_midi > 20]
    med_midi = round(float(np.median(voiced_midis)), 1) if voiced_midis else 58.0

    return HumanInstrumentProfile(
        sources=bank.sources,
        signatures=signatures or bank.clips[:8],
        melodic_notes=melodic_notes or signatures[:8] or bank.clips[:8],
        kick_clips=kick_clips,
        snare_clips=snare_clips,
        hat_clips=hat_clips,
        median_midi=med_midi,
    )


def nearest_in_key_midi(natural_midi: float, scale_pcs: list[int], prefer_top_n: int = 5) -> tuple[int, float]:
    """Find the closest in-key MIDI note to a speaker's natural pitch (guarantees minimal <= ±2-3st shift!)."""
    if natural_midi <= 20 or not scale_pcs:
        return int(round(natural_midi or 60)), 0.0
    allowed = set(scale_pcs[:prefer_top_n])
    best_midi = int(round(natural_midi))
    best_dist = 99.0
    base = int(round(natural_midi))
    for cand in range(base - 4, base + 5):
        if (cand % 12) in allowed:
            d = abs(cand - natural_midi)
            if d < best_dist:
                best_dist = d
                best_midi = cand
    return best_midi, round(best_midi - natural_midi, 2)


def compose_instrument_edl(
    profile: HumanInstrumentProfile,
    song: SongKeyProfile,
    aspect_ratio: AspectRatio = "9:16",
    max_duration_ms: int = 18000,
    style: str = "ensemble_hook",
) -> EDL:
    """Compose a key-matched, beat-locked, zero-metallic EDL from any HumanInstrumentProfile + any Song."""
    beats = [b for b in song.beats_ms if b < min(song.duration_ms, max_duration_ms) - 250]
    if len(beats) < 8:
        step = int(round(60000.0 / song.bpm))
        beats = list(range(200, min(song.duration_ms, max_duration_ms) - 250, step))

    sigs = profile.signatures
    mels = profile.melodic_notes or sigs
    beat_ms = 60000.0 / song.bpm

    events: list[TimelineEvent] = []
    captions: list[Caption] = []
    ev_num = 0
    b_idx = 0
    sig_idx = 0
    mel_idx = 0
    phrase_bar = 0

    while b_idx + 2 < len(beats):
        phrase_bar += 1
        # Every 3rd bar: 4-beat playable melodic instrument bounce using cleanest pitched vowels (<= ±3st!)
        if style == "ensemble_hook" and phrase_bar % 3 == 0 and b_idx + 4 < len(beats):
            base_clip = mels[mel_idx % len(mels)]
            mel_idx += 1
            # Build a 4-note in-key melodic motif around the clip's natural pitch (zero heavy shift!)
            center_midi, _ = nearest_in_key_midi(base_clip.f0_midi or profile.median_midi, song.scale_pitch_classes, 5)
            in_key_ladder = [
                m for m in range(center_midi - 3, center_midi + 5)
                if (m % 12) in set(song.scale_pitch_classes[:5])
            ] or [center_midi]
            ci = in_key_ladder.index(center_midi) if center_midi in in_key_ladder else 0
            motif_offsets = [0, 1, 2, 0] if ci + 2 < len(in_key_ladder) else [0, -1, 0, 1]

            for step_i, off in enumerate(motif_offsets):
                if b_idx + step_i + 1 >= len(beats):
                    break
                ev_num += 1
                t0 = beats[b_idx + step_i]
                t1 = beats[b_idx + step_i + 1] - 10
                tgt_idx = int(np.clip(ci + off, 0, len(in_key_ladder) - 1))
                tgt_midi = in_key_ladder[tgt_idx]
                delta_st = abs(tgt_midi - (base_clip.f0_midi or tgt_midi))
                pmode = "none" if delta_st <= 0.5 else "preserve_contour"
                events.append(TimelineEvent(
                    id=f"inst_{ev_num:03d}",
                    source_id=base_clip.source_id,
                    clip_id=base_clip.id,
                    clip_start_ms=base_clip.vowel_start_ms,
                    clip_end_ms=min(base_clip.vowel_end_ms, base_clip.vowel_start_ms + max(180, t1 - t0)),
                    timeline_start_ms=t0,
                    timeline_end_ms=max(t0 + 160, t1),
                    text=base_clip.text,
                    source_f0_hz=base_clip.f0_hz,
                    target_midi=tgt_midi if pmode != "none" else None,
                    pitch_mode=pmode,
                    fit_duration=True,
                    gain_db=0.0,
                    visual_fx=VisualFX(flip_h=(step_i % 2 == 1), zoom_punch=1.12 + 0.02 * step_i),
                ))
                if base_clip.text and not base_clip.text.startswith(("phrase_", "vowel_", "percussion_")):
                    captions.append(Caption(start_ms=t0, end_ms=max(t0 + 160, t1), text=base_clip.text))
            b_idx += 4
            continue
        # FULL-PHRASE COMPLETION INVARIANT (never cut off "줴줴이야!" mid-word!)
        clip = sigs[sig_idx % len(sigs)]
        sig_idx += 1
        full_dur_ms = max(240, (clip.end_ms - clip.vowel_start_ms) + 80)
        needed_beats = max(2, min(4, int(np.ceil(full_dur_ms / max(150.0, beat_ms)))))
        if b_idx + needed_beats >= len(beats):
            break
        t0 = beats[b_idx]
        t1 = beats[b_idx + needed_beats] - 10

        if clip.f0_hz >= 75.0 and clip.f0_confidence >= 0.40:
            tgt_midi, shift_st = nearest_in_key_midi(clip.f0_midi, song.scale_pitch_classes, 5)
            # JFF Ted Chang rule: limit pitch shift to ±2.5st max so voice NEVER sounds metallic
            if abs(shift_st) <= 0.65 or abs(shift_st) > 2.5:
                tgt_midi = None
                pmode = "none"
            else:
                pmode = "preserve_contour"
        else:
            tgt_midi = None
            pmode = "none"

        ev_num += 1
        events.append(TimelineEvent(
            id=f"inst_{ev_num:03d}",
            source_id=clip.source_id,
            clip_id=clip.id,
            clip_start_ms=clip.vowel_start_ms,
            clip_end_ms=min(clip.end_ms + 80, clip.vowel_start_ms + max(full_dur_ms, t1 - t0)),
            timeline_start_ms=t0,
            timeline_end_ms=t1,
            text=clip.text,
            source_f0_hz=clip.f0_hz,
            target_midi=tgt_midi,
            pitch_mode=pmode,
            fit_duration=True,
            gain_db=0.6,
            visual_fx=VisualFX(flip_h=(phrase_bar % 2 == 0), zoom_punch=1.08),
        ))
        if clip.text and not clip.text.startswith(("phrase_", "vowel_", "percussion_")):
            captions.append(Caption(start_ms=t0, end_ms=t1, text=clip.text))
        # JFF Ted Chang Rest-Ratio rule: add 1 beat of breathing room every 2nd phrase (~25% rest)
        rest_beats = 1 if (phrase_bar % 2 == 0 and b_idx + needed_beats + 1 < len(beats)) else 0
        b_idx += needed_beats + rest_beats

    dur_ms = min(song.duration_ms, max_duration_ms, (beats[min(len(beats) - 1, b_idx)] + 500) if beats else max_duration_ms)
    return EDL(
        mode="dialogue_musical",
        bpm=song.bpm,
        key=song.key_label,
        aspect_ratio=aspect_ratio,
        duration_ms=dur_ms,
        sources=profile.sources,
        backing_track=BackingTrack(type="user", path=song.path, gain_db=3.0),
        tracks=[Track(id="human_instrument", role="phrase", panel=PanelRect(x=0, y=0, w=1, h=1), events=events)],
        captions=captions,
    )


def compose_video_acappella_edl(
    profile: HumanInstrumentProfile,
    bpm: float = 114.0,
    bars: int = 8,
    aspect_ratio: AspectRatio = "9:16",
) -> EDL:
    """Compose a True Studio 4-Part SATB Human Video A Cappella (ZERO external music — 100% Content-ID-Free!).

    Applies real Pentatonix / Jacob Collier / JFF A Cappella arrangement principles:
      1. Progressive Layering (Build-up):
         - Bar 1-2: Walking Vocal Bass + Crisp Beatbox Groove ONLY (sets pocket + anticipation!)
         - Bar 3-4: Lead enters with Hook & Call-and-Response ("Hook" + "Stutter")
         - Bar 5-6: Full 4-Part SATB Choir Blooms (Stereo 3rd & 5th Chord Stabs + Walking Bass + Beatbox + Lead)
         - Bar 7:   Dramatic Break-Drop (ALL backing cuts silent for 2 beats -> bare comedic punchline solo!)
         - Bar 8:   Explosive Full-Ensemble Climax Finale!
      2. Voice-Leading & Harmonic Progression: I - V - vi - IV (or i - VI - III - VII)
         - Bass plays bouncy rhythmic root + 5th octaves (never static drone!)
         - Harmony plays crisp rhythmic stereo 3rd/5th chord hits on beats 2 & 4 (so lead space stays wide open!)
      3. Real Beatbox Groove: Kick (beats 1, 2.5, 3) + Snare (beats 2, 4) + subtle off-beat Hat.
    """
    beat_ms = 60000.0 / bpm
    bar_ms = beat_ms * 4.0
    total_ms = int(round(bars * bar_ms))

    sigs = profile.signatures
    mels = profile.melodic_notes or sigs
    kicks = profile.kick_clips or sigs
    snares = profile.snare_clips or sigs
    hats = profile.hat_clips or sigs

    # Speech-key anchor (JFF rule): build harmony around the speakers' natural center so zero metallic artifacts occur
    root_midi = int(np.clip(round(profile.median_midi), 52, 62))
    # Iconic pop/a-cappella progression: i - VI - III - VII (minor groovy bounce)
    # (root_offset, third_interval, fifth_interval)
    chords = [
        (0, 3, 7),    # i   (minor)
        (-4, 4, 7),   # VI  (major)
        (3, 4, 7),    # III (major)
        (-2, 4, 7),   # VII (major)
    ]

    lead_events: list[TimelineEvent] = []
    harm_events: list[TimelineEvent] = []
    bass_events: list[TimelineEvent] = []
    beatbox_events: list[TimelineEvent] = []
    captions: list[Caption] = []

    # Pick cleanest sustained vowel clips for velvety Choir (Alto/Tenor) & Vocal Bass
    pad_clip = mels[0]
    pad_clip_2 = mels[1 % len(mels)]
    bass_clip = min(mels[: max(1, min(6, len(mels)))], key=lambda c: c.f0_hz or 999.0)

    # --- 1) WALKING VOCAL BASS + SYNCOPATED BEATBOX + STEREO CHOIR STABS ---
    for bar in range(bars):
        c_off, third_iv, fifth_iv = chords[bar % len(chords)]
        chord_root = root_midi + c_off
        bass_root = max(38, chord_root - 12)
        bass_fifth = bass_root + 7
        is_break_bar = (bars >= 6 and bar == bars - 2)

        # Bouncy Pentatonix Walking Bass: Beat 1 (root), Beat 2.5 (root syncopation), Beat 3 (5th), Beat 4 (approach)
        bass_pattern = [(0.0, bass_root, 0.72), (1.5, bass_root, 0.45), (2.0, bass_fifth, 0.72), (3.5, bass_root + 2, 0.42)]
        for b_pos, b_midi, b_dur in bass_pattern:
            if is_break_bar and b_pos >= 1.5:
                continue  # Dramatic Break-Drop silence!
            t0 = int(round((bar * 4 + b_pos) * beat_ms))
            t1 = min(total_ms, int(round((bar * 4 + b_pos + b_dur) * beat_ms)))
            bass_events.append(TimelineEvent(
                id=f"aca_bass_{bar}_{int(b_pos*2)}",
                source_id=bass_clip.source_id,
                clip_id=bass_clip.id,
                clip_start_ms=bass_clip.vowel_start_ms,
                clip_end_ms=min(bass_clip.vowel_end_ms, bass_clip.vowel_start_ms + max(180, t1 - t0)),
                timeline_start_ms=t0,
                timeline_end_ms=t1,
                text="BASS",
                source_f0_hz=bass_clip.f0_hz,
                target_midi=b_midi,
                pitch_mode="preserve_contour",
                fit_duration=True,
                gain_db=-4.2,
                pan=0.0,
                visual_fx=VisualFX(flip_h=(int(b_pos) % 2 == 1), zoom_punch=1.10 if b_pos == 0.0 else 1.04),
            ))

        # Crisp Vocal Percussion (Kick on 1, 2.5, 3; Snare on 2, 4; Hat on off-beats)
        bb_pattern = [
            (0.0, "kick",  140, -5.0, False),
            (0.5, "hat",    70, -12.0, False),
            (1.0, "snare", 130, -5.5, True),
            (1.5, "hat",    70, -12.0, False),
            (2.0, "kick",  140, -5.5, False),
            (2.5, "kick",  120, -6.5, False),
            (3.0, "snare", 135, -5.0, True),
            (3.5, "hat",    70, -11.5, False),
        ]
        for b_pos, kind, dur, g_db, fl in bb_pattern:
            if is_break_bar and b_pos >= 1.0:
                continue  # Dramatic Break-Drop silence before punchline!
            c = (kicks[bar % len(kicks)] if kind == "kick" else (snares[bar % len(snares)] if kind == "snare" else hats[int(b_pos*2) % len(hats)]))
            t0 = int(round((bar * 4 + b_pos) * beat_ms))
            beatbox_events.append(TimelineEvent(
                id=f"aca_bb_{bar}_{int(b_pos*2)}",
                source_id=c.source_id,
                clip_id=c.id,
                clip_start_ms=c.vowel_start_ms,
                clip_end_ms=min(c.vowel_end_ms, c.vowel_start_ms + dur),
                timeline_start_ms=t0,
                timeline_end_ms=min(total_ms, t0 + dur),
                text="BEATBOX",
                pitch_mode="none",
                fit_duration=True,
                gain_db=g_db,
                pan=0.14 if kind == "hat" else (-0.08 if kind == "snare" else 0.0),
                visual_fx=VisualFX(flip_h=fl, zoom_punch=1.14 if kind in ("kick", "snare") else 1.03),
            ))

        # Lush Stereo 2-Voice Choir Chord Stabs (enter from Bar 2 onward -> Progressive Layering!)
        if bar >= 1 and not is_break_bar:
            # Rhythmic choir "ba-dum!" stabs on beats 1.0 (3rd, L) & 2.5 (5th, R) & 3.5 (3rd, L) — never muddy!
            for idx_h, (b_pos, iv, pan_v, dur_b, pclip) in enumerate([
                (0.0, third_iv, -0.45, 0.85, pad_clip),
                (2.0, fifth_iv,  0.45, 0.85, pad_clip_2),
                (3.0, third_iv, -0.30, 0.70, pad_clip),
            ]):
                t0 = int(round((bar * 4 + b_pos) * beat_ms))
                t1 = min(total_ms, int(round((bar * 4 + b_pos + dur_b) * beat_ms)))
                harm_events.append(TimelineEvent(
                    id=f"aca_harm_{bar}_{idx_h}",
                    source_id=pclip.source_id,
                    clip_id=pclip.id,
                    clip_start_ms=pclip.vowel_start_ms,
                    clip_end_ms=min(pclip.vowel_end_ms, pclip.vowel_start_ms + max(220, t1 - t0)),
                    timeline_start_ms=t0,
                    timeline_end_ms=t1,
                    text="CHOIR",
                    source_f0_hz=pclip.f0_hz,
                    target_midi=chord_root + iv,
                    pitch_mode="preserve_contour",
                    fit_duration=True,
                    gain_db=-7.5 if bar < 4 else -6.2,
                    pan=pan_v,
                    visual_fx=VisualFX(flip_h=(idx_h % 2 == 1), zoom_punch=1.08),
                ))

    # --- 2) LEAD MELODY & CALL-AND-RESPONSE STUTTER HOOKS (Enters at Bar 1 beat 2 for instant groove hook!) ---
    cur_beat = 2.0  # 2-beat bass+beatbox intro tease, then BOOM lead enters!
    sig_idx = 0
    ev_i = 0
    while cur_beat + 1.5 < bars * 4:
        clip = sigs[sig_idx % len(sigs)]
        sig_idx += 1
        bar_num = int(cur_beat // 4)
        c_off, third_iv, _ = chords[bar_num % len(chords)]
        chord_root = root_midi + c_off

        # Comedic 1/8-note rhythmic stutter pickup ("엄-엄-엄준식!", "줴-줴-줴줴이야!") on every 3rd phrase!
        if ev_i % 3 == 1 and cur_beat + 3.0 < bars * 4:
            for st_i in range(2):
                st_t0 = int(round((cur_beat + st_i * 0.5) * beat_ms))
                st_t1 = min(total_ms, int(round((cur_beat + (st_i + 1) * 0.5) * beat_ms)) - 12)
                ev_i += 1
                lead_events.append(TimelineEvent(
                    id=f"aca_lead_{ev_i:03d}",
                    source_id=clip.source_id,
                    clip_id=clip.id,
                    clip_start_ms=clip.vowel_start_ms,
                    clip_end_ms=min(clip.end_ms, clip.vowel_start_ms + max(180, st_t1 - st_t0)),
                    timeline_start_ms=st_t0,
                    timeline_end_ms=st_t1,
                    text=clip.text[:3] + "-",
                    source_f0_hz=clip.f0_hz,
                    target_midi=None,
                    pitch_mode="none",
                    fit_duration=True,
                    gain_db=2.2,
                    pan=-0.12 if st_i == 0 else 0.12,
                    visual_fx=VisualFX(flip_h=(st_i == 1), zoom_punch=1.14),
                ))
            cur_beat += 1.0

        src_obj = next((s for s in profile.sources if s.id == clip.source_id), None)
        max_src_ms = src_obj.duration_ms if src_obj else (clip.end_ms + 150)
        c_start = max(0, clip.start_ms - 25)
        c_end = min(max_src_ms, clip.end_ms + 110)
        full_dur_ms = max(280, c_end - c_start)
        # FULL-PHRASE COMPLETION INVARIANT (up to 8 beats — NEVER truncate a catchphrase mid-word!)
        needed = max(2, min(8, int(np.ceil((full_dur_ms + 40) / beat_ms))))
        if cur_beat + needed > bars * 4:
            break
        t0 = int(round(cur_beat * beat_ms))
        t1 = min(total_ms, max(t0 + full_dur_ms + 30, int(round((cur_beat + needed) * beat_ms)) - 12))

        tgt_midi = None
        p_mode = "none"
        if clip.f0_hz >= 85.0 and clip.f0_confidence >= 0.35:
            nat_m = float(librosa.hz_to_midi(clip.f0_hz))
            chord_pcs = [(chord_root + iv) % 12 for iv in (0, third_iv, 7)]
            cand, dist = nearest_in_key_midi(nat_m, chord_pcs, prefer_top_n=3)
            if 0.35 <= dist <= 2.5:
                tgt_midi = cand
                p_mode = "preserve_contour"

        ev_i += 1
        lead_events.append(TimelineEvent(
            id=f"aca_lead_{ev_i:03d}",
            source_id=clip.source_id,
            clip_id=clip.id,
            clip_start_ms=c_start,
            clip_end_ms=c_end,
            timeline_start_ms=t0,
            timeline_end_ms=t1,
            text=clip.text,
            source_f0_hz=clip.f0_hz,
            target_midi=tgt_midi,
            pitch_mode=p_mode,
            fit_duration=True,
            gain_db=2.8,
            pan=0.0,
            visual_fx=VisualFX(flip_h=(ev_i % 2 == 0), zoom_punch=1.10),
        ))
        if clip.text and not clip.text.startswith(("phrase_", "vowel_", "percussion_")):
            captions.append(Caption(start_ms=t0, end_ms=t1, text=clip.text, style="impact_pop"))
        cur_beat += needed + (0.5 if ev_i % 2 == 0 else 1.0)

    return EDL(
        mode="melodic_instrument",
        bpm=bpm,
        key=f"{NOTE_NAMES[root_midi % 12]} minor (4-Part SATB A Cappella)",
        aspect_ratio=aspect_ratio,
        duration_ms=total_ms,
        sources=profile.sources,
        backing_track=BackingTrack(type="none"),
        tracks=[
            Track(id="aca_lead",    role="phrase",     panel=PanelRect(x=0.0, y=0.0, w=1.0, h=0.56), events=lead_events),
            Track(id="aca_harm",    role="melody",     panel=PanelRect(x=0.0, y=0.56, w=0.34, h=0.44), events=harm_events),
            Track(id="aca_bass",    role="bass",       panel=PanelRect(x=0.34, y=0.56, w=0.33, h=0.44), events=bass_events),
            Track(id="aca_beatbox", role="percussion", panel=PanelRect(x=0.67, y=0.56, w=0.33, h=0.44), events=beatbox_events),
        ],
        captions=captions,
    )

def compose_gokseong_hybrid_edl(
    profile: HumanInstrumentProfile,
    bpm: float = 116.0,
    bars: int = 8,
    aspect_ratio: AspectRatio = "9:16",
) -> EDL:
    """Compose a JFF '곡성 리믹스' (i8jLkRGg75s) style Hybrid Human-to-Instrument Remix.

    True 'Human Becomes the Instrument' formula (ZERO external music):
      - Track 1 (Lead Punchlines, role="phrase"): 100% FULL UNCUT iconic catchphrases landing cleanly on
        bars 2, 4, 6, 7 (Break-Drop solo), and 8 (Finale) — ZERO mid-word cuts!
      - Track 2 (Melodic Syllable Riff Sequencer, role="melody"): Chops clean human vowels into crisp
        8th/quarter-note melodic staircase riffs (`root -> b3 -> 4 -> 5 -> b3 -> root`) tuned via Rubber Band R3
        in the gaps BETWEEN punchlines so the human voice literally plays a catchy synth/instrument riff!
      - Track 3 (Walking Vocal Bass, role="bass"): Resonant 95-260Hz root-5th bouncy groove (`i - VI - III - VII`).
      - Track 4 (Human Drumkit, role="percussion"): Transient-shaped Kick (`1, 2.5, 3`) + Snare (`2, 4`) + Hat.
    """
    beat_ms = 60000.0 / bpm
    total_ms = int(round(bars * 4 * beat_ms))

    sigs = profile.signatures
    mels = profile.melodic_notes or sigs
    kicks = profile.kick_clips or sigs
    snares = profile.snare_clips or sigs
    hats = profile.hat_clips or sigs

    root_midi = int(np.clip(round(profile.median_midi), 52, 62))
    # Minor pentatonic / natural minor riff intervals (instant catchy JFF hook!)
    chords = [
        (0,  [0, 3, 5, 7, 5, 3]),    # i   (Dm)
        (-4, [0, 4, 7, 9, 7, 4]),    # VI  (Bb)
        (3,  [0, 4, 7, 12, 7, 4]),   # III (F)
        (-2, [0, 4, 7, 10, 7, 4]),   # VII (C)
    ]

    lead_events: list[TimelineEvent] = []
    riff_events: list[TimelineEvent] = []
    bass_events: list[TimelineEvent] = []
    perc_events: list[TimelineEvent] = []
    captions: list[Caption] = []

    bass_clip = min(mels[: max(1, min(6, len(mels)))], key=lambda c: c.f0_hz or 999.0)
    riff_pool = mels[: max(1, min(4, len(mels)))]

    # 1) Bouncy Walking Vocal Bass + Crisp Human Drumkit (with Bar bars-2 Break-Drop!)
    for bar in range(bars):
        c_off, _ = chords[bar % len(chords)]
        chord_root = root_midi + c_off
        bass_root = max(38, chord_root - 12)
        is_break = (bars >= 6 and bar == bars - 2)

        for b_pos, m_note, dur_b in [(0.0, bass_root, 0.70), (1.5, bass_root, 0.42), (2.0, bass_root + 7, 0.68)]:
            if is_break and b_pos >= 1.0:
                continue
            t0 = int(round((bar * 4 + b_pos) * beat_ms))
            t1 = min(total_ms, int(round((bar * 4 + b_pos + dur_b) * beat_ms)))
            bass_events.append(TimelineEvent(
                id=f"gk_bass_{bar}_{int(b_pos*2)}",
                source_id=bass_clip.source_id,
                clip_id=bass_clip.id,
                clip_start_ms=bass_clip.vowel_start_ms,
                clip_end_ms=min(bass_clip.vowel_end_ms, bass_clip.vowel_start_ms + 280),
                timeline_start_ms=t0,
                timeline_end_ms=t1,
                text="BASS",
                source_f0_hz=bass_clip.f0_hz,
                target_midi=m_note,
                pitch_mode="preserve_contour",
                fit_duration=True,
                gain_db=-3.5 if bar < bars - 1 else -2.0,
                pan=0.0,
                visual_fx=VisualFX(flip_h=(b_pos == 2.0), zoom_punch=1.10),
            ))

        for b_pos, kind, dur, gdb, fl in [
            (0.0, "kick",  135, -4.5, False),
            (1.0, "snare", 125, -5.0, True),
            (2.0, "kick",  135, -4.8, False),
            (2.5, "kick",  110, -6.0, False),
            (3.0, "snare", 130, -4.5, True),
        ]:
            if is_break and b_pos >= 1.0:
                continue
            c = kicks[bar % len(kicks)] if kind == "kick" else (snares[bar % len(snares)] if kind == "snare" else hats[0])
            t0 = int(round((bar * 4 + b_pos) * beat_ms))
            perc_events.append(TimelineEvent(
                id=f"gk_perc_{bar}_{int(b_pos*2)}",
                source_id=c.source_id,
                clip_id=c.id,
                clip_start_ms=c.vowel_start_ms,
                clip_end_ms=min(c.vowel_end_ms, c.vowel_start_ms + dur),
                timeline_start_ms=t0,
                timeline_end_ms=min(total_ms, t0 + dur),
                text=kind.upper(),
                pitch_mode="none",
                fit_duration=True,
                gain_db=gdb,
                pan=-0.10 if kind == "snare" else 0.0,
                visual_fx=VisualFX(flip_h=fl, zoom_punch=1.14),
            ))

    # 2) Alternate: Odd bars = Melodic Syllable Pitch-Riff Sequencer -> Even bars = 100% FULL UNCUT Catchphrase!
    sig_i = 0
    lead_i = 0
    riff_i = 0
    for bar in range(bars):
        c_off, scale_iv = chords[bar % len(chords)]
        chord_root = root_midi + c_off
        is_riff_bar = (bar % 2 == 0) and (bar != bars - 2)
        if is_riff_bar:
            # 6-note rhythmic syllable melody staircase (beats 0.0, 0.5, 1.0, 2.0, 2.5, 3.0) — pure human synth!
            rc = riff_pool[bar % len(riff_pool)]
            nat_m = float(librosa.hz_to_midi(rc.f0_hz)) if rc.f0_hz >= 80.0 else float(root_midi)
            for step_idx, (b_pos, iv, dur_b) in enumerate([
                (0.0, scale_iv[0], 0.44),
                (0.5, scale_iv[1], 0.44),
                (1.0, scale_iv[2], 0.85),
                (2.0, scale_iv[3], 0.44),
                (2.5, scale_iv[4], 0.44),
                (3.0, scale_iv[5], 0.85),
            ]):
                tgt_raw = chord_root + iv
                # Clamp within +/-5st of clip's natural pitch so Rubber Band R3 stays crisp & human!
                tgt = min([tgt_raw - 12, tgt_raw, tgt_raw + 12], key=lambda x: abs(x - nat_m))
                if abs(tgt - nat_m) > 5.0:
                    tgt = int(round(nat_m + np.clip(tgt - nat_m, -4.5, 4.5)))
                t0 = int(round((bar * 4 + b_pos) * beat_ms))
                t1 = min(total_ms, int(round((bar * 4 + b_pos + dur_b) * beat_ms)))
                riff_i += 1
                riff_events.append(TimelineEvent(
                    id=f"gk_riff_{riff_i:03d}",
                    source_id=rc.source_id,
                    clip_id=rc.id,
                    clip_start_ms=rc.vowel_start_ms,
                    clip_end_ms=min(rc.vowel_end_ms, rc.vowel_start_ms + max(180, t1 - t0)),
                    timeline_start_ms=t0,
                    timeline_end_ms=t1,
                    text="RIFF",
                    source_f0_hz=rc.f0_hz,
                    target_midi=tgt,
                    pitch_mode="preserve_contour",
                    fit_duration=True,
                    gain_db=1.2,
                    pan=-0.28 if step_idx % 2 == 0 else 0.28,
                    visual_fx=VisualFX(flip_h=(step_idx % 2 == 1), zoom_punch=1.12),
                ))
        else:
            # FULL UNCUT SIGNATURE CATCHPHRASE PUNCHLINE!
            clip = sigs[sig_i % len(sigs)]
            sig_i += 1
            src_obj = next((s for s in profile.sources if s.id == clip.source_id), None)
            max_src_ms = src_obj.duration_ms if src_obj else (clip.end_ms + 120)
            c_s = max(0, clip.start_ms - 25)
            c_e = min(max_src_ms, clip.end_ms + 105)
            full_dur = max(260, c_e - c_s)
            t0 = int(round(bar * 4 * beat_ms))
            t1 = min(total_ms - 15, max(t0 + full_dur + 35, int(round((bar * 4 + 3.8) * beat_ms))))
            lead_i += 1
            lead_events.append(TimelineEvent(
                id=f"gk_lead_{lead_i:03d}",
                source_id=clip.source_id,
                clip_id=clip.id,
                clip_start_ms=c_s,
                clip_end_ms=c_e,
                timeline_start_ms=t0,
                timeline_end_ms=t1,
                text=clip.text,
                source_f0_hz=clip.f0_hz,
                target_midi=None,
                pitch_mode="none",
                fit_duration=True,
                gain_db=3.2,
                pan=0.0,
                visual_fx=VisualFX(flip_h=(lead_i % 2 == 0), zoom_punch=1.09),
            ))
            if clip.text and not clip.text.startswith(("phrase_", "vowel_", "percussion_")):
                captions.append(Caption(start_ms=t0, end_ms=t1, text=clip.text, style="impact_pop"))

    return EDL(
        mode="melodic_instrument",
        bpm=bpm,
        key=f"{NOTE_NAMES[root_midi % 12]} minor (Gokseong Hybrid Riff + Full-Phrase)",
        aspect_ratio=aspect_ratio,
        duration_ms=total_ms,
        sources=profile.sources,
        backing_track=BackingTrack(type="none"),
        tracks=[
            Track(id="gk_lead", role="phrase",     panel=PanelRect(x=0.0,  y=0.0,  w=1.0,  h=0.56), events=lead_events),
            Track(id="gk_riff", role="melody",     panel=PanelRect(x=0.0,  y=0.56, w=0.34, h=0.44), events=riff_events),
            Track(id="gk_bass", role="bass",       panel=PanelRect(x=0.34, y=0.56, w=0.33, h=0.44), events=bass_events),
            Track(id="gk_perc", role="percussion", panel=PanelRect(x=0.67, y=0.56, w=0.33, h=0.44), events=perc_events),
        ],
        captions=captions,
    )


def build_human_instrument_pipeline(
    source_paths: list[Path],
    music_path: Path | None,
    out_dir: Path,
    priority_keywords: list[str] | None = None,
    aspect_ratio: AspectRatio = "9:16",
    max_duration_ms: int = 18000,
    isolate_vocals: bool = True,
    enable_stt: bool = True,
    style: str = "ensemble_hook",
    acappella_bpm: float = 112.0,
) -> tuple[HumanInstrumentProfile, SongKeyProfile | None, EDL]:
    """One-call generalized factory: any human videos (+ optional song) -> compiled profile + EDL (Song or Pure A Cappella)."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bank = analyze_sources(
        source_paths,
        out_dir,
        music_path=None,
        enable_stt=enable_stt,
        extract_thumbs=False,
        isolate_vocals=isolate_vocals,
    )
    profile = compile_human_instrument(bank, priority_keywords=priority_keywords)
    (out_dir / "instrument_profile.json").write_text(profile.model_dump_json(indent=2), encoding="utf-8")

    if style == "gokseong_hybrid":
        bars = max(4, int(round((max_duration_ms / 1000.0) / (4.0 * 60.0 / acappella_bpm))))
        edl = compose_gokseong_hybrid_edl(profile, bpm=acappella_bpm, bars=bars, aspect_ratio=aspect_ratio)
        (out_dir / "instrument.h2i.json").write_text(edl.model_dump_json(indent=2), encoding="utf-8")
        return profile, None, edl

    if style == "acappella" or music_path is None:
        bars = max(4, int(round((max_duration_ms / 1000.0) / (4.0 * 60.0 / acappella_bpm))))
        edl = compose_video_acappella_edl(profile, bpm=acappella_bpm, bars=bars, aspect_ratio=aspect_ratio)
        (out_dir / "instrument.h2i.json").write_text(edl.model_dump_json(indent=2), encoding="utf-8")
        return profile, None, edl
    song = analyze_song_key_and_grid(music_path)
    (out_dir / "song_profile.json").write_text(song.model_dump_json(indent=2), encoding="utf-8")
    edl = compose_instrument_edl(profile, song, aspect_ratio=aspect_ratio, max_duration_ms=max_duration_ms, style=style)
    (out_dir / "instrument.h2i.json").write_text(edl.model_dump_json(indent=2), encoding="utf-8")
    return profile, song, edl
