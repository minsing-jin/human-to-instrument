"""Generalized Lyric-to-Catchphrase Director & Source-Fit Engine (JFF '황정민 - Kitsch' / '성기훈 - 얼음' architecture).

Solves the core problem of turning human video clips into a genuine parody song over ANY famous vocal track:
  1. `assess_source_fit()` — Automatically detects whether input videos are suited for pure A Cappella
     (clean sustained vowels) or Famous-Song Lyric Substitution (punchy spoken catchphrases/memes).
  2. `extract_song_lyric_slots()` — Splits the original song via Demucs (subprocess-isolated, low-RAM) into
     (guide_vocals.wav, guide_backing.wav), transcribes phrase slots with word timestamps, and extracts
     each slot's exact syllable count, duration, and median vocal melody MIDI/F0.
  3. `direct_lyric_parody()` — Automatically pairs song lyric slots with human catchphrases by syllable
     count, phonetic/rhythmic flow, comedic setup->payoff contrast (keeping 1-2 original setup lines so the
     listener recognizes the hit song before the meme replaces the hook!), and speaker diversity — WITHOUT
     requiring manual user scripting.
  4. `compose_lyric_parody_edl()` — Builds a seamless `composite_backing.wav` (keeps original artist voice on
     setup lines, smoothly mutes original artist voice on substituted lines via 35ms crossfades) and maps each
     human catchphrase onto the original singer's exact melody contour (`follow_guide` / Rubber Band R3).
"""

from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import pyworld as pw
import soundfile as sf
from pydantic import BaseModel, Field

from h2i.guide import separate_song_stems
from h2i.instrument import analyze_song_key_and_grid, find_silence_bounded_phrase, nearest_in_key_midi
from h2i.presets import SR, hz_to_midi
from h2i.schema import (
    AspectRatio,
    BackingTrack,
    Caption,
    ClipBank,
    EDL,
    PanelRect,
    SourceMedia,
    TimelineEvent,
    Track,
    VisualFX,
)


class SourceFitReport(BaseModel):
    acappella_suitable: bool
    recommended_mode: Literal["lyric_substitution", "acappella", "rap_beat"]
    sustained_vowel_ratio: float
    phrase_count: int
    reason: str


class LyricSlot(BaseModel):
    slot_id: str
    start_ms: int
    end_ms: int
    duration_ms: int
    text: str
    syllables: int
    median_midi: int
    f0_hz: float
    rms_db: float


class SongLyricMap(BaseModel):
    song_path: str
    vocals_wav: str
    backing_wav: str
    original_slice_wav: str | None = None
    has_clean_instrumental: bool = False
    duration_ms: int
    bpm: float
    key_label: str
    scale_pitch_classes: list[int] = Field(default_factory=list)
    beats_ms: list[int] = Field(default_factory=list)
    slots: list[LyricSlot] = Field(default_factory=list)


class CatchphraseEntry(BaseModel):
    id: str
    source_id: str
    source_name: str
    clip_start_ms: int
    clip_end_ms: int
    duration_ms: int
    text: str
    syllables: int
    f0_hz: float
    energy_label: str = "medium"


class SlotAssignment(BaseModel):
    slot_id: str
    action: Literal["substitute", "keep_original"]
    catchphrase_id: str | None = None
    pitch_mode: Literal["follow_guide", "preserve_contour", "none"] = "preserve_contour"
    caption_override: str | None = None
    rationale: str = ""


class ParodyScript(BaseModel):
    title: str
    concept: str
    assignments: list[SlotAssignment] = Field(default_factory=list)


def count_syllables(text: str) -> int:
    """Count spoken syllables accurately for Korean Hangul + English words."""
    if not text:
        return 1
    hangul = len(re.findall(r"[가-힣]", text))
    # Remove Hangul and count English vowel clusters
    non_ko = re.sub(r"[가-힣]+", " ", text.lower())
    en_words = re.findall(r"[a-z]+", non_ko)
    en_syl = 0
    for w in en_words:
        groups = re.findall(r"[aeiouy]+", w)
        cnt = max(1, len(groups) - (1 if w.endswith("e") and len(groups) > 1 else 0))
        en_syl += cnt
    digits = len(re.findall(r"\d", text))
    return max(1, hangul + en_syl + digits)


def assess_source_fit(bank: ClipBank, has_vocal_song: bool = False) -> SourceFitReport:
    """Automatically judge whether input sources fit pure A Cappella or Famous-Song Lyric Substitution."""
    total = max(1, len(bank.clips))
    sustained_clean = [
        c for c in bank.clips
        if c.duration_ms >= 320 and c.f0_hz >= 80.0 and c.f0_confidence >= 0.62
    ]
    phrases = [c for c in bank.clips if c.role == "phrase" or c.duration_ms >= 420]
    ratio = round(len(sustained_clean) / total, 3)

    if has_vocal_song:
        return SourceFitReport(
            acappella_suitable=(ratio >= 0.25),
            recommended_mode="lyric_substitution",
            sustained_vowel_ratio=ratio,
            phrase_count=len(phrases),
            reason="Vocal song provided: replacing original singer's lyric slots with human catchphrases delivers strongest musical illusion.",
        )
    if ratio >= 0.28 and len(sustained_clean) >= 4:
        return SourceFitReport(
            acappella_suitable=True,
            recommended_mode="acappella",
            sustained_vowel_ratio=ratio,
            phrase_count=len(phrases),
            reason=f"Clean sustained vowel ratio ({ratio:.0%}) supports multi-voice A Cappella chords.",
        )
    return SourceFitReport(
        acappella_suitable=False,
        recommended_mode="lyric_substitution",
        sustained_vowel_ratio=ratio,
        phrase_count=len(phrases),
        reason=(
            f"Sustained clean vowel ratio is low ({ratio:.0%}); short spoken catchphrases/shouts sound awkward "
            f"as pure unaccompanied A Cappella chords. Recommend Famous-Song Lyric Substitution over a hit track."
        ),
    )


def _transcribe_wav_isolated(wav_path: Path, language: str | None = None) -> list[dict]:
    """Commercial cloud lyric transcription (Gemini 4 Neon native audio / Groq / Deepgram) — ZERO local Whisper!"""
    from h2i.cloud_api import transcribe_audio_cloud
    return transcribe_audio_cloud(wav_path, language=language, mode="song")


def detect_p_center_offset_ms(audio_path: str | Path, clip_start_ms: int, clip_end_ms: int) -> int:
    """Measure perceptual beat-hit offset (P-Center: first strong vowel attack) inside a speech clip.

    Aligning `timeline_start_ms = target_beat_ms - p_center_offset_ms` puts the stressed vowel
    (not leading breath/consonants) DEAD-ON the musical beat!
    """
    try:
        y, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        s0 = max(0, int(clip_start_ms * sr / 1000))
        s1 = min(len(y), int(min(clip_end_ms, clip_start_ms + 320) * sr / 1000))
        seg = y[s0:s1]
        if len(seg) < int(sr * 0.04):
            return 0
        hop = max(64, int(sr * 0.005))  # 5ms precision
        rms = librosa.feature.rms(y=seg, frame_length=512, hop_length=hop)[0]
        pk = float(np.max(rms) + 1e-9)
        hits = np.where(rms >= pk * 0.55)[0]
        if len(hits) == 0:
            return 0
        offset_ms = int(hits[0] * hop * 1000 / sr)
        return int(np.clip(offset_ms, 0, 160))
    except Exception:
        return 0

def _measure_vocal_pitch_and_rms(y: np.ndarray, sr: int, s_ms: int, e_ms: int) -> tuple[int, float, float]:
    s0 = max(0, int(s_ms * sr / 1000))
    s1 = min(len(y), int(e_ms * sr / 1000))
    seg = y[s0:s1]
    if len(seg) < int(sr * 0.05):
        return 60, 261.6, -40.0
    rms_db = round(float(20.0 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)), 1)
    y64 = seg.astype(np.float64)
    # harvest stays voiced on residual-noisy vocal estimates where dio drops out (and then fell back to MIDI 60)
    f0, _t = pw.harvest(y64, sr, f0_floor=80.0, f0_ceil=1000.0, frame_period=10.0)
    v = f0[f0 > 0]
    if len(v) < 3:
        return 60, 261.6, rms_db
    med_hz = float(np.median(v))
    return int(round(hz_to_midi(med_hz))), round(med_hz, 1), rms_db


def _fallback_rms_vocal_slots(y: np.ndarray, sr: int, total_ms: int) -> list[tuple[int, int, str]]:
    """Energy-based phrase detector if Whisper misses stylized/fast singing."""
    hop = int(sr * 0.020)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
    pk = float(np.max(rms) + 1e-9)
    active = rms >= (pk * 0.16)
    slots: list[tuple[int, int, str]] = []
    in_seg = False
    seg_s = 0
    gap = 0
    for i, a in enumerate(active):
        if a:
            if not in_seg:
                in_seg = True
                seg_s = i
            gap = 0
        elif in_seg:
            gap += 1
            if gap >= 9:  # 180ms pause -> split phrase
                e_i = i - gap + 1
                s_ms = int(seg_s * hop * 1000 / sr)
                e_ms = int(e_i * hop * 1000 / sr)
                if e_ms - s_ms >= 420:
                    slots.append((s_ms, min(total_ms, e_ms), f"(vocal phrase {len(slots)+1})"))
                in_seg = False
    if in_seg:
        s_ms = int(seg_s * hop * 1000 / sr)
        if total_ms - s_ms >= 420:
            slots.append((s_ms, total_ms, f"(vocal phrase {len(slots)+1})"))
    return slots


def extract_song_lyric_slots(
    song_path: Path,
    out_dir: Path,
    start_s: float = 0.0,
    duration_s: float = 20.0,
    language: str | None = "ko",
    use_whisper: bool = True,
    instrumental_path: Path | None = None,
) -> SongLyricMap:
    """Cloud-API-first song lyric slot extraction + optional zero-ML clean instrumental MR sync."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    orig_slice = out_dir / "original_slice.wav"
    cmd = ["ffmpeg", "-threads", "2", "-y"]
    if start_s > 0:
        cmd.extend(["-ss", f"{start_s:.3f}"])
    cmd.extend(["-i", str(song_path.resolve()), "-t", f"{duration_s:.3f}", "-ar", str(SR), "-ac", "2", str(orig_slice)])
    subprocess.run(cmd, check=True, capture_output=True)

    has_clean_mr = instrumental_path is not None and instrumental_path.exists()
    if has_clean_mr:
        from h2i.cloud_api import align_clean_instrumental_with_song, estimate_vocals_from_instrumental
        backing_wav, _mr_off = align_clean_instrumental_with_song(
            orig_slice, instrumental_path, out_dir / "guide_backing.wav", search_start_s=start_s, sr=SR,
        )
        vocals_wav = estimate_vocals_from_instrumental(orig_slice, backing_wav, out_dir / "guide_vocals.wav")
    else:
        vocals_wav, backing_wav = separate_song_stems(song_path, out_dir, start_s=start_s, duration_s=duration_s)

    song_key = analyze_song_key_and_grid(backing_wav)
    yv, sr = sf.read(str(vocals_wav), dtype="float32", always_2d=False)
    if yv.ndim > 1:
        yv = np.mean(yv, axis=1)
    total_ms = int(round(len(yv) * 1000 / sr))

    raw_phrases: list[tuple[int, int, str]] = []
    if use_whisper:
        segs = _transcribe_wav_isolated(orig_slice, language=language)
        for seg in segs:
            words = seg.get("words") or []
            if not words:
                if seg["e"] - seg["s"] >= 300 and seg["text"]:
                    raw_phrases.append((seg["s"], seg["e"], seg["text"]))
                continue
            # Split long Whisper segments cleanly at pauses >= 220ms or > 2.3s into crisp musical lyric slots!
            cur_w: list[dict] = []
            for w in words:
                if cur_w and ((w["s"] - cur_w[-1]["e"] >= 220) or (w["e"] - cur_w[0]["s"] > 2300)):
                    txt = " ".join(x["w"] for x in cur_w).strip()
                    if cur_w[-1]["e"] - cur_w[0]["s"] >= 280 and txt:
                        raw_phrases.append((cur_w[0]["s"], cur_w[-1]["e"], txt))
                    cur_w = [w]
                else:
                    cur_w.append(w)
            if cur_w:
                txt = " ".join(x["w"] for x in cur_w).strip()
                if cur_w[-1]["e"] - cur_w[0]["s"] >= 280 and txt:
                    raw_phrases.append((cur_w[0]["s"], cur_w[-1]["e"], txt))

    # Merge energy-based vocal regions missed by Whisper so no loud chorus hook goes unmapped!
    rms_regions = _fallback_rms_vocal_slots(yv, sr, total_ms)
    if not raw_phrases:
        raw_phrases = rms_regions
    else:
        for rs, re_ms, rtxt in rms_regions:
            overlaps = any(not (re_ms < ps + 120 or rs > pe - 120) for ps, pe, _ in raw_phrases)
            if not overlaps and (re_ms - rs) >= 500:
                raw_phrases.append((rs, re_ms, rtxt))
        raw_phrases.sort(key=lambda x: x[0])

    # Build typed LyricSlot list, filtering silent noise
    slots: list[LyricSlot] = []
    for i, (s_ms, e_ms, txt) in enumerate(raw_phrases, start=1):
        s_cl = max(0, s_ms)
        e_cl = min(total_ms, e_ms)
        if e_cl - s_cl < 260:
            continue
        midi_n, f0_hz, rms_db = _measure_vocal_pitch_and_rms(yv, sr, s_cl, e_cl)
        if rms_db < -34.0:
            continue
        slots.append(LyricSlot(
            slot_id=f"slot_{len(slots)+1:02d}",
            start_ms=s_cl,
            end_ms=e_cl,
            duration_ms=e_cl - s_cl,
            text=txt,
            syllables=count_syllables(txt),
            median_midi=midi_n,
            f0_hz=f0_hz,
            rms_db=rms_db,
        ))

    lmap = SongLyricMap(
        song_path=str(song_path.resolve()),
        vocals_wav=str(vocals_wav.resolve()),
        backing_wav=str(backing_wav.resolve()),
        original_slice_wav=str(orig_slice.resolve()),
        has_clean_instrumental=has_clean_mr,
        duration_ms=total_ms,
        bpm=song_key.bpm,
        key_label=song_key.key_label,
        scale_pitch_classes=song_key.scale_pitch_classes,
        beats_ms=song_key.beats_ms,
        slots=slots,
    )
    (out_dir / "song_lyric_map.json").write_text(lmap.model_dump_json(indent=2), encoding="utf-8")
    del yv
    gc.collect()
    return lmap


def build_catchphrase_catalog(bank: ClipBank, max_entries: int = 16) -> list[CatchphraseEntry]:
    """Convert an analyzed ClipBank into a clean CatchphraseEntry list for LyricSlotDirector."""
    smap = {s.id: Path(s.path).name for s in bank.sources}
    cands = [c for c in bank.clips if c.duration_ms >= 350 and c.text and not c.text.startswith(("vowel_", "percussion_"))]
    if not cands:
        cands = [c for c in bank.clips if c.duration_ms >= 300]
    cands.sort(key=lambda c: (-c.rms_db, -c.f0_confidence))
    out: list[CatchphraseEntry] = []
    seen_spans: set[tuple[str, int]] = set()
    for c in cands:
        bucket = (c.source_id, c.start_ms // 500)
        if bucket in seen_spans:
            continue
        seen_spans.add(bucket)
        out.append(CatchphraseEntry(
            id=c.id,
            source_id=c.source_id,
            source_name=smap.get(c.source_id, c.source_id),
            clip_start_ms=c.start_ms,
            clip_end_ms=c.end_ms,
            duration_ms=c.duration_ms,
            text=c.text,
            syllables=count_syllables(c.text),
            f0_hz=c.f0_hz,
            energy_label="high" if c.rms_db > -15.0 else "medium",
        ))
        if len(out) >= max_entries:
            break
    return out


def _direct_deterministic(
    song_map: SongLyricMap,
    catchphrases: list[CatchphraseEntry],
    user_intent: str = "",
) -> ParodyScript:
    """Zero-API deterministic director: keeps 1st setup line as original singer, substitutes hooks by syllable/duration fit + speaker diversity."""
    assignments: list[SlotAssignment] = []
    used_count: dict[str, int] = {c.id: 0 for c in catchphrases}
    last_src = ""

    for idx, sl in enumerate(song_map.slots):
        # JFF Comedy Contrast Rule: keep Slot 1 (and every 5th quiet bridge slot if >6 slots) as ORIGINAL SINGER
        # so the listener locks onto the famous song before the hilarious meme punchline hits!
        if (idx == 0 and len(song_map.slots) >= 4) or sl.duration_ms < 680:
            assignments.append(SlotAssignment(
                slot_id=sl.slot_id,
                action="keep_original",
                rationale="Keep original singer for song recognition / call-and-response breathing room.",
            ))
            continue
        # Score every catchphrase by syllable fit + duration fit + speaker diversity
        best_c = catchphrases[0]
        best_score = -1e9
        for c in catchphrases:
            dur_ratio = c.duration_ms / max(300.0, float(sl.duration_ms))
            # Prefer clips that naturally fit inside or close to the lyric slot without extreme time-warping!
            dur_pen = abs(np.log(max(0.25, min(4.0, dur_ratio)))) * 3.0
            syl_pen = abs(c.syllables - sl.syllables) * 0.45
            rep_pen = used_count[c.id] * 2.2
            same_src_pen = 1.6 if c.source_id == last_src else 0.0
            score = 10.0 - dur_pen - syl_pen - rep_pen - same_src_pen
            if score > best_score:
                best_score = score
                best_c = c

        used_count[best_c.id] += 1
        last_src = best_c.source_id
        # Natural spoken catchphrases stay crisp & musical with Rubber Band R3 preserve_contour (<= +/-2.8st)
        pm: Literal["follow_guide", "preserve_contour", "none"] = "preserve_contour"
        assignments.append(SlotAssignment(
            slot_id=sl.slot_id,
            action="substitute",
            catchphrase_id=best_c.id,
            pitch_mode=pm,
            caption_override=best_c.text,
            rationale=f"Matched {best_c.syllables}-syl '{best_c.text}' ({best_c.duration_ms}ms) -> '{sl.text}' ({sl.duration_ms}ms).",
        ))

    return ParodyScript(
        title=f"Lyric Parody on {Path(song_map.song_path).stem}",
        concept=user_intent or "JFF-style famous song lyric substitution: original setup + meme catchphrase hooks.",
        assignments=assignments,
    )


def direct_lyric_parody(
    song_map: SongLyricMap,
    catchphrases: list[CatchphraseEntry],
    user_intent: str = "",
    use_llm: bool = True,
) -> ParodyScript:
    """Automatic Comedy & Musical Director (LLM + deterministic fallback). No manual user intent required!"""
    if not catchphrases or not song_map.slots:
        return ParodyScript(title="Empty Parody", concept="No slots or catchphrases found.", assignments=[])

    if use_llm:
        from h2i.cloud_api import call_sota_director_json
        slots_brief = [
            {"slot_id": s.slot_id, "t": f"{s.start_ms}-{s.end_ms}ms", "dur_ms": s.duration_ms, "syl": s.syllables, "lyric": s.text, "midi": s.median_midi}
            for s in song_map.slots
        ]
        cp_brief = [
            {"id": c.id, "src": c.source_name, "dur_ms": c.duration_ms, "syl": c.syllables, "text": c.text, "f0_hz": c.f0_hz}
            for c in catchphrases
        ]
        prompt = (
            "You are a viral Korean/Global music-video parody editor like JFF (제프프 '황정민 - Kitsch', '성기훈 - 얼음', '곡성 리믹스').\n"
            "Map human catchphrases onto the famous song's exact sung lyric slots so listeners feel the people are REALLY singing the hit song!\n"
            f"Song BPM={song_map.bpm}, Key={song_map.key_label}. Optional user intent: {user_intent or '(auto — maximize phonetic/rhythmic comedy contrast!)'}\n"
            f"SONG LYRIC SLOTS:\n{json.dumps(slots_brief, ensure_ascii=False)}\n"
            f"HUMAN CATCHPHRASES:\n{json.dumps(cp_brief, ensure_ascii=False)}\n"
            "DIRECTOR RULES:\n"
            "1. Keep 1-2 short setup lines as action='keep_original' (e.g. slot_01) so the hit song is instantly recognizable, then substitute 70-85% of the remaining slots — especially the chorus hooks — with hilarious fitting catchphrases!\n"
            "2. Match DURATION & SYLLABLES tightly (never cram a 2000ms line into a 600ms slot!).\n"
            "3. Rotate across ALL different speakers/sources (diverse cast, comedic call-and-response story arc).\n"
            "4. pitch_mode: use 'preserve_contour' (gentle Rubber Band R3 chord matching, ZERO metallic artifacts!) or 'none' for raw comedic shouts.\n"
            "Return ONLY compact valid JSON (keep each rationale under 15 words): {\"title\": \"...\", \"concept\": \"...\", \"assignments\": [{\"slot_id\": \"slot_01\", \"action\": \"keep_original|substitute\", \"catchphrase_id\": \"...|null\", \"pitch_mode\": \"preserve_contour|none\", \"caption_override\": \"...|null\", \"rationale\": \"...\"}]}"
        )
        parsed_dict = call_sota_director_json(prompt, prefer_model=None, max_tokens=3200)
        if parsed_dict and isinstance(parsed_dict.get("assignments"), list):
            try:
                # Sanitize null pitch_mode on keep_original slots before Pydantic validation
                for item in parsed_dict["assignments"]:
                    if isinstance(item, dict) and item.get("pitch_mode") not in ("follow_guide", "preserve_contour", "none"):
                        item["pitch_mode"] = "preserve_contour"
                parsed = ParodyScript.model_validate(parsed_dict)
                valid_cp = {c.id for c in catchphrases}
                valid_slots = {s.slot_id for s in song_map.slots}
                cleaned: list[SlotAssignment] = []
                for a in parsed.assignments:
                    if a.slot_id not in valid_slots:
                        continue
                    if a.action == "substitute" and a.catchphrase_id not in valid_cp:
                        a.action = "keep_original"
                        a.catchphrase_id = None
                    cleaned.append(a)
                if any(a.action == "substitute" for a in cleaned):
                    parsed.assignments = cleaned
                    return parsed
            except Exception:
                pass
    return _direct_deterministic(song_map, catchphrases, user_intent=user_intent)


def compose_lyric_parody_edl(
    song_map: SongLyricMap,
    sources: list[SourceMedia],
    catchphrases: list[CatchphraseEntry],
    script: ParodyScript,
    out_dir: Path,
    aspect_ratio: AspectRatio = "9:16",
    backing_gain_db: float = -3.8,
) -> EDL:
    """Build seamless composite backing (original singer on keep_original, muted on substitute) + full-screen JFF EDL."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Build seamless composite_backing.wav:
    #    - Clean MR mode: crossfade 100% original studio mix (keep_original) <-> 100% clean MR (substitute, 0% vocal bleed!)
    #    - Stem-split mode: MR + (vocals * mask)
    bk, sr_b = sf.read(song_map.backing_wav, dtype="float32", always_2d=True)
    use_orig_xfade = song_map.has_clean_instrumental and bool(song_map.original_slice_wav and Path(song_map.original_slice_wav).exists())
    top_path = song_map.original_slice_wav if use_orig_xfade else song_map.vocals_wav
    vc, _ = sf.read(str(top_path), dtype="float32", always_2d=True)
    n = min(len(bk), len(vc))
    bk = bk[:n]
    vc = vc[:n]
    if vc.shape[1] == 1:
        vc = np.repeat(vc, 2, axis=1)
    if bk.shape[1] == 1:
        bk = np.repeat(bk, 2, axis=1)

    slot_by_id = {s.slot_id: s for s in song_map.slots}
    cp_by_id = {c.id: c for c in catchphrases}

    sorted_assigns = sorted(
        [a for a in script.assignments if a.slot_id in slot_by_id],
        key=lambda a: slot_by_id[a.slot_id].start_ms,
    )
    planned_events: list[tuple[SlotAssignment, LyricSlot, CatchphraseEntry, int, int]] = []
    last_end_ms = 0
    for idx_a, a in enumerate(sorted_assigns):
        sl = slot_by_id[a.slot_id]
        if a.action != "substitute":
            continue
        cp = cp_by_id.get(a.catchphrase_id or "")
        if cp is None:
            continue
        src_obj = next((s for s in sources if s.id == cp.source_id), None)
        p_off = detect_p_center_offset_ms(src_obj.audio_path, cp.clip_start_ms, cp.clip_end_ms) if src_obj else 0
        raw_t0 = sl.start_ms
        if song_map.beats_ms:
            nb = min(song_map.beats_ms, key=lambda b: abs(b - raw_t0))
            if abs(nb - raw_t0) <= 180:
                raw_t0 = nb
        t0 = max(last_end_ms + 30, max(0, raw_t0 - p_off))
        next_starts = [slot_by_id[na.slot_id].start_ms for na in sorted_assigns[idx_a + 1 :] if na.slot_id in slot_by_id]
        next_bound = (min(next_starts) - 25) if next_starts else (song_map.duration_ms - 20)
        desired_end = max(sl.end_ms, t0 + cp.duration_ms + 35)
        if next_bound - t0 < cp.duration_ms:
            if idx_a + 1 < len(sorted_assigns) and sorted_assigns[idx_a + 1].action == "substitute":
                next_bound = min(song_map.duration_ms - 20, desired_end)
            else:
                continue
        t1 = min(song_map.duration_ms - 20, next_bound, desired_end)
        if t1 - t0 < cp.duration_ms:
            continue
        planned_events.append((a, sl, cp, t0, t1))
        last_end_ms = t1

    voc_mask = np.ones(n, dtype=np.float32)
    fade_n = int(sr_b * 0.045)
    for _a, sl, _cp, t0, t1 in planned_events:
        w0 = max(0, min(sl.start_ms, t0) - 45)
        w1 = min(song_map.duration_ms, max(sl.end_ms, t1) + 65)
        i0 = max(0, int(w0 * sr_b / 1000))
        i1 = min(n, int(w1 * sr_b / 1000))
        voc_mask[i0:i1] = 0.0
        fo_s = max(0, i0 - fade_n)
        if i0 > fo_s:
            voc_mask[fo_s:i0] = np.minimum(voc_mask[fo_s:i0], np.linspace(1.0, 0.0, i0 - fo_s, dtype=np.float32))
        fi_e = min(n, i1 + fade_n)
        if fi_e > i1:
            voc_mask[i1:fi_e] = np.minimum(voc_mask[i1:fi_e], np.linspace(0.0, 1.0, fi_e - i1, dtype=np.float32))

    if use_orig_xfade:
        comp = vc * voc_mask[:, None] + bk * (1.0 - voc_mask[:, None])
    else:
        comp = bk + (vc * 0.88) * voc_mask[:, None]
    pk = float(np.max(np.abs(comp)) + 1e-9)
    if pk > 0.94:
        comp = comp * (0.94 / pk)
    comp_path = out_dir / "composite_backing.wav"
    sf.write(str(comp_path), comp, sr_b, subtype="PCM_16")
    del bk, vc, comp
    gc.collect()

    # 2) Build full-screen JFF lead events with exact octave-folded melody targeting + karaoke setup captions
    lead_events: list[TimelineEvent] = []
    captions: list[Caption] = []
    planned_slot_ids = {sl.slot_id for _, sl, _, _, _ in planned_events}
    for a in sorted_assigns:
        sl = slot_by_id[a.slot_id]
        if a.slot_id not in planned_slot_ids and sl.text and not sl.text.startswith("("):
            captions.append(Caption(start_ms=sl.start_ms, end_ms=sl.end_ms, text=f"♪ {sl.text}", style="karaoke"))

    for ev_i, (a, sl, cp, t0, t1) in enumerate(planned_events, start=1):
        tgt_midi = None
        shift_st = 0.0
        pm = a.pitch_mode
        if pm == "preserve_contour" and cp.f0_hz >= 85.0:
            nat_m = float(hz_to_midi(cp.f0_hz))
            folded = min([sl.median_midi - 24, sl.median_midi - 12, sl.median_midi, sl.median_midi + 12], key=lambda m: abs(m - nat_m))
            if 0.30 <= abs(folded - nat_m) <= 2.6:
                tgt_midi = folded
            elif song_map.scale_pitch_classes:
                cand, dist = nearest_in_key_midi(nat_m, song_map.scale_pitch_classes, prefer_top_n=4)
                if 0.30 <= dist <= 2.6:
                    tgt_midi = cand
                else:
                    pm = "none"
            else:
                pm = "none"
            if tgt_midi is not None:
                # render.py treats pitch_shift_st as the total shift from source_f0_hz; leaving 0.0 cancels target_midi
                shift_st = round(tgt_midi - nat_m, 2)
        elif pm == "preserve_contour":
            pm = "none"  # unvoiced shout: no reliable F0 to retune
        elif pm == "follow_guide":
            tgt_midi = sl.median_midi

        label = a.caption_override or cp.text
        lead_events.append(TimelineEvent(
            id=f"lyr_{ev_i:03d}",
            source_id=cp.source_id,
            clip_id=cp.id,
            clip_start_ms=cp.clip_start_ms,
            clip_end_ms=cp.clip_end_ms,
            timeline_start_ms=t0,
            timeline_end_ms=t1,
            text=label,
            source_f0_hz=cp.f0_hz,
            target_midi=tgt_midi,
            pitch_shift_st=shift_st,
            pitch_mode=pm,
            fit_duration=True,
            gain_db=2.2,
            pan=0.0,
            visual_fx=VisualFX(flip_h=(ev_i % 2 == 0), zoom_punch=1.08),
        ))
        captions.append(Caption(start_ms=t0, end_ms=t1, text=label, style="impact_pop"))
    edl = EDL(
        mode="dialogue_musical",
        bpm=song_map.bpm,
        key=song_map.key_label,
        aspect_ratio=aspect_ratio,
        duration_ms=song_map.duration_ms,
        sources=sources,
        backing_track=BackingTrack(
            type="user",
            path=str(comp_path.resolve()),
            guide_vocals_path=song_map.vocals_wav,
            gain_db=backing_gain_db,
        ),
        tracks=[
            Track(id="lyric_lead", role="phrase", panel=PanelRect(x=0.0, y=0.0, w=1.0, h=1.0), events=lead_events),
        ],
        captions=captions,
    )
    (out_dir / "parody_script.json").write_text(script.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "lyric_parody.h2i.json").write_text(edl.model_dump_json(indent=2), encoding="utf-8")
    return edl
