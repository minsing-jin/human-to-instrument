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
import itertools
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
from h2i.presets import SR, hz_to_midi, midi_to_hz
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
    # delivery="full" only (arranger's choices; the whole utterance is always played uncut)
    offset_ms: int = 0  # start relative to the line's own start; negative = pickup before the beat
    stretch: float = 1.0
    transpose_st: float | None = None  # None = measured fit toward the line's melody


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

# ------------------------------------------------------------------------------
# Sung delivery (JFF style): one catchphrase syllable per note of the original melody
# ------------------------------------------------------------------------------
SUNG_MAX_SHIFT_ST = 3.0  # beyond this, Rubber Band formant shifting starts to sound like a different person


def _guide_f0_track(vocals_wav: str | Path) -> np.ndarray:
    """10ms-frame F0 (Hz, 0 = unvoiced) of the original singer's vocal estimate."""
    y, sr = sf.read(str(vocals_wav), dtype="float64", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    f0, _t = pw.harvest(y, SR, f0_floor=120.0, f0_ceil=1000.0, frame_period=10.0)
    return f0


def _melody_notes(guide_f0: np.ndarray, s_ms: int, e_ms: int, n_notes: int) -> list[tuple[int, int, float | None]]:
    """Segment the original sung line into exactly `n_notes` notes: (start_ms, end_ms, median_midi).

    Voiced runs split on gaps and >1.6 st pitch jumps; then the shortest notes merge into neighbours (or the
    longest split) until the count matches the catchphrase syllable count. Each note sustains until the next onset.
    """
    a, b = max(0, s_ms // 10), min(len(guide_f0), e_ms // 10)
    f = guide_f0[a:b]
    if len(f) < 4 or n_notes < 1:
        return []
    m = np.where(f > 0, 12.0 * np.log2(np.maximum(f, 1.0) / 440.0) + 69.0, np.nan)
    segs: list[tuple[int, int]] = []
    cur: int | None = None
    for i, v in enumerate(m):
        if np.isnan(v):
            if cur is not None and i - cur >= 4:
                segs.append((cur, i))
            cur = None
            continue
        if cur is None:
            cur = i
        elif i - cur >= 6 and abs(v - np.nanmedian(m[cur:i])) > 1.6:
            segs.append((cur, i))
            cur = i
    if cur is not None and len(m) - cur >= 4:
        segs.append((cur, len(m)))
    if not segs:
        return []
    while len(segs) > n_notes:
        k = min(range(len(segs)), key=lambda i: segs[i][1] - segs[i][0])
        if k == 0:
            j = 1
        elif k == len(segs) - 1:
            j = k - 1
        else:
            j = k - 1 if segs[k - 1][1] - segs[k - 1][0] < segs[k + 1][1] - segs[k + 1][0] else k + 1
        lo, hi = min(k, j), max(k, j)
        segs[lo:hi + 1] = [(segs[lo][0], segs[hi][1])]
    while len(segs) < n_notes:
        k = max(range(len(segs)), key=lambda i: segs[i][1] - segs[i][0])
        s, e = segs[k]
        if e - s < 8:
            break
        mid = (s + e) // 2
        segs[k:k + 1] = [(s, mid), (mid, e)]
    out: list[tuple[int, int, float | None]] = []
    for i, (s, e) in enumerate(segs):
        end = segs[i + 1][0] if i + 1 < len(segs) else e
        vals = m[s:e]
        med = float(np.nanmedian(vals)) if np.any(~np.isnan(vals)) else None
        out.append(((a + s) * 10, (a + end) * 10, med))
    return out


def _split_syllables(audio_path: str | Path, c0_ms: int, c1_ms: int, n: int) -> list[tuple[int, int, float | None]]:
    """Cut a catchphrase clip into `n` syllables at the deepest energy valleys: (start_ms, end_ms, median_midi).

    Short-syllable F0 can jump an octave, so a syllable more than 9 st from the median of the other syllables'
    pitch is folded by octaves toward it (the whole-clip F0 is not used: one octave error there would move every note).
    """
    y, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    seg = y[int(c0_ms * sr / 1000): int(c1_ms * sr / 1000)]
    hop = int(sr * 0.005)
    win = int(sr * 0.02)
    env = np.convolve(np.abs(seg), np.ones(win, dtype=np.float32) / win, mode="same")[::hop]
    # Trim leading/trailing silence so cuts are distributed over the voiced span only
    on = np.where(env >= 0.12 * float(np.max(env) + 1e-9))[0]
    lo_f, hi_f = (int(on[0]), int(on[-1]) + 1) if len(on) else (0, len(env))
    # One cut per syllable boundary: the deepest valley within ±35% of a syllable around each evenly spaced boundary
    # (a pure "deepest valley" pick lands every cut inside one long pause and leaves 50ms vs 1s pieces)
    span = max(1, hi_f - lo_f)
    cuts: list[int] = []
    for j in range(1, n):
        ideal = lo_f + span * j / n
        w = max(2, int(0.35 * span / n))
        a_, b_ = max(lo_f + 1, int(ideal - w)), min(hi_f - 1, int(ideal + w) + 1)
        if b_ <= a_:
            cuts.append(int(ideal))
            continue
        cuts.append(a_ + int(np.argmin(env[a_:b_])))
    bounds_ms = [lo_f * 5] + sorted(c * 5 for c in cuts) + [min(c1_ms - c0_ms, hi_f * 5 + 40)]
    out: list[tuple[int, int, float | None]] = []
    for i in range(n):
        s_ms, e_ms = c0_ms + bounds_ms[i], c0_ms + bounds_ms[i + 1]
        piece = y[int(s_ms * sr / 1000): int(e_ms * sr / 1000)].astype(np.float64)
        midi: float | None = None
        if len(piece) >= int(sr * 0.04):
            f0, _t = pw.harvest(piece, sr, f0_floor=75.0, f0_ceil=800.0, frame_period=5.0)
            v = f0[f0 > 0]
            if len(v) >= 4 and len(v) >= 0.2 * len(f0):
                midi = float(hz_to_midi(float(np.median(v))))
        out.append((s_ms, e_ms, midi))
    pitched = [m for _, _, m in out if m is not None]
    if len(pitched) >= 2:
        ref = float(np.median(pitched))
        out = [(s, e, m if (m is None or abs(m - ref) <= 9.0) else ref + ((m - ref + 6.0) % 12.0 - 6.0)) for s, e, m in out]
    return out


def _sung_target(note_midi: float, syl_midi: float, scale_pcs: list[int]) -> tuple[int, float]:
    """Where a syllable should land for a melody note: (target_midi, shift_st from the syllable's pitch).

    The melody note is moved to the syllable's octave. If that is still more than SUNG_MAX_SHIFT_ST away, the
    syllable instead lands on the closest in-key note within reach, so it never sits between notes.
    """
    tgt = note_midi + 12.0 * round((syl_midi - note_midi) / 12.0)
    if abs(tgt - syl_midi) <= SUNG_MAX_SHIFT_ST:
        tgt_i = int(round(tgt))
        return tgt_i, round(tgt_i - syl_midi, 2)
    allowed = set(scale_pcs[:5]) if scale_pcs else set(range(12))
    lo, hi = int(np.ceil(syl_midi - SUNG_MAX_SHIFT_ST)), int(np.floor(syl_midi + SUNG_MAX_SHIFT_ST))
    cands = [c for c in range(lo, hi + 1) if c % 12 in allowed] or list(range(lo, hi + 1))
    tgt_i = min(cands, key=lambda c: abs(c - tgt))
    return tgt_i, round(tgt_i - syl_midi, 2)


# ------------------------------------------------------------------------------
# Full-utterance delivery: the catchphrase is said whole, an arranger places it on the melody line
# ------------------------------------------------------------------------------
FULL_STRETCH = (0.85, 1.2)


def _loud_onset_ms(audio_path: str | Path, c0_ms: int, c1_ms: int) -> int:
    """Delay from the clip start to its first strong sound (soft "엄..." / "아..." lead-ins become a pickup)."""
    y, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    seg = y[int(c0_ms * sr / 1000): int(c1_ms * sr / 1000)]
    hop = max(1, sr // 100)
    env = [float(np.sqrt(np.mean(seg[i:i + hop] ** 2))) for i in range(0, len(seg) - hop, hop)]
    if not env or max(env) <= 0:
        return 0
    return next(i for i, v in enumerate(env) if v >= 0.3 * max(env)) * 10


def _whole_phrase_transpose(cp: CatchphraseEntry, sl: LyricSlot) -> float | None:
    """Semitones that move the utterance's median pitch toward the line's melody (octave-folded, capped).

    One shift for the whole utterance, so the speaker's intonation survives. None for unvoiced shouts.
    """
    if cp.f0_hz <= 0:
        return None
    diff = (sl.median_midi - float(hz_to_midi(cp.f0_hz)) + 6.0) % 12.0 - 6.0
    return round(float(np.clip(diff, -SUNG_MAX_SHIFT_ST, SUNG_MAX_SHIFT_ST)), 2)


def measure_fit(song_map: SongLyricMap, catchphrases: list[CatchphraseEntry], max_overflow_ms: int = 250) -> list[dict]:
    """Per lyric line, the catchphrases that can be said whole in it, with the numbers the arranger decides on."""
    starts = sorted(s.start_ms for s in song_map.slots)
    table: list[dict] = []
    for sl in song_map.slots:
        room = next((t for t in starts if t > sl.start_ms), song_map.duration_ms) - sl.start_ms
        fits = []
        for c in catchphrases:
            stretch = float(np.clip(sl.duration_ms / max(1, c.duration_ms), *FULL_STRETCH))
            overflow = int(round(c.duration_ms * stretch)) - room
            if overflow > max_overflow_ms:
                continue
            fits.append({
                "id": c.id,
                "stretch": round(stretch, 2),
                "fills": round(c.duration_ms * stretch / max(1, sl.duration_ms), 2),
                "overflow_ms": max(0, overflow),
                "transpose_st": _whole_phrase_transpose(c, sl),
            })
        table.append({"slot_id": sl.slot_id, "start_ms": sl.start_ms, "dur_ms": sl.duration_ms, "room_ms": room, "lyric": sl.text, "fits": fits})
    return table


def _caption_prefix(text: str, k: int, n: int) -> str:
    """First k of n syllables of a caption (Hangul syllables / words), so subtitles build up with each sung note."""
    if k >= n:
        return text
    units = re.findall(r"[가-힣]|[A-Za-z0-9]+|[^\s가-힣A-Za-z0-9]+|\s+", text)
    out, count = [], 0
    for u in units:
        if re.fullmatch(r"[가-힣]|[A-Za-z0-9]+", u):
            if count == k:
                break
            count += 1
        out.append(u)
    return "".join(out).rstrip() + "-"

def _beat_cut_broll(
    lead_events: list[TimelineEvent],
    song_map: SongLyricMap,
    sources: list[SourceMedia],
    catchphrases: list[CatchphraseEntry],
    face_crop: dict[str, tuple[float, float, float, float] | None],
) -> list[TimelineEvent]:
    """Visual-only (audio=False) reaction cuts on every beat where no sung note plays, rotating through all speakers.

    In JFF edits the screen never rests: while the original singer or the MR carries the bar, faces of the cast
    keep cutting on the beat. Each cut shows the opening frames of a different catchphrase clip.
    """
    if not song_map.beats_ms or not catchphrases:
        return []
    busy = sorted((e.timeline_start_ms, e.timeline_end_ms) for e in lead_events)
    beats = [b for b in song_map.beats_ms if b < song_map.duration_ms - 120]
    if beats and beats[0] > 120:
        beats.insert(0, 0)  # cover the intro before the first detected beat too
    rot = sorted(catchphrases, key=lambda c: c.source_id)
    src_ids = {s.id for s in sources}
    out: list[TimelineEvent] = []
    j = 0
    for i, b0 in enumerate(beats):
        b1 = beats[i + 1] if i + 1 < len(beats) else song_map.duration_ms
        if any(s < b1 - 40 and e > b0 + 40 for s, e in busy):
            continue
        cp = rot[j % len(rot)]
        j += 1
        if cp.source_id not in src_ids:
            continue
        dur = b1 - b0
        out.append(TimelineEvent(
            id=f"broll_{i:03d}",
            source_id=cp.source_id,
            clip_id=cp.id,
            clip_start_ms=cp.clip_start_ms,
            clip_end_ms=min(cp.clip_end_ms, cp.clip_start_ms + dur),
            timeline_start_ms=b0,
            timeline_end_ms=b1,
            text="",
            pitch_mode="none",
            audio=False,
            visual_fx=VisualFX(flip_h=(j % 2 == 0), zoom_punch=1.12 if j % 4 == 1 else 1.04, crop=face_crop.get(cp.id)),
        ))
    return out

def _gap_fill_broll(
    lead_events: list[TimelineEvent],
    duration_ms: int,
    sources: list[SourceMedia],
    catchphrases: list[CatchphraseEntry],
    face_crop: dict[str, tuple[float, float, float, float] | None],
) -> list[TimelineEvent]:
    """Visual-only cuts over every gap between lines, so the screen is never black. No mirroring (burned-in text)."""
    src_ids = {s.id for s in sources}
    by_src: dict[str, list[CatchphraseEntry]] = {}
    for c in catchphrases:
        if c.source_id in src_ids:
            by_src.setdefault(c.source_id, []).append(c)
    if not by_src:
        return []
    # one speaker after another
    rot = [c for group in itertools.zip_longest(*by_src.values()) for c in group if c is not None]
    out: list[TimelineEvent] = []
    cursor = 0
    for start, end in sorted((e.timeline_start_ms, e.timeline_end_ms) for e in lead_events) + [(duration_ms, duration_ms)]:
        while start - cursor > 25:
            dur = start - cursor if start - cursor < 900 else 450
            cp = rot[len(out) % len(rot)]
            out.append(TimelineEvent(
                id=f"broll_{len(out):03d}", source_id=cp.source_id, clip_id=cp.id,
                clip_start_ms=cp.clip_start_ms, clip_end_ms=min(cp.clip_end_ms, cp.clip_start_ms + dur),
                timeline_start_ms=cursor, timeline_end_ms=cursor + dur, text="", pitch_mode="none", audio=False,
                visual_fx=VisualFX(zoom_punch=1.1 if len(out) % 3 == 0 else 1.02, crop=face_crop.get(cp.id)),
            ))
            cursor += dur
        cursor = max(cursor, end)
    return out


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
    delivery: Literal["phrase", "sung", "full"] = "phrase",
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
        if delivery == "full":
            prompt = (
                "You arrange a JFF(제프프)-style Korean meme music video: real people say their catchphrases over a famous song so it feels sung.\n"
                "Every catchphrase is always played WHOLE and uncut. You decide which line gets which phrase, when it starts and how it is tuned.\n"
                f"Song BPM={song_map.bpm}, Key={song_map.key_label}, beats_ms={song_map.beats_ms}. User intent: {user_intent or '(auto)'}\n"
                f"CATCHPHRASES: {json.dumps(cp_brief, ensure_ascii=False)}\n"
                f"MEASURED FIT per lyric line (only phrases that fit are listed): {json.dumps(measure_fit(song_map, catchphrases), ensure_ascii=False)}\n"
                "Rules: keep the first line as keep_original so the song is recognizable. Pick only ids listed in that line's fits. "
                "Prefer fills near 1.0 and small |transpose_st|; transpose_st=null is an unvoiced shout, use it as a rhythmic punchline only. "
                "Leave breathing room, build a call-and-response between different people, repeat a hook for comedy but not back to back more than twice. "
                "A line with much spare room may hold a second assignment with the same slot_id and a later offset_ms (echo/response).\n"
                "Return ONLY JSON: {\"title\": \"...\", \"concept\": \"...\", \"assignments\": [{\"slot_id\": \"slot_01\", "
                "\"action\": \"keep_original|substitute\", \"catchphrase_id\": \"...|null\", \"offset_ms\": 0, \"stretch\": 1.0, "
                "\"transpose_st\": 0.0, \"rationale\": \"<12 words\"}]}"
            )
        parsed_dict = call_sota_director_json(prompt, max_tokens=3200)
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
    delivery: Literal["phrase", "sung", "full"] = "phrase",
) -> EDL:
    """Build seamless composite backing (original singer on keep_original, muted on substitute) + full-screen JFF EDL.

    delivery="phrase": each catchphrase is dropped whole into its lyric slot (spoken, gently key-matched).
    delivery="sung":   JFF style. Each catchphrase is split into syllables and every syllable is retimed and
                       retuned onto one note of the original singer's melody in that slot (from song_map.vocals_wav).
    delivery="full":   every catchphrase is said whole and uncut. The arranger's offset/stretch/transpose place it;
                       a line that cannot hold its phrase without overlap is dropped, never truncated.
    """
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
        key=lambda a: (slot_by_id[a.slot_id].start_ms, a.offset_ms),
    )
    planned_events: list[tuple[SlotAssignment, LyricSlot, CatchphraseEntry, int, int]] = []
    last_end_ms = 0
    pickups: dict[int, int] = {}  # event start -> lead-in before its accent (full delivery)
    for idx_a, a in enumerate(sorted_assigns):
        sl = slot_by_id[a.slot_id]
        if a.action != "substitute":
            continue
        cp = cp_by_id.get(a.catchphrase_id or "")
        if cp is None:
            continue
        src_obj = next((s for s in sources if s.id == cp.source_id), None)
        p_off = detect_p_center_offset_ms(src_obj.audio_path, cp.clip_start_ms, cp.clip_end_ms) if src_obj else 0
        if delivery == "full":
            dur = int(round(cp.duration_ms * float(np.clip(a.stretch, *FULL_STRETCH))))
            # snap the line to the beat first, so a deliberate pickup/echo offset is not snapped away
            beat = min(song_map.beats_ms, key=lambda b: abs(b - sl.start_ms), default=sl.start_ms)
            anchor = (beat if abs(beat - sl.start_ms) <= 120 else sl.start_ms) + a.offset_ms
            # p-center: the perceived syllable hit, not the file start, lands on the anchor
            if src_obj:
                p_off = max(p_off, _loud_onset_ms(src_obj.audio_path, cp.clip_start_ms, cp.clip_end_ms))
            t0 = max(0, anchor - p_off, last_end_ms + 30 if planned_events else 0)
            if t0 + dur > song_map.duration_ms - 20 or t0 - anchor > 600:
                print(f"[full] dropped '{cp.text}' on {sl.slot_id}: no room to say it whole", file=sys.stderr)
                continue
            pickups[t0] = int(round(p_off * dur / max(1, cp.duration_ms)))
            planned_events.append((a, sl, cp, t0, t0 + dur))
            last_end_ms = t0 + dur
            continue
        raw_t0 = sl.start_ms
        if song_map.beats_ms:
            nb = min(song_map.beats_ms, key=lambda b: abs(b - raw_t0))
            if abs(nb - raw_t0) <= 180:
                raw_t0 = nb
        t0 = max(last_end_ms + 30, max(0, raw_t0 - p_off))
        next_starts = [slot_by_id[na.slot_id].start_ms for na in sorted_assigns[idx_a + 1 :] if na.slot_id in slot_by_id]
        next_bound = (min(next_starts) - 25) if next_starts else (song_map.duration_ms - 20)
        desired_end = max(sl.end_ms, t0 + cp.duration_ms + 35)
        if delivery == "sung":
            # Sung lines follow the original slot exactly; the clip is retimed to fit it
            planned_events.append((a, sl, cp, sl.start_ms, sl.end_ms))
            last_end_ms = sl.end_ms
            continue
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

    src_by_id = {s.id: s for s in sources}
    guide_f0 = _guide_f0_track(song_map.vocals_wav) if delivery == "sung" else None
    # Sung delivery is face-first: frame every catchphrase clip on its speaker (omp vision role; None = keep full frame)
    face_crop: dict[str, tuple[float, float, float, float] | None] = {}
    if delivery != "phrase":
        from h2i.cloud_api import locate_speaker_crop

        panel_aspect = {"9:16": 9 / 16, "1:1": 1.0, "16:9": 16 / 9}[aspect_ratio]
        for c in catchphrases:
            s = src_by_id.get(c.source_id)
            if s is not None and s.has_video:
                face_crop[c.id] = locate_speaker_crop(s.path, (c.clip_start_ms + c.clip_end_ms) // 2, s.width, s.height, panel_aspect)
    ev_n = 0
    for line_i, (a, sl, cp, t0, t1) in enumerate(planned_events, start=1):
        label = a.caption_override or cp.text
        if guide_f0 is not None:
            src_obj = src_by_id.get(cp.source_id)
            notes = _melody_notes(guide_f0, sl.start_ms, sl.end_ms, count_syllables(cp.text)) if src_obj else []
            if notes:
                # Unvoiced shouts (clip F0 = 0) keep their pitch and only follow the rhythm
                sylls = _split_syllables(src_obj.audio_path, cp.clip_start_ms, cp.clip_end_ms, len(notes))
                if cp.f0_hz <= 0:
                    sylls = [(s, e, None) for s, e, _ in sylls]
                for k, ((n0, n1, n_midi), (c0, c1, c_midi)) in enumerate(zip(notes, sylls)):
                    ev_n += 1
                    tgt, shift = None, 0.0
                    if n_midi is not None and c_midi is not None:
                        tgt, shift = _sung_target(n_midi, c_midi, song_map.scale_pitch_classes)
                    lead_events.append(TimelineEvent(
                        id=f"lyr_{line_i:02d}_{k + 1:02d}",
                        source_id=cp.source_id,
                        clip_id=cp.id,
                        clip_start_ms=c0,
                        clip_end_ms=c1,
                        timeline_start_ms=n0,
                        timeline_end_ms=n1,
                        text=label,
                        source_f0_hz=float(midi_to_hz(c_midi)) if c_midi is not None else 0.0,
                        # target is the note actually sung: the melody note in this voice's octave
                        target_midi=tgt,
                        pitch_shift_st=shift,
                        pitch_mode="preserve_contour" if tgt is not None else "none",
                        fit_duration=True,
                        sung_note=True,
                        gain_db=2.2,
                        pan=0.0,
                        # Video punch: face crop, alternate mirror per note, harder zoom on the line's first note
                        visual_fx=VisualFX(flip_h=(k % 2 == 1), zoom_punch=1.16 if k == 0 else 1.06 + 0.02 * (k % 3), crop=face_crop.get(cp.id)),
                    ))
                    # Chop-synced caption: the catchphrase builds up syllable by syllable
                    captions.append(Caption(start_ms=n0, end_ms=n1 if k + 1 < len(notes) else t1, text=_caption_prefix(label, k + 1, len(notes)), style="impact_pop"))
                continue

        tgt_midi = None
        shift_st = 0.0
        pm = a.pitch_mode
        if delivery == "full":
            st = _whole_phrase_transpose(cp, sl) if a.transpose_st is None or cp.f0_hz <= 0 else a.transpose_st
            if st is None or pm == "none":
                pm = "none"
            else:
                nat_m = float(hz_to_midi(cp.f0_hz))
                tgt_midi = int(round(nat_m + float(np.clip(st, -SUNG_MAX_SHIFT_ST, SUNG_MAX_SHIFT_ST))))
                if abs(tgt_midi - nat_m) > SUNG_MAX_SHIFT_ST:  # rounding to a note must not break the cap
                    tgt_midi += 1 if tgt_midi < nat_m else -1
                shift_st = round(tgt_midi - nat_m, 2)
                pm = "preserve_contour"
        elif pm == "preserve_contour" and cp.f0_hz >= 85.0:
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

        ev_n += 1
        lead_events.append(TimelineEvent(
            id=f"lyr_{ev_n:03d}",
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
            exact_shift=delivery == "full",
            pickup_ms=pickups.get(t0, 0),
            gain_db=2.2,
            pan=0.0,
            # full delivery keeps the frame unmirrored: source clips carry burned-in captions
            visual_fx=VisualFX(flip_h=(ev_n % 2 == 0 and delivery != "full"), zoom_punch=1.08, crop=face_crop.get(cp.id)),
        ))
        captions.append(Caption(start_ms=t0, end_ms=t1, text=label, style="impact_pop"))

    if delivery != "phrase" and lead_events:
        if delivery == "full":
            lead_events.extend(_gap_fill_broll(lead_events, song_map.duration_ms, sources, catchphrases, face_crop))
        else:
            lead_events.extend(_beat_cut_broll(lead_events, song_map, sources, catchphrases, face_crop))
        lead_events.sort(key=lambda e: e.timeline_start_ms)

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
