"""Source media ingestion, vowel-core trimming, F0 pitch estimation, and clip bank creation."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
import librosa
import numpy as np
import pyworld as pw
import soundfile as sf

from h2i.presets import SR, hz_to_midi
from h2i.schema import ClipBank, ClipCandidate, MusicAnalysis, SourceMedia


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def probe_media(path: Path) -> dict:
    proc = _run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ])
    return json.loads(proc.stdout)


def extract_audio_wav(src: Path, out_wav: Path, sr: int = SR) -> Path:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-y", "-i", str(src),
        "-vn", "-ac", "1", "-ar", str(sr), "-acodec", "pcm_s16le",
        str(out_wav),
    ])
    return out_wav


def extract_thumbnail(src: Path, time_ms: int, out_jpg: Path) -> str | None:
    try:
        out_jpg.parent.mkdir(parents=True, exist_ok=True)
        _run([
            "ffmpeg", "-y", "-ss", f"{time_ms / 1000.0:.3f}",
            "-i", str(src), "-vframes", "1", "-vf", "scale=240:-1",
            "-q:v", "5", str(out_jpg),
        ])
        return str(out_jpg)
    except Exception:
        return None


def _estimate_f0_pyworld(y: np.ndarray, sr: int = SR) -> tuple[float, float]:
    """Return (median_voiced_f0_hz, voiced_stability_confidence)."""
    if len(y) < int(sr * 0.04):
        return 0.0, 0.0
    y64 = y.astype(np.float64)
    # DIO + StoneMask is fast and accurate for short human clips
    f0_raw, t = pw.dio(y64, sr, f0_floor=75.0, f0_ceil=700.0, frame_period=5.0)
    f0 = pw.stonemask(y64, f0_raw, t, sr)
    voiced = f0[f0 > 0]
    if len(voiced) < 3:
        return 0.0, 0.0
    med = float(np.median(voiced))
    voiced_ratio = float(len(voiced) / max(1, len(f0)))
    # Stability: lower IQR in semitones = cleaner melodic vowel
    st_spread = float(np.percentile(12.0 * np.log2(voiced / med), 75) - np.percentile(12.0 * np.log2(voiced / med), 25))
    stability = float(np.clip(1.0 - st_spread / 6.0, 0.0, 1.0))
    confidence = float(np.clip(0.55 * voiced_ratio + 0.45 * stability, 0.0, 1.0))
    return med, confidence


def _find_vowel_core(y: np.ndarray, sr: int = SR) -> tuple[int, int]:
    """Trim leading/trailing breath & silence to tight 5ms acoustic attack & release."""
    hop = int(sr * 0.005)
    frame_len = int(sr * 0.020)
    if len(y) <= frame_len:
        return 0, int(len(y) * 1000 / sr)
    rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop, center=False)[0]
    if len(rms) == 0 or float(np.max(rms)) < 1e-5:
        return 0, int(len(y) * 1000 / sr)
    peak = float(np.max(rms))
    # Tight attack threshold (-18 dB from segment peak) so beat onset snaps cleanly
    thresh_start = peak * 0.14
    thresh_end = peak * 0.10
    above_start = np.where(rms >= thresh_start)[0]
    above_end = np.where(rms >= thresh_end)[0]
    if len(above_start) == 0:
        return 0, int(len(y) * 1000 / sr)
    s_idx = int(above_start[0])
    e_idx = int(above_end[-1]) + 1
    s_ms = max(0, s_idx * 5)
    e_ms = min(int(len(y) * 1000 / sr), max(s_ms + 45, e_idx * 5 + 15))
    return s_ms, e_ms


def _segment_audio(y: np.ndarray, sr: int = SR) -> list[tuple[int, int]]:
    """Segment speech/sound into candidate phrases, vowels, and percussive hits."""
    segments: list[tuple[int, int]] = []
    # 1) Non-silent intervals (phrase level)
    intervals = librosa.effects.split(y, top_db=26, frame_length=1024, hop_length=256)
    for s_samp, e_samp in intervals:
        dur_ms = int((e_samp - s_samp) * 1000 / sr)
        if dur_ms < 45:
            continue
        s_ms = int(s_samp * 1000 / sr)
        e_ms = int(e_samp * 1000 / sr)
        if dur_ms <= 2200:
            segments.append((s_ms, e_ms))
        # Sub-split longer phrases on strong onsets to get crisp syllables/vowels/hits
        if dur_ms >= 320:
            sub = y[s_samp:e_samp]
            onsets = librosa.onset.onset_detect(
                y=sub, sr=sr, hop_length=256, backtrack=True, delta=0.14, wait=6
            )
            onset_ms = [s_ms + int(o * 256 * 1000 / sr) for o in onsets]
            bounds = sorted(set([s_ms] + [o for o in onset_ms if s_ms + 55 < o < e_ms - 55] + [e_ms]))
            for a, b in zip(bounds[:-1], bounds[1:]):
                if 50 <= (b - a) <= 900:
                    segments.append((a, b))

    # Deduplicate near-identical segments
    dedup: list[tuple[int, int]] = []
    for seg in sorted(segments):
        if not any(abs(seg[0] - d[0]) < 35 and abs(seg[1] - d[1]) < 35 for d in dedup):
            dedup.append(seg)
    return dedup


_WHISPER_MODEL = None


def _try_transcribe_speech(wav_path: Path) -> tuple[list[dict], list[tuple[int, int, str]]]:
    """Optional faster-whisper transcription returning (words, natural_phrases)."""
    global _WHISPER_MODEL
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except Exception:
        return [], []
    try:
        if _WHISPER_MODEL is None:
            _WHISPER_MODEL = WhisperModel("base", device="cpu", compute_type="int8")
        segs, _ = _WHISPER_MODEL.transcribe(str(wav_path), word_timestamps=True, vad_filter=True)
        words: list[dict] = []
        phrases: list[tuple[int, int, str]] = []
        for seg in segs:
            txt = (seg.text or "").strip()
            s_ms = int(seg.start * 1000)
            e_ms = int(seg.end * 1000)
            if txt and 220 <= (e_ms - s_ms) <= 3200:
                phrases.append((s_ms, e_ms, txt))
            for w in getattr(seg, "words", None) or []:
                wt = (w.word or "").strip()
                if wt:
                    words.append({
                        "start_ms": int(w.start * 1000),
                        "end_ms": int(w.end * 1000),
                        "text": wt,
                    })
            # Also carve punchy 2-4 word sub-clauses (0.5s - 1.8s) ideal for rap bars
            seg_words = [w for w in (getattr(seg, "words", None) or []) if (w.word or "").strip()]
            i = 0
            while i < len(seg_words):
                ws = int(seg_words[i].start * 1000)
                j = i
                while j + 1 < len(seg_words) and (int(seg_words[j + 1].end * 1000) - ws) <= 1450:
                    j += 1
                we = int(seg_words[j].end * 1000)
                sub_txt = " ".join((w.word or "").strip() for w in seg_words[i: j + 1]).strip()
                if sub_txt and 320 <= (we - ws) <= 1650:
                    phrases.append((ws, we, sub_txt))
                i = j + 1
        return words, phrases
    except Exception:
        return [], []

def analyze_reference_music(music_path: Path, work_dir: Path) -> MusicAnalysis:
    wav = extract_audio_wav(music_path, work_dir / f"ref_music_{music_path.stem}.wav")
    y, sr = librosa.load(str(wav), sr=SR, mono=True)
    dur_ms = int(len(y) * 1000 / sr)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=512)
    bpm = float(np.atleast_1d(tempo)[0]) if np.size(tempo) > 0 else 120.0
    if bpm < 65:
        bpm *= 2.0
    elif bpm > 185:
        bpm /= 2.0
    beat_times_ms = [int(t * 1000) for t in librosa.frames_to_time(beat_frames, sr=sr, hop_length=512)]

    # Extract quantized lead melody notes on 1/8-note grid using pyworld F0
    y64 = y.astype(np.float64)
    f0_raw, t = pw.dio(y64, sr, f0_floor=90.0, f0_ceil=880.0, frame_period=10.0)
    f0 = pw.stonemask(y64, f0_raw, t, sr)
    step_ms = int(round((60.0 / bpm / 2.0) * 1000))  # 1/8 note
    notes: list[dict] = []
    max_ms = min(dur_ms, 30000)
    for start_ms in range(0, max_ms - step_ms, step_ms):
        i0 = int(start_ms / 10)
        i1 = min(len(f0), int((start_ms + step_ms) / 10))
        seg_f0 = f0[i0:i1]
        voiced = seg_f0[seg_f0 > 0]
        if len(voiced) >= max(2, (i1 - i0) // 4):
            midi = int(round(hz_to_midi(float(np.median(voiced)))))
            if 48 <= midi <= 84:
                notes.append({"start_ms": start_ms, "end_ms": start_ms + step_ms, "midi": midi})

    return MusicAnalysis(
        path=str(music_path.resolve()),
        duration_ms=dur_ms,
        bpm=round(bpm, 2),
        beat_times_ms=beat_times_ms,
        melody_notes=notes,
    )


def analyze_sources(
    source_paths: list[Path],
    work_dir: Path,
    music_path: Path | None = None,
    enable_stt: bool = False,
    extract_thumbs: bool = True,
    isolate_vocals: bool = False,
) -> ClipBank:
    work_dir.mkdir(parents=True, exist_ok=True)
    bank_sources: list[SourceMedia] = []
    bank_clips: list[ClipCandidate] = []

    for idx, raw_path in enumerate(source_paths):
        src = raw_path.resolve()
        if not src.exists():
            raise FileNotFoundError(f"Source file not found: {src}")
        short_hash = hashlib.sha1(str(src).encode()).hexdigest()[:6]
        src_id = f"src_{idx + 1}_{short_hash}"

        info = probe_media(src)
        fmt = info.get("format", {})
        dur_ms = int(float(fmt.get("duration", 0.0)) * 1000)
        v_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
        has_video = len(v_streams) > 0
        width = int(v_streams[0].get("width", 1280)) if has_video else 1280
        height = int(v_streams[0].get("height", 720)) if has_video else 720
        fps = 30.0
        if has_video and v_streams[0].get("r_frame_rate"):
            num, _, den = v_streams[0]["r_frame_rate"].partition("/")
            if den and float(den) > 0:
                fps = round(float(num) / float(den), 3)

        wav_path = extract_audio_wav(src, work_dir / "audio" / f"{src_id}.wav")
        if isolate_vocals:
            try:
                from h2i.guide import separate_song_stems
                clean_v, _ = separate_song_stems(wav_path, work_dir / "clean_vocals" / src_id)
                wav_path = extract_audio_wav(clean_v, work_dir / "audio" / f"{src_id}_clean.wav")
            except Exception:
                pass
        y, sr = librosa.load(str(wav_path), sr=SR, mono=True)
        bank_sources.append(SourceMedia(
            id=src_id,
            path=str(src),
            audio_path=str(wav_path),
            duration_ms=dur_ms or int(len(y) * 1000 / sr),
            fps=fps,
            width=width,
            height=height,
            has_video=has_video,
        ))

        words, stt_phrases = _try_transcribe_speech(wav_path) if enable_stt else ([], [])
        raw_segments = _segment_audio(y, sr)
        phrase_text_map: dict[tuple[int, int], str] = {}
        segments: list[tuple[int, int]] = list(raw_segments)
        for ps, pe, ptxt in stt_phrases:
            phrase_text_map[(ps, pe)] = ptxt
            if not any(abs(ps - a) < 50 and abs(pe - b) < 50 for a, b in segments):
                segments.append((ps, pe))
        segments.sort()

        # Fallback: if audio was continuous without silence gaps, slice evenly
        if not segments and len(y) > sr * 0.2:
            step = min(400, max(150, int(len(y) * 1000 / sr / 8)))
            total_ms = int(len(y) * 1000 / sr)
            segments = [(t, min(total_ms, t + step)) for t in range(0, total_ms - 80, step)]

        for c_idx, (s_ms, e_ms) in enumerate(segments):
            s_samp = int(s_ms * sr / 1000)
            e_samp = min(len(y), int(e_ms * sr / 1000))
            seg_y = y[s_samp:e_samp]
            if len(seg_y) < int(sr * 0.04):
                continue

            v_rel_s, v_rel_e = _find_vowel_core(seg_y, sr)
            vs_ms = s_ms + v_rel_s
            ve_ms = min(e_ms, s_ms + v_rel_e)
            core_y = y[int(vs_ms * sr / 1000): int(ve_ms * sr / 1000)]
            if len(core_y) < int(sr * 0.04):
                core_y = seg_y
                vs_ms, ve_ms = s_ms, e_ms

            rms = float(np.sqrt(np.mean(core_y ** 2) + 1e-12))
            rms_db = float(20.0 * np.log10(rms + 1e-12))
            if rms_db < -42.0:
                continue

            f0_hz, f0_conf = _estimate_f0_pyworld(core_y, sr)
            f0_midi = hz_to_midi(f0_hz) if f0_hz > 0 else 0.0
            zcr = float(np.mean(librosa.feature.zero_crossing_rate(core_y)))
            centroid = float(np.mean(librosa.feature.spectral_centroid(y=core_y, sr=sr)))
            core_dur = ve_ms - vs_ms

            # Classify clip role for musical instrument assignment
            exact_phrase_text = phrase_text_map.get((s_ms, e_ms), "")
            if exact_phrase_text and core_dur >= 260:
                role = "phrase"
            elif core_dur <= 210 and (f0_conf < 0.35 or zcr > 0.12):
                role = "percussion"
            elif f0_conf >= 0.38 and f0_hz >= 75.0 and core_dur <= 620:
                role = "vowel"
            elif core_dur >= 280:
                role = "phrase"
            elif f0_hz >= 75.0:
                role = "vowel"
            else:
                role = "percussion"

            matched_words = [
                w["text"] for w in words
                if w["end_ms"] > s_ms and w["start_ms"] < e_ms
            ]
            label = exact_phrase_text or " ".join(matched_words).strip() or f"{role}_{c_idx + 1}"
            clip_id = f"{src_id}_c{c_idx + 1:03d}"
            thumb = None
            if extract_thumbs and has_video and c_idx < 24:
                thumb = extract_thumbnail(src, (vs_ms + ve_ms) // 2, work_dir / "thumbs" / f"{clip_id}.jpg")

            bank_clips.append(ClipCandidate(
                id=clip_id,
                source_id=src_id,
                start_ms=s_ms,
                end_ms=e_ms,
                vowel_start_ms=vs_ms,
                vowel_end_ms=ve_ms,
                duration_ms=core_dur,
                role=role,
                f0_hz=round(f0_hz, 2),
                f0_midi=round(f0_midi, 2),
                f0_confidence=round(f0_conf, 3),
                rms_db=round(rms_db, 2),
                zcr=round(zcr, 4),
                spectral_centroid=round(centroid, 1),
                text=label,
                thumbnail_path=thumb,
            ))

    ref_music = analyze_reference_music(music_path, work_dir) if music_path else None
    bank = ClipBank(sources=bank_sources, clips=bank_clips, reference_music=ref_music)
    (work_dir / "clip_bank.json").write_text(bank.model_dump_json(indent=2), encoding="utf-8")
    return bank
