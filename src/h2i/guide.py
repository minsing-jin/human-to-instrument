"""Guide-vocal separation (Demucs) and exact original-song melody/note extraction.

Instead of guessing a famous song's BPM, key, or melody by hand, this module splits
any real song into (vocals.wav, no_vocals.wav) via Demucs and extracts the exact
(start_ms, end_ms, midi) note schedule sung by the original artist.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import librosa
import numpy as np
import pyworld as pw
import soundfile as sf
from pydantic import BaseModel, Field

from h2i.presets import SR, hz_to_midi


class GuideNote(BaseModel):
    index: int
    start_ms: int
    end_ms: int
    duration_ms: int
    midi: int
    f0_hz: float
    rms_db: float


class SongGuide(BaseModel):
    source_path: str
    vocals_wav: str
    backing_wav: str
    duration_ms: int
    bpm: float
    beat_times_ms: list[int] = Field(default_factory=list)
    key_chroma: list[float] = Field(default_factory=list)
    notes: list[GuideNote] = Field(default_factory=list)


def demucs_bin() -> str | None:
    return os.environ.get("H2I_DEMUCS") or shutil.which("demucs")


def separate_local(media: Path, out_dir: Path, start_s: float = 0.0, duration_s: float | None = None) -> tuple[Path, Path]:
    """Split any audio/video into (vocals.wav, no_vocals.wav) with the installed Demucs CLI. Cached per input + window."""
    media = Path(media).resolve()
    st = media.stat()
    tag = hashlib.sha1(f"{media}|{st.st_size}|{st.st_mtime_ns}|{start_s}|{duration_s}".encode()).hexdigest()[:8]
    name = f"{media.stem}_{tag}"
    root = Path(out_dir).resolve() / "stems"
    done = root / "htdemucs" / name
    vocals, backing = done / "vocals.wav", done / "no_vocals.wav"
    if vocals.exists() and backing.exists():
        return vocals, backing
    exe = demucs_bin()
    if not exe:
        raise RuntimeError("demucs not found: install it (pip install demucs) or set H2I_DEMUCS to the executable")
    root.mkdir(parents=True, exist_ok=True)
    wav = root / f"{name}.wav"
    window = (["-ss", f"{start_s}"] if start_s else []) + (["-t", f"{duration_s}"] if duration_s else [])
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *window, "-i", str(media), "-vn", "-ar", str(SR), "-ac", "2", str(wav)], check=True)
    env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2")}
    subprocess.run([exe, "-n", "htdemucs", "--two-stems=vocals", "--shifts", "0", "-d", "cpu", "-j", "1", "-o", str(root), str(wav)],
                   check=True, capture_output=True, env=env)
    wav.unlink(missing_ok=True)
    return vocals, backing


def separate_song_stems(song_path: Path, out_dir: Path, start_s: float = 0.0, duration_s: float | None = None) -> tuple[Path, Path]:
    """Local Demucs when installed; otherwise the cloud stem APIs."""
    if demucs_bin():
        return separate_local(song_path, out_dir, start_s=start_s, duration_s=duration_s)
    from h2i.cloud_api import separate_stems_cloud
    vocals_out, backing_out, _provider = separate_stems_cloud(song_path, out_dir, start_s=start_s, duration_s=duration_s)
    return vocals_out, backing_out


def extract_song_guide(
    song_path: Path,
    out_dir: Path,
    start_s: float = 0.0,
    duration_s: float | None = 22.0,
    min_note_ms: int = 110,
) -> SongGuide:
    """Split a real song with Demucs and extract the exact sung melody notes & beat grid."""
    vocals_wav, backing_wav = separate_song_stems(song_path, out_dir, start_s=start_s, duration_s=duration_s)

    # 1) Extract authoritative beat grid + chroma key from the real backing track
    yb, sr = librosa.load(str(backing_wav), sr=SR, mono=True)
    dur_ms = int(len(yb) * 1000 / sr)
    tempo, beat_frames = librosa.beat.beat_track(y=yb, sr=sr, hop_length=512)
    bpm = float(np.atleast_1d(tempo)[0]) if np.size(tempo) > 0 else 120.0
    beat_times_ms = [int(round(t * 1000)) for t in librosa.frames_to_time(beat_frames, sr=sr, hop_length=512)]
    chroma_vec = librosa.feature.chroma_cqt(y=yb, sr=sr).mean(axis=1)
    chroma_vec = (chroma_vec / (np.linalg.norm(chroma_vec) + 1e-9)).tolist()

    # 2) Extract frame-by-frame F0 + onset-bounded notes from the isolated original vocals
    yv, _ = librosa.load(str(vocals_wav), sr=SR, mono=True)
    y64 = yv.astype(np.float64)
    f0_raw, t = pw.dio(y64, SR, f0_floor=80.0, f0_ceil=900.0, frame_period=10.0)
    f0 = pw.stonemask(y64, f0_raw, t, SR)

    hop_10ms = int(SR * 0.010)
    rms_frames = np.zeros(len(f0), dtype=np.float32)
    for i in range(len(f0)):
        s0 = i * hop_10ms
        s1 = min(len(yv), s0 + hop_10ms)
        if s1 > s0:
            rms_frames[i] = float(np.sqrt(np.mean(yv[s0:s1] ** 2) + 1e-12))
    peak_rms = float(np.max(rms_frames)) if len(rms_frames) else 1.0
    active = (f0 > 75.0) & (rms_frames >= peak_rms * 0.08)

    # Quantize active frames to nearest integer MIDI and segment whenever pitch changes or silence/onset hits
    midi_frames = np.zeros(len(f0), dtype=int)
    for i in range(len(f0)):
        if active[i]:
            midi_frames[i] = int(round(hz_to_midi(float(f0[i]))))

    # Median-smooth isolated 10ms glitches (kernel=5 frames = 50ms)
    smoothed = midi_frames.copy()
    for i in range(2, len(midi_frames) - 2):
        win = midi_frames[i - 2: i + 3]
        nz = win[win > 0]
        if len(nz) >= 3:
            smoothed[i] = int(round(float(np.median(nz))))
        elif len(nz) == 0:
            smoothed[i] = 0

    # Also detect vocal onsets to split repeated same-pitch syllables (e.g., "APT! APT! APT!" or "Jingle bell, jingle bell!")
    onset_frames_lib = librosa.onset.onset_detect(y=yv, sr=SR, hop_length=hop_10ms, backtrack=False, delta=0.12, wait=10)
    onset_set = set(int(o) for o in onset_frames_lib)

    notes: list[GuideNote] = []
    i = 0
    n_len = len(smoothed)
    while i < n_len:
        if smoothed[i] <= 0:
            i += 1
            continue
        cur_midi = int(smoothed[i])
        j = i + 1
        while j < n_len and smoothed[j] == cur_midi:
            if j in onset_set and (j - i) * 10 >= min_note_ms:
                break
            j += 1
        dur = (j - i) * 10
        if dur >= min_note_ms and 45 <= cur_midi <= 88:
            seg = yv[i * hop_10ms: min(len(yv), j * hop_10ms)]
            rms_db = float(20.0 * np.log10(np.sqrt(np.mean(seg ** 2) + 1e-12)))
            if rms_db > -34.0:
                voiced_hz = f0[i:j]
                voiced_hz = voiced_hz[voiced_hz > 0]
                med_hz = float(np.median(voiced_hz)) if len(voiced_hz) else 0.0
                notes.append(GuideNote(
                    index=len(notes) + 1,
                    start_ms=i * 10,
                    end_ms=j * 10,
                    duration_ms=dur,
                    midi=cur_midi,
                    f0_hz=round(med_hz, 2),
                    rms_db=round(rms_db, 1),
                ))
        i = j

    guide = SongGuide(
        source_path=str(song_path.resolve()),
        vocals_wav=str(vocals_wav),
        backing_wav=str(backing_wav),
        duration_ms=dur_ms,
        bpm=round(bpm, 2),
        beat_times_ms=beat_times_ms,
        key_chroma=[round(float(x), 4) for x in chroma_vec],
        notes=notes,
    )
    (out_dir / "song_guide.json").write_text(guide.model_dump_json(indent=2), encoding="utf-8")
    return guide
