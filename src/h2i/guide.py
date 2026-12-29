"""Guide-vocal separation (Demucs) and exact original-song melody/note extraction.

Instead of guessing a famous song's BPM, key, or melody by hand, this module splits
any real song into (vocals.wav, no_vocals.wav) via Demucs and extracts the exact
(start_ms, end_ms, midi) note schedule sung by the original artist.
"""

from __future__ import annotations

import json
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


def _find_demucs_python() -> str | None:
    """Locate a Python interpreter that has torch + demucs installed."""
    candidates = [sys.executable, shutil.which("python3") or "", "/Library/Frameworks/Python.framework/Versions/3.10/bin/python3"]
    seen = set()
    for py in candidates:
        if not py or py in seen or not Path(py).exists():
            continue
        seen.add(py)
        proc = subprocess.run([py, "-c", "import torch, demucs"], capture_output=True)
        if proc.returncode == 0:
            return py
    return None


def separate_song_stems(song_path: Path, out_dir: Path, start_s: float = 0.0, duration_s: float | None = None) -> tuple[Path, Path]:
    """Separate a real song into (vocals.wav, no_vocals.wav) using Demucs htdemucs (MPS/CUDA/CPU)."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    vocals_out = out_dir / "guide_vocals.wav"
    backing_out = out_dir / "guide_backing.wav"
    if vocals_out.exists() and backing_out.exists():
        return vocals_out, backing_out

    # Prepare trimmed 44.1kHz stereo WAV input
    sliced = out_dir / "song_slice.wav"
    cmd = ["ffmpeg", "-y"]
    if start_s > 0:
        cmd.extend(["-ss", f"{start_s:.3f}"])
    cmd.extend(["-i", str(song_path.resolve())])
    if duration_s is not None:
        cmd.extend(["-t", f"{duration_s:.3f}"])
    cmd.extend(["-ar", str(SR), "-ac", "2", str(sliced)])
    subprocess.run(cmd, check=True, capture_output=True)

    py = _find_demucs_python()
    import os
    env = os.environ.copy()
    cert_proc = subprocess.run([py, "-c", "import certifi; print(certifi.where())"], capture_output=True, text=True)
    if cert_proc.returncode == 0 and cert_proc.stdout.strip():
        env["SSL_CERT_FILE"] = cert_proc.stdout.strip()
        env["REQUESTS_CA_BUNDLE"] = cert_proc.stdout.strip()

    demucs_dir = out_dir / "_demucs"
    device_check = subprocess.run(
        [py, "-c", "import torch; print('mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu'))"],
        check=True, capture_output=True, text=True,
    )
    device = device_check.stdout.strip() or "cpu"

    res = subprocess.run(
        ["nice", "-n", "19", py, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", "--segment", "7", "-j", "1", "-d", device, "-o", str(demucs_dir), str(sliced)],
        capture_output=True, text=True, env=env,
    )
    if res.returncode != 0 and device != "cpu":
        res = subprocess.run(
            ["nice", "-n", "19", py, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", "--segment", "7", "-j", "1", "-d", "cpu", "-o", str(demucs_dir), str(sliced)],
            capture_output=True, text=True, env=env,
        )
    if res.returncode != 0:
        shutil.rmtree(demucs_dir, ignore_errors=True)
        sliced.unlink(missing_ok=True)
        raise RuntimeError(f"Demucs failed:\n{res.stderr[-800:]}")

    stem_root = demucs_dir / "htdemucs" / sliced.stem
    v_src = stem_root / "vocals.wav"
    b_src = stem_root / "no_vocals.wav"
    if not v_src.exists() or not b_src.exists():
        shutil.rmtree(demucs_dir, ignore_errors=True)
        sliced.unlink(missing_ok=True)
        raise FileNotFoundError(f"Demucs outputs missing under {stem_root}")

    shutil.copy2(v_src, vocals_out)
    shutil.copy2(b_src, backing_out)
    # Immediately purge intermediate Demucs cache & slice so disk/RAM stay clean
    shutil.rmtree(demucs_dir, ignore_errors=True)
    sliced.unlink(missing_ok=True)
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
