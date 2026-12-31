"""Automatic "a person becomes the instrument" remix: video(s) + song -> the person's voice sings the song.

No hand-typed numbers anywhere:
  1. Demucs separates voice from music, for the song and for every video.
  2. Song voice  -> notes (start, end, midi).
  3. Video voice -> a pool of syllables (energy dips), grouped into phrases at pauses.
  4. Each note gets the syllable that needs the LEAST editing: at most MAX_SHIFT semitones and a 0.7x..1.5x
     length change. The instrumental is moved to the speaker's register instead of forcing the voice to the song.
     A note longer than a syllable can reach is simply released early.
  5. The longest rests get whole, untouched phrases (the catchphrases, said as they were).
The choices are written to plan.json. An agent or a person edits syllable / phrase ids there and re-runs.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import parselmouth
import pyworld as pw
import soundfile as sf
from parselmouth.praat import call

from h2i.analyze import probe_media
from h2i.faces import main_person, shot_windows, write_portrait
from h2i.guide import separate_local
from h2i.lyric_director import CatchphraseEntry, _gap_fill_broll
from h2i.presets import SR
from h2i.render import render_edl
from h2i.schema import EDL, BackingTrack, Caption, SourceMedia, TimelineEvent, Track, VisualFX

HOP_MS = 10
MAX_SHIFT = 2.0  # semitones a voice is moved; beyond about 3 it starts to sound like a machine
MIN_STRETCH, MAX_STRETCH = 0.7, 1.5  # output length / source length


# ------------------------------------------------------------------ measurement
def _load(path: Path) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


def _midi(f0: np.ndarray) -> np.ndarray:
    return np.where(f0 > 0, 69.0 + 12.0 * np.log2(np.maximum(f0, 1.0) / 440.0), np.nan)


def pitch_track(y: np.ndarray, floor: float | None = None) -> np.ndarray:
    """MIDI pitch every 10 ms (NaN = unvoiced). High voices get a higher floor so shouts are not read an octave low."""
    x = y.astype(np.float64)
    if floor is None:
        f0, _ = pw.harvest(x, SR, f0_floor=70.0, f0_ceil=900.0, frame_period=HOP_MS)
        voiced = f0[f0 > 0]
        floor = max(70.0, float(np.median(voiced)) * 0.55) if len(voiced) else 70.0
        if floor <= 75.0:
            return _midi(f0)
    f0, _ = pw.harvest(x, SR, f0_floor=floor, f0_ceil=900.0, frame_period=HOP_MS)
    return _midi(f0)


def energy(y: np.ndarray, frames: int) -> np.ndarray:
    hop = SR * HOP_MS // 1000
    padded = np.pad(y, (0, max(0, frames * hop - len(y)) + hop))
    return np.array([np.sqrt(np.mean(padded[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(frames)])


def _runs(mask: np.ndarray, bridge: int = 0) -> list[list[int]]:
    """[start, end) frame ranges where mask is true, joining gaps of up to `bridge` frames."""
    out: list[list[int]] = []
    for i, on in enumerate(mask):
        if not on:
            continue
        if out and i - out[-1][1] <= bridge:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return out


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    return np.convolve(x, np.ones(n) / n, mode="same")


def _split_at_dips(env: np.ndarray, a: int, b: int, ratio: float = 0.6, min_len: int = 9) -> list[int]:
    """Frame indices inside [a, b) where energy dips clearly between two peaks (a new syllable)."""
    cuts, last = [], a
    for i in range(a + min_len, b - min_len):
        if env[i] == env[max(a, i - 3):i + 4].min() and i - last >= min_len:
            left, right = env[last:i].max(), env[i:min(b, i + 30)].max()
            if env[i] < ratio * min(left, right):
                cuts.append(i)
                last = i
    return cuts


def song_notes(vocals: Path) -> list[dict]:
    """The sung melody: [{start, end (ms), midi}]."""
    y = _load(vocals)
    m = pitch_track(y, floor=110.0)
    rms = energy(y, len(m))
    env = _smooth(rms, 3)
    on = np.isfinite(m) & (rms > 0.08 * np.percentile(rms, 99))
    q = np.where(on, np.round(np.nan_to_num(m)), 0).astype(int)
    sm = q.copy()
    for i in range(2, len(q) - 2):
        win = q[i - 2:i + 3]
        win = win[win > 0]
        sm[i] = int(np.median(win)) if len(win) >= 3 else (0 if len(win) == 0 else q[i])
    notes: list[dict] = []
    for a, b in _runs(sm > 0, bridge=2):
        cuts = {a, b, *_split_at_dips(env, a, b)}
        cuts |= {i for i in range(a + 1, b) if sm[i] > 0 and sm[i - 1] > 0 and sm[i] != sm[i - 1]}
        edges = sorted(cuts)
        for s, e in zip(edges, edges[1:]):
            vals = sm[s:e][sm[s:e] > 0]
            if len(vals) == 0:
                continue
            note = {"start": s * HOP_MS, "end": e * HOP_MS, "midi": int(np.median(vals))}
            # slides and blips are part of the neighbouring note, not notes of their own
            if note["end"] - note["start"] < 90 and notes and note["start"] - notes[-1]["end"] <= 40:
                notes[-1]["end"] = note["end"]
            elif note["end"] - note["start"] >= 60:
                notes.append(note)
    for cur, nxt in zip(notes, notes[1:]):
        if 0 < nxt["start"] - cur["end"] < 150:
            cur["end"] = nxt["start"]  # legato: hold until the next note
    return notes


def source_phrases(vocals: Path, source: str) -> list[dict]:
    """What the person says: phrases (cut only at pauses), each with its syllables, in source milliseconds."""
    y = _load(vocals)
    m = pitch_track(y)
    rms = energy(y, len(m))
    env = _smooth(rms, 4)
    loud = env > max(0.10 * np.percentile(env, 97), 0.006)
    units: list[list[int]] = []
    for a, b in _runs(loud, bridge=3):
        edges = [a, *_split_at_dips(env, a, b), b]
        units += [[s, e] for s, e in zip(edges, edges[1:]) if e - s >= 5]
    phrases: list[list[list[int]]] = []
    for u in units:
        if phrases and u[0] - phrases[-1][-1][1] <= 30 and u[1] - phrases[-1][0][0] <= 280:
            phrases[-1].append(u)
        else:
            phrases.append([u])
    out = []
    for group in phrases:
        a, b = max(0, group[0][0] - 6), min(len(m), group[-1][1] + 8)
        voiced = float(np.isfinite(m[a:b]).mean()) if b > a else 0.0
        syl: list[list[int]] = []
        for s, e in group:
            if np.isfinite(m[s:e]).sum() < 4 and syl:
                syl[-1][1] = e * HOP_MS  # a consonant or noise burst belongs to the syllable before it
                continue
            syl.append([max(a, s - 4) * HOP_MS, e * HOP_MS])
        for prev, cur in zip(syl, syl[1:]):
            cur[0] = max(cur[0], prev[1])
        syl = [s for s in syl if s[1] - s[0] >= 40]
        if not syl or (b - a) * HOP_MS < 250 or voiced < 0.3:
            continue
        mids = [float(np.nanmedian(m[s // HOP_MS:e // HOP_MS])) if np.isfinite(m[s // HOP_MS:e // HOP_MS]).any() else None for s, e in syl]
        if not any(x is not None for x in mids):
            continue
        known = float(np.median([x for x in mids if x is not None]))
        spreads, voicing = [], []
        for x, y_ in syl:
            v = m[x // HOP_MS:y_ // HOP_MS]
            voicing.append(round(float(np.isfinite(v).mean()), 2) if len(v) else 0.0)
            v = v[np.isfinite(v)]
            spreads.append(round(float(np.percentile(v, 80) - np.percentile(v, 20)), 2) if len(v) >= 3 else 6.0)
        out.append({
            "source": source, "start": a * HOP_MS, "end": b * HOP_MS, "syllables": syl,
            "midis": [round(x, 1) if x is not None else round(known, 1) for x in mids],
            "spreads": spreads, "voicing": voicing,
            "voiced": round(voiced, 2), "loud_db": round(float(20 * np.log10(np.percentile(env[a:b], 80) + 1e-9)), 1),
        })
    return out


# ------------------------------------------------------------------ choosing
def syllable_pool(phrases: list[dict]) -> list[dict]:
    return [{"id": f"{p['id']}.{k}", "phrase": p["id"], "k": k, "source": p["source"], "start": a, "end": b,
             "midi": p["midis"][k], "spread": p["spreads"][k], "voiced": p["voicing"][k]}
            for p in phrases for k, (a, b) in enumerate(p["syllables"]) if p["voicing"][k] >= 0.4]


def _easy(syl: dict, note: dict, key: int) -> bool:
    ratio = (note["end"] - note["start"]) / max(1, syl["end"] - syl["start"])
    return abs(note["midi"] + key - syl["midi"]) <= MAX_SHIFT and MIN_STRETCH <= ratio <= MAX_STRETCH


def choose_key(notes: list[dict], pool: list[dict]) -> int:
    """Semitones to move the melody so most notes are easy for this voice; ties go to the smallest instrumental move."""
    register = float(np.median([s["midi"] for s in pool])) - float(np.median([n["midi"] for n in notes]))

    def rank(key: int) -> tuple[float, float, int, float]:
        both = sum(any(_easy(s, n, key) for s in pool) for n in notes) / len(notes)
        pitch = sum(any(abs(n["midi"] + key - s["midi"]) <= MAX_SHIFT for s in pool) for n in notes) / len(notes)
        return round(both, 2), round(pitch, 2), -abs(key - 12 * round(key / 12)), -abs(key - register)
    return max(range(int(register) - 12, int(register) + 13), key=rank)


def make_plan(notes: list[dict], pool: list[dict], phrases: list[dict], song_ms: int, n_hooks: int = 2) -> dict:
    key = choose_key(notes, pool)
    used: dict[str, int] = {}
    previous, chosen = None, []
    for i, note in enumerate(notes):
        length = note["end"] - note["start"]

        def cost(s: dict) -> float:
            shift = abs(note["midi"] + key - s["midi"])
            stretch = abs(np.log2(length / max(1, s["end"] - s["start"]))) / np.log2(MAX_STRETCH)
            follows = previous is not None and s["phrase"] == previous["phrase"] and s["k"] == previous["k"] + 1
            return (shift + 6.0 * max(0.0, shift - MAX_SHIFT) + min(stretch, 3.0) + 0.5 * s["spread"]
                    + 2.0 * (1 - s["voiced"]) + 0.7 * used.get(s["id"], 0) - (1.0 if follows else 0.0))

        previous = min(pool, key=cost)  # saying the next syllable of the same phrase keeps words recognisable
        used[previous["id"]] = used.get(previous["id"], 0) + 1
        chosen.append({"note": i, "start_ms": note["start"], "midi": note["midi"] + key, "syllable": previous["id"]})

    edges = [0] + [x for n in notes for x in (n["start"], n["end"])] + [song_ms]
    rests = sorted(((edges[i + 1] - edges[i], edges[i]) for i in range(0, len(edges), 2)), reverse=True)
    hooks: list[dict] = []
    for room, at in rests:
        if len(hooks) >= n_hooks or room < 700:
            break
        fits = [p for p in phrases if p["end"] - p["start"] <= room - 60 and len(p["syllables"]) >= 2
                and p["id"] not in [h["phrase"] for h in hooks]]
        if fits:
            hooks.append({"at_ms": at + 30, "phrase": max(fits, key=lambda p: p["loud_db"] + 8 * p["voiced"])["id"]})
    return {"key": key, "notes": chosen, "hooks": hooks}


# ------------------------------------------------------------------ editing
def _rubberband(y: np.ndarray, args: list[str], work: Path, tag: str) -> np.ndarray:
    exe = shutil.which("rubberband")
    if not exe:
        raise RuntimeError("rubberband CLI not found (brew install rubberband)")
    a, b = work / f"{tag}_in.wav", work / f"{tag}_out.wav"
    sf.write(str(a), y, SR, subtype="FLOAT")
    subprocess.run([exe, "-q", "-3", "-F", *args, str(a), str(b)], check=True, capture_output=True)
    out = sf.read(str(b), dtype="float32")[0]
    a.unlink()
    b.unlink()
    return out


def sing_note(voice: np.ndarray, syl: dict, midi: float, length_ms: int, work: Path, tag: str) -> tuple[np.ndarray, int, int, float]:
    """One syllable on one note, one PSOLA pass. Returns audio, source ms used, output ms, semitones moved.

    PSOLA moves the glottal pulses themselves, so formants (who is speaking) stay and there is no phase smear.
    The speech melody inside the syllable is flattened to the note, keeping a fifth of it so it stays human.
    """
    have = syl["end"] - syl["start"]
    out_ms = int(min(length_ms, have * MAX_STRETCH))  # too long a note is released early, never smeared
    src_ms = int(min(have, out_ms / MIN_STRETCH))  # too short a note keeps the start of the syllable
    piece = voice[int(syl["start"] * SR / 1000): int((syl["start"] + src_ms) * SR / 1000)]
    heard = pitch_track(piece)
    said = float(np.nanmedian(heard)) if np.isfinite(heard).sum() >= 3 else syl["midi"]  # pitch of the part used
    shift = float(np.clip(midi - said, -MAX_SHIFT - 1, MAX_SHIFT + 1))
    seconds = len(piece) / SR
    pad = np.pad(piece, (0, max(0, int(0.07 * SR) - len(piece))))  # Praat needs a few periods to analyse
    manip = call(parselmouth.Sound(pad.astype(np.float64), SR), "To Manipulation", 0.01, 70, 900)
    tier = call("Create PitchTier", "note", 0, len(pad) / SR)
    for i, m in enumerate(heard):
        wobble = 0.2 * float(np.clip(m - said, -2, 2)) if np.isfinite(m) else 0.0
        call(tier, "Add point", i * HOP_MS / 1000 + 0.001, 440.0 * 2 ** ((said + shift + wobble - 69) / 12))
    call([tier, manip], "Replace pitch tier")
    pace = call("Create DurationTier", "pace", 0, len(pad) / SR)
    call(pace, "Add point", seconds / 2, out_ms / 1000 / seconds)
    call([pace, manip], "Replace duration tier")
    audio = call(manip, "Get resynthesis (overlap-add)").values[0].astype(np.float32)
    return audio[: int(out_ms * SR / 1000)], src_ms, out_ms, shift


def warp_video(src: Path, pts: list[tuple[float, float]], s0: int, out: Path, work: Path, person=None) -> None:
    """Picture follows the same time map as the voice (frame by frame), so the mouth stays on the syllable."""
    frames, seq = work / f"{out.stem}_frames", work / f"{out.stem}_seq"
    frames.mkdir(exist_ok=True)
    seq.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{s0 / 1000:.3f}", "-t", f"{pts[-1][0] / 1000 + 0.2:.3f}", "-i", str(src),
                    "-vf", "fps=30", "-q:v", "2", str(frames / "%05d.jpg")], check=True)
    paths = sorted(frames.glob("*.jpg"))
    windows = shot_windows(paths, person)  # portrait crop that follows the face, steady within each shot
    dst = [b for _, b in pts]
    for i in range(max(1, int(round(pts[-1][1] * 30 / 1000)))):
        at = float(np.interp(i * 1000 / 30, dst, [a for a, _ in pts]))
        k = min(len(paths) - 1, int(at * 30 / 1000))
        shutil.copyfile(paths[k], seq / f"{i + 1:05d}.jpg")
        write_portrait(seq / f"{i + 1:05d}.jpg", windows[k])
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "30", "-i", str(seq / "%05d.jpg"),
                    "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(out)], check=True)
    shutil.rmtree(frames)
    shutil.rmtree(seq)


# ------------------------------------------------------------------ whole run
def sing_remix(
    videos: list[Path], song: Path, out_dir: Path, start_s: float = 0.0, seconds: float = 20.0,
    plan_path: Path | None = None, acappella: bool = False,
) -> dict:
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    vocals, backing = separate_local(Path(song), out_dir, start_s=start_s, duration_s=seconds)
    notes = song_notes(vocals)
    if not notes:
        raise RuntimeError("no sung melody found in this part of the song")
    song_ms = int(sf.info(str(backing)).duration * 1000)

    sources, voices, phrases, people = {}, {}, [], {}
    for k, video in enumerate(videos, 1):
        video = Path(video).resolve()
        info = probe_media(video)
        stream = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
        if stream is None:
            raise RuntimeError(f"{video.name} has no picture")
        voice, _ = separate_local(video, out_dir)
        sid = f"src_{k}"
        voices[sid] = _load(voice)
        sources[sid] = SourceMedia(id=sid, path=str(video), audio_path=str(voice), duration_ms=int(len(voices[sid]) * 1000 / SR),
                                   fps=30.0, width=int(stream["width"]), height=int(stream["height"]), has_video=True)
        people[sid], seen = main_person(str(video))
        for p in source_phrases(voice, sid):
            inside = [h for t, h in seen if p["start"] - 100 <= t <= p["end"] + 100]
            p["face"] = round(float(np.mean(inside)), 2) if inside else 0.0
            phrases.append(p)
    for i, p in enumerate(phrases):
        p["id"] = f"p{i:02d}"
    if not phrases:
        raise RuntimeError("no usable speech found in the video(s)")
    by_id = {p["id"]: p for p in phrases}

    on_screen = [p for p in phrases if p["face"] >= 0.6]
    usable = on_screen if len(on_screen) >= 4 else phrases  # only lines the person is seen saying
    pool = syllable_pool(usable)
    if not pool:
        raise RuntimeError("no voiced syllables found in the video(s)")
    by_syllable = {s["id"]: s for s in syllable_pool(phrases)}
    plan = json.loads(Path(plan_path).read_text()) if plan_path else make_plan(notes, pool, usable, song_ms)
    (out_dir / "plan.json").write_text(json.dumps({"key": plan["key"], "notes": plan["notes"], "hooks": plan["hooks"], "phrases": [
        {"id": p["id"], "source": Path(sources[p["source"]].path).name, "start_ms": p["start"], "end_ms": p["end"],
         "syllables": len(p["syllables"]), "loud_db": p["loud_db"], "face": p["face"]} for p in phrases]}, indent=1))

    # what to place, in song order: (start, note entry or None, hook entry or None)
    items = [(e["start_ms"], e, None) for e in plan["notes"]] + [(h["at_ms"], None, h) for h in plan.get("hooks", [])]
    items.sort(key=lambda x: x[0])

    work = Path(tempfile.mkdtemp(prefix="human-to-instrument-", dir=out_dir))
    events, captions, errors, shifts = [], [], [], []
    all_sources = list(sources.values())
    try:
        media = out_dir / "pieces"
        media.mkdir(exist_ok=True)
        move = plan["key"] - 12 * round(plan["key"] / 12)  # the instrumental follows the voice's key
        if move and not acappella:
            bed_y = sf.read(str(backing), dtype="float32", always_2d=True)[0]
            backing = out_dir / "instrumental.wav"
            sf.write(str(backing), _rubberband(bed_y, ["-p", str(move)], work, "bed"), SR)
        for n, (at, note, hook) in enumerate(items):
            following = items[n + 1][0] if n + 1 < len(items) else song_ms
            if note:
                p, syl = by_id[by_syllable[note["syllable"]]["phrase"]], by_syllable[note["syllable"]]
                length = min(notes[note["note"]]["end"], following) - at
                if length < 60:
                    continue
                audio, src_ms, out_ms, shift = sing_note(voices[p["source"]], syl, note["midi"], length, work, f"e{n:03d}")
                s0, caption = syl["start"], note.get("caption", "")
                got = pitch_track(audio)
                got = got[np.isfinite(got)]
                errors.append(round(float(np.median(got) - note["midi"]) * 100) if len(got) >= 3 else None)
                shifts.append(abs(shift))
            else:
                p, s0, caption = by_id[hook["phrase"]], by_id[hook["phrase"]]["start"], hook.get("caption", "")
                src_ms = out_ms = min(p["end"] - p["start"], following - at)
                if out_ms < 250:
                    continue
                audio = voices[p["source"]][int(s0 * SR / 1000): int((s0 + src_ms) * SR / 1000)]
            src = sources[p["source"]]
            # the picture keeps running until the next sound, so there is no flicker between notes
            hold = min(following - at - out_ms, 600) if following - at > out_ms else 0
            dur = out_ms + hold
            pts = [(0.0, 0.0), (float(src_ms), float(out_ms))] + ([(float(src_ms + hold), float(dur))] if hold else [])
            wav, mp4 = media / f"e{n:03d}.wav", media / f"e{n:03d}.mp4"
            clip = np.zeros(int(dur * SR / 1000), dtype=np.float32)
            audio = audio[: len(clip)].copy()
            fade = min(len(audio) // 4, SR * 8 // 1000)
            audio[:fade] *= np.linspace(0, 1, fade)
            audio[-fade:] *= np.linspace(1, 0, fade)
            clip[: len(audio)] = audio * (0.9 / max(0.05, float(np.abs(audio).max())))
            sf.write(str(wav), clip, SR)
            warp_video(Path(src.path), pts, s0, mp4, work, people[p["source"]])
            sid = f"cut_{n:03d}"
            all_sources.append(SourceMedia(id=sid, path=str(mp4), audio_path=str(wav), duration_ms=dur, fps=30.0,
                                           width=720, height=1280, has_video=True))
            events.append(TimelineEvent(id=f"sing_{n:03d}", source_id=sid, clip_id=note["syllable"] if note else hook["phrase"],
                                        clip_start_ms=0, clip_end_ms=dur, timeline_start_ms=at, timeline_end_ms=at + dur,
                                        text=caption, pitch_mode="none", gain_db=2.0, visual_fx=VisualFX()))
            if caption:
                captions.append(Caption(start_ms=at, end_ms=at + dur, text=caption))

        fillers = sorted((p for p in phrases if p["face"] >= 0.99 and p["end"] - p["start"] >= 500), key=lambda p: -p["face"])[:6] or phrases[:6]
        catalog = []
        for n, p in enumerate(fillers):
            clip = media / f"fill{n:02d}.mp4"
            span = [(0.0, 0.0), (float(p["end"] - p["start"]),) * 2]
            warp_video(Path(sources[p["source"]].path), span, p["start"], clip, work, people[p["source"]])
            sid = f"fill_{n:02d}"
            all_sources.append(sources[p["source"]].model_copy(update={"id": sid, "path": str(clip), "width": 720, "height": 1280,
                                                                     "duration_ms": p["end"] - p["start"]}))
            catalog.append(CatchphraseEntry(id=sid, source_id=sid, source_name=sid, clip_start_ms=0, clip_end_ms=p["end"] - p["start"],
                                            duration_ms=p["end"] - p["start"], text="-", syllables=1, f0_hz=0.0))
        events += _gap_fill_broll(events, song_ms, all_sources, catalog, {})
        events.sort(key=lambda e: e.timeline_start_ms)
        bed = BackingTrack(type="none", preset_id=None) if acappella else BackingTrack(type="user", preset_id=None, path=str(backing), gain_db=-6.0)
        edl = EDL(mode="melodic_instrument", duration_ms=song_ms, sources=all_sources, backing_track=bed, captions=captions,
                  tracks=[Track(id="voice", role="melody", events=events)])
        (out_dir / "sing.h2i.json").write_text(edl.model_dump_json(indent=2))
        render_edl(edl, out_dir / "sing.mp4", work_dir=work / "render")
    finally:
        shutil.rmtree(work, ignore_errors=True)

    measured = np.array([abs(e) for e in errors if e is not None])
    report = {
        "video": str(out_dir / "sing.mp4"), "plan": str(out_dir / "plan.json"),
        "song_notes": len(notes), "syllables_available": len(pool), "melody_moved_semitones": plan["key"],
        "hooks": len(plan.get("hooks", [])), "notes_sung": len(errors), "notes_measured": len(measured),
        "within_50_cents": int((measured <= 50).sum()), "median_error_cents": float(np.median(measured)) if len(measured) else None,
        "median_voice_shift_st": round(float(np.median(shifts)), 2) if shifts else None,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    return report
