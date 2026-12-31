"""Audio synthesis (pyworld MIT pitch tuning) and FFmpeg frame-accurate video rendering."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
import librosa
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyworld as pw
from scipy.signal import butter, sosfilt
import soundfile as sf

from h2i.presets import SR, midi_to_hz, render_preset_backing
from h2i.schema import EDL, TimelineEvent


ASPECT_SIZES = {
    "9:16": (720, 1280),
    "1:1": (720, 720),
    "16:9": (1280, 720),
}


def _highpass_voice(y: np.ndarray, sr: int = SR) -> np.ndarray:
    if len(y) < 32:
        return y
    # Keep warm vocal chest resonance (120Hz HPF) instead of thinning out the voice
    sos = butter(2, 120.0, btype="highpass", fs=sr, output="sos")
    return sosfilt(sos, y).astype(np.float32)


def _presence_and_compress_voice(
    y: np.ndarray,
    sr: int = SR,
    target_rms: float = 0.17,
    role: str = "lead",
) -> np.ndarray:
    """Role-aware studio vocal leveling: crisp natural lead, silky warm harmony/bass pads (zero harshness)."""
    if len(y) < 32:
        return y
    y = _highpass_voice(y, sr)
    if role == "bass":
        # Warm low-pass + resonant chest-thump body (110-260Hz) like Pentatonix vocal bass
        sos_lp = butter(2, 620.0, btype="lowpass", fs=sr, output="sos")
        y = sosfilt(sos_lp, y).astype(np.float32)
        sos_thump = butter(2, [95.0, 260.0], btype="bandpass", fs=sr, output="sos")
        y = (y + 0.55 * sosfilt(sos_thump, y)).astype(np.float32)
        target_rms = min(target_rms, 0.16)
    elif role == "harmony":
        # Velvety choir pad (tame harsh 2.8kHz+ sibilance so 2-part harmony glows behind lead)
        sos_lp = butter(2, 2600.0, btype="lowpass", fs=sr, output="sos")
        y = sosfilt(sos_lp, y).astype(np.float32)
        target_rms = min(target_rms, 0.125)
    elif role == "percussion":
        # Crisp beatbox transient shaping (tight exponential decay so human consonants snap like drums!)
        t_s = np.arange(len(y), dtype=np.float32) / float(sr)
        env_drum = np.exp(-t_s / 0.065).astype(np.float32)
        y = (y * (0.28 + 0.72 * env_drum)).astype(np.float32)
        target_rms = min(target_rms, 0.15)
    else:
        sos_pres = butter(2, [1800.0, 4200.0], btype="bandpass", fs=sr, output="sos")
        y = (y + 0.18 * sosfilt(sos_pres, y)).astype(np.float32)
    rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
    if rms > 1e-5:
        scale = min(4.0, target_rms / rms)
        y = y * scale
    y = (np.tanh(y * 1.05) / 1.05).astype(np.float32)
    peak = float(np.max(np.abs(y)) + 1e-9)
    if peak > 0.82:
        y = y * (0.82 / peak)
    return y.astype(np.float32)


def _extract_guide_f0_curve(guide_audio: np.ndarray, start_ms: int, end_ms: int, sr: int = SR) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract smooth interpolated F0 contour (times_s, f0_hz) from original Demucs guide vocals."""
    s0 = max(0, int(start_ms * sr / 1000))
    s1 = min(len(guide_audio), int(end_ms * sr / 1000))
    seg = guide_audio[s0:s1]
    if len(seg) < int(sr * 0.06):
        return None
    y64 = seg.astype(np.float64)
    f0_raw, t = pw.dio(y64, sr, f0_floor=75.0, f0_ceil=750.0, frame_period=5.0)
    f0 = pw.stonemask(y64, f0_raw, t, sr)
    voiced = f0 > 0
    if np.sum(voiced) < 4:
        return None
    # Smoothly interpolate F0 across unvoiced consonants so melody stays continuous & musical
    valid_idx = np.where(voiced)[0]
    interp_f0 = np.interp(np.arange(len(f0)), valid_idx, f0[valid_idx])
    # Light 35ms median filter to remove single-frame pitch tracking spikes
    from scipy.ndimage import median_filter
    smooth_f0 = median_filter(interp_f0, size=7)
    return t.astype(np.float64), smooth_f0.astype(np.float64)

_RUBBERBAND_BIN = shutil.which("rubberband")


def _pitch_tune_rubberband_r3(
    raw: np.ndarray,
    target_hz: float | None,
    pitch_mode: str,
    duration_factor: float = 1.0,
    guide_curve: tuple[np.ndarray, np.ndarray] | None = None,
    sr: int = SR,
) -> np.ndarray | None:
    """Studio-grade Rubber Band 4.0 R3 (--fine --formant) pitch + time engine.

    Preserves authentic human vocal grit, formants, and speech clarity with ZERO metallic buzz.
    Invoked as an isolated external CLI process.
    """
    rb = _RUBBERBAND_BIN or shutil.which("rubberband")
    if not rb or len(raw) < int(sr * 0.04):
        return None
    try:
        y64 = raw.astype(np.float64)
        f0_raw, t = pw.dio(y64, sr, f0_floor=70.0, f0_ceil=750.0, frame_period=5.0)
        f0 = pw.stonemask(y64, f0_raw, t, sr)
        voiced = f0[f0 > 0]
        if len(voiced) < 2 and pitch_mode != "none":
            return None
        med = float(np.median(voiced)) if len(voiced) >= 2 else 200.0

        with tempfile.TemporaryDirectory(prefix="h2i_rb_") as td:
            in_wav = Path(td) / "in.wav"
            out_wav = Path(td) / "out.wav"
            sf.write(str(in_wav), raw.astype(np.float32), sr, subtype="PCM_16")

            cmd = [rb, "-q", "-3", "--formant"]
            if abs(duration_factor - 1.0) > 0.03:
                cmd.extend(["-t", f"{float(np.clip(duration_factor, 0.72, 1.35)):.4f}"])

            if pitch_mode == "follow_guide" and guide_curve is not None and len(voiced) >= 2:
                gt, gf0 = guide_curve
                g_med = float(np.median(gf0))
                oct_mult = 1.0
                while (g_med * oct_mult) / med > 1.75:
                    oct_mult *= 0.5
                while (g_med * oct_mult) / med < 0.57:
                    oct_mult *= 2.0
                base_st = float(np.clip(12.0 * np.log2((g_med * oct_mult) / med), -7.0, 7.0))
                pm_path = Path(td) / "pitchmap.txt"
                n_samples = len(raw)
                g_dur = max(1e-4, float(gt[-1]))
                step_samp = max(256, int(sr * 0.04))
                lines = []
                for samp in range(0, n_samples, step_samp):
                    frac = samp / max(1, n_samples - 1)
                    g_hz = float(np.interp(frac * g_dur, gt, gf0)) * oct_mult
                    rel_st = float(np.clip(12.0 * np.log2(g_hz / max(g_med * oct_mult, 1.0)), -5.0, 5.0))
                    lines.append(f"{samp} {rel_st:.3f}")
                pm_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                cmd.extend(["-p", f"{base_st:.3f}", "--pitchmap", str(pm_path)])
            elif target_hz is not None and pitch_mode != "none" and len(voiced) >= 2:
                t_hz = float(target_hz)
                while t_hz / med > 1.58:
                    t_hz *= 0.5
                while t_hz / med < 0.63:
                    t_hz *= 2.0
                shift_st = float(np.clip(12.0 * np.log2(t_hz / med), -7.5, 7.5))
                if pitch_mode == "flatten_and_shift" and len(f0) >= 6:
                    pm_path = Path(td) / "pitchmap.txt"
                    lines = []
                    for idx in range(0, len(f0), 6):
                        samp = min(len(raw) - 1, int(idx * 0.005 * sr))
                        cur_hz = float(f0[idx]) if f0[idx] > 0 else med
                        pull_st = float(np.clip(0.65 * 12.0 * np.log2(med / max(cur_hz, 40.0)), -3.5, 3.5))
                        lines.append(f"{samp} {pull_st:.3f}")
                    pm_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    cmd.extend(["-p", f"{shift_st:.3f}", "--pitchmap", str(pm_path)])
                else:
                    cmd.extend(["-p", f"{shift_st:.3f}"])
            elif abs(duration_factor - 1.0) <= 0.03:
                return raw

            cmd.extend([str(in_wav), str(out_wav)])
            proc = subprocess.run(cmd, capture_output=True)
            if proc.returncode != 0 or not out_wav.exists():
                return None
            out_y, _ = sf.read(str(out_wav), dtype="float32", always_2d=False)
            if out_y.ndim > 1:
                out_y = np.mean(out_y, axis=1)
            if len(out_y) >= 64 and float(np.max(np.abs(out_y))) > 1e-4:
                return out_y.astype(np.float32)
            return None
    except Exception:
        return None


def _rubberband_shift_stretch(raw: np.ndarray, shift_st: float, time_ratio: float, sr: int = SR) -> np.ndarray | None:
    """Plain Rubber Band R3 formant-preserving pitch shift + time stretch (no F0 analysis)."""
    rb = _RUBBERBAND_BIN or shutil.which("rubberband")
    if not rb or len(raw) < int(sr * 0.03):
        return None
    if abs(shift_st) < 0.05 and abs(time_ratio - 1.0) < 0.02:
        return raw
    with tempfile.TemporaryDirectory(prefix="h2i_rb_") as td:
        in_wav, out_wav = Path(td) / "in.wav", Path(td) / "out.wav"
        sf.write(str(in_wav), raw.astype(np.float32), sr, subtype="PCM_16")
        proc = subprocess.run(
            [rb, "-q", "-3", "--formant", "-t", f"{time_ratio:.4f}", "-p", f"{shift_st:.3f}", str(in_wav), str(out_wav)],
            capture_output=True,
        )
        if proc.returncode != 0 or not out_wav.exists():
            return None
        out_y, _ = sf.read(str(out_wav), dtype="float32", always_2d=False)
        return (out_y.mean(axis=1) if out_y.ndim > 1 else out_y).astype(np.float32)


def _pitch_tune_td_psola(
    raw: np.ndarray,
    target_hz: float | None,
    pitch_mode: str,
    duration_factor: float = 1.0,
    guide_curve: tuple[np.ndarray, np.ndarray] | None = None,
    sr: int = SR,
) -> np.ndarray | None:
    """Crisp formant-preserving TD-PSOLA pitch + guide-contour transfer via Praat (parselmouth).

    Preserves 100% authentic human vocal grit and sharp consonants without phase-vocoder muddiness.
    """
    try:
        import parselmouth
        from parselmouth.praat import call
    except Exception:
        return None
    try:
        snd = parselmouth.Sound(raw.astype(np.float64), sampling_frequency=float(sr))
        manip = call(snd, "To Manipulation", 0.005, 70.0, 650.0)
        if pitch_mode != "none" and (target_hz is not None or guide_curve is not None):
            pt = call(manip, "Extract pitch tier")
            n_pts = int(call(pt, "Get number of points"))
            if n_pts < 2:
                return None
            vals = [float(call(pt, "Get value at index", i)) for i in range(1, n_pts + 1)]
            times = [float(call(pt, "Get time from index", i)) for i in range(1, n_pts + 1)]
            med = float(np.median(vals))
            if med <= 40.0:
                return None

            call(pt, "Remove points between", 0.0, snd.duration + 0.1)
            if pitch_mode == "follow_guide" and guide_curve is not None:
                gt, gf0 = guide_curve
                g_med = float(np.median(gf0))
                # Whole-phrase octave alignment (never per-note!) so speaker sings comfortably in key
                oct_mult = 1.0
                while (g_med * oct_mult) / med > 1.85:
                    oct_mult *= 0.5
                while (g_med * oct_mult) / med < 0.54:
                    oct_mult *= 2.0
                g_dur = max(1e-4, float(gt[-1]))
                s_dur = max(1e-4, float(snd.duration))
                for tm in times:
                    g_pos = (tm / s_dur) * g_dur
                    raw_g = float(np.interp(g_pos, gt, gf0))
                    # Smoothly anchor 80% guide contour + 20% guide median so vocal stays warm & non-metallic
                    nf = (0.80 * raw_g + 0.20 * g_med) * oct_mult
                    nf = float(np.clip(nf, 65.0, 900.0))
                    call(pt, "Add point", tm, nf)
            elif target_hz is not None:
                t_hz = float(target_hz)
                while t_hz / med > 2.45:
                    t_hz *= 0.5
                while t_hz / med < 0.41:
                    t_hz *= 2.0
                for tm, f0 in zip(times, vals):
                    if pitch_mode == "flatten_and_shift":
                        nf = t_hz * (0.82 + 0.18 * np.clip(f0 / med, 0.78, 1.28))
                    else:
                        nf = float(np.clip(f0 * (t_hz / med), 65.0, 900.0))
                    call(pt, "Add point", tm, float(nf))
            call([manip, pt], "Replace pitch tier")

        if abs(duration_factor - 1.0) > 0.03:
            dt = call(manip, "Extract duration tier")
            call(dt, "Remove points between", 0.0, snd.duration + 0.1)
            call(dt, "Add point", snd.duration * 0.5, float(np.clip(duration_factor, 0.78, 1.25)))
            call([manip, dt], "Replace duration tier")

        out_snd = call(manip, "Get resynthesis (overlap-add)")
        arr = out_snd.values[0].astype(np.float32)
        if len(arr) >= 64 and float(np.max(np.abs(arr))) > 1e-4:
            return arr
        return None
    except Exception:
        return None
def _loop_or_trim(y: np.ndarray, target_len: int, fade_samples: int = 220) -> np.ndarray:
    """Fit clip cleanly to target length with crossfade vowel sustain if shorter."""
    if len(y) == 0 or target_len <= 0:
        return np.zeros(max(1, target_len), dtype=np.float32)
    if len(y) >= target_len:
        out = y[:target_len].copy()
    else:
        # Crossfade-loop the stable middle 60% vowel core
        n = len(y)
        core_s = int(n * 0.2)
        core_e = max(core_s + min(64, n - core_s), int(n * 0.85))
        core = y[core_s:core_e]
        if len(core) < 64:
            core = y
        xf = min(fade_samples, len(core) // 3)
        out = y[:core_e].copy()
        while len(out) < target_len:
            if xf > 4 and len(out) >= xf and len(core) >= xf:
                w = np.linspace(0.0, 1.0, xf, dtype=np.float32)
                blended = out[-xf:] * (1.0 - w) + core[:xf] * w
                out = np.concatenate([out[:-xf], blended, core[xf:]])
            else:
                out = np.concatenate([out, core])
        out = out[:target_len]

    # Tight 5ms fade-in/out to prevent clicks at cut boundaries
    fi = min(int(SR * 0.005), len(out) // 4)
    fo = min(int(SR * 0.010), len(out) // 3)
    if fi > 1:
        out[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    if fo > 1:
        out[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    return out.astype(np.float32)


def _synth_event_audio(
    src_audio: np.ndarray,
    ev: TimelineEvent,
    guide_audio: np.ndarray | None = None,
    mix_role: str = "lead",
) -> np.ndarray:
    s0 = max(0, int(ev.clip_start_ms * SR / 1000))
    s1 = min(len(src_audio), max(s0 + int(SR * 0.04), int(ev.clip_end_ms * SR / 1000)))
    raw = src_audio[s0:s1].astype(np.float32)
    if len(raw) < int(SR * 0.03):
        return np.zeros(max(1, int((ev.timeline_end_ms - ev.timeline_start_ms) * SR / 1000)), dtype=np.float32)

    target_len = max(int(SR * 0.04), int((ev.timeline_end_ms - ev.timeline_start_ms) * SR / 1000))
    if ev.visual_fx.reverse:
        raw = raw[::-1].copy()

    processed = raw
    guide_curve = None
    if ev.pitch_mode == "follow_guide" and guide_audio is not None:
        guide_curve = _extract_guide_f0_curve(guide_audio, ev.timeline_start_ms, ev.timeline_end_ms, SR)

    if ev.sung_note or ev.exact_shift:
        # Composer already measured this syllable: pitch_shift_st is the exact shift onto the melody note
        ratio = float(np.clip(target_len / max(1, len(raw)), 0.45, 2.2))
        st = ev.pitch_shift_st if ev.pitch_mode != "none" else 0.0
        tuned = _rubberband_shift_stretch(raw, st, ratio)
        if tuned is not None:
            processed = tuned
    elif ev.pitch_mode != "none" and (guide_curve is not None or ev.target_midi is not None or abs(ev.pitch_shift_st) > 0.05):
        target_hz: float | None = None
        if ev.target_midi is not None:
            target_hz = midi_to_hz(ev.target_midi)
            if ev.source_f0_hz > 0:
                base_expected = 12.0 * np.log2(target_hz / ev.source_f0_hz)
                while base_expected > 14.0:
                    base_expected -= 12.0
                while base_expected < -14.0:
                    base_expected += 12.0
                fine_st = ev.pitch_shift_st - base_expected
                if abs(fine_st) <= 2.0:
                    target_hz *= 2.0 ** (fine_st / 12.0)
        dur_factor = 1.0
        if ev.fit_duration and len(raw) > 0:
            raw_to_tgt = target_len / len(raw)
            if 0.76 <= raw_to_tgt <= 1.28:
                dur_factor = float(raw_to_tgt)

        # Primary: Rubber Band 4.0 R3 (--fine --formant) — studio clarity, ZERO metallic artifacts!
        tuned = _pitch_tune_rubberband_r3(
            raw, target_hz, ev.pitch_mode, duration_factor=dur_factor, guide_curve=guide_curve, sr=SR
        )
        if tuned is None:
            tuned = _pitch_tune_td_psola(
                raw, target_hz, ev.pitch_mode, duration_factor=dur_factor, guide_curve=guide_curve, sr=SR
            )
        if tuned is not None:
            processed = tuned
        elif target_hz is not None or abs(ev.pitch_shift_st) > 0.05:
            # Fallback: pyworld vocoder (handles extremely noisy/unvoiced shouts)
            y64 = raw.astype(np.float64)
            f0_raw, t = pw.dio(y64, SR, f0_floor=70.0, f0_ceil=750.0, frame_period=5.0)
            f0 = pw.stonemask(y64, f0_raw, t, SR)
            if float(np.mean(f0 > 0)) < 0.35:
                f0_h, t_h = pw.harvest(y64, SR, f0_floor=70.0, f0_ceil=750.0, frame_period=5.0)
                if float(np.mean(f0_h > 0)) > float(np.mean(f0 > 0)):
                    f0, t = f0_h, t_h
            sp = pw.cheaptrick(y64, f0, t, SR)
            ap = pw.d4c(y64, f0, t, SR)
            voiced_mask = f0 > 0
            hop = int(SR * 0.005)
            frame_rms = np.array([
                float(np.sqrt(np.mean(y64[i * hop: min(len(y64), i * hop + hop * 2)] ** 2) + 1e-12))
                for i in range(len(f0))
            ])
            energetic = frame_rms >= (float(np.max(frame_rms)) * 0.12)
            if np.any(voiced_mask) or (ev.pitch_mode == "flatten_and_shift" and target_hz is not None):
                use_hz = target_hz if target_hz is not None else float(np.median(f0[voiced_mask])) * (2.0 ** (ev.pitch_shift_st / 12.0))
                new_f0 = f0.copy()
                if ev.pitch_mode == "flatten_and_shift":
                    new_f0[voiced_mask | energetic] = use_hz
                    ap = np.clip(ap * 0.72, 0.0, 1.0)
                else:
                    med = float(np.median(f0[voiced_mask]))
                    new_f0[voiced_mask] = np.clip(f0[voiced_mask] * (use_hz / max(med, 1e-6)), 65.0, 1200.0)
                processed = pw.synthesize(new_f0, sp, ap, SR, frame_period=5.0).astype(np.float32)

    # Role-aware natural voice leveling (clear upfront lead, warm velvety backing pads)
    processed = _presence_and_compress_voice(processed, SR, target_rms=0.17, role=mix_role)
    if ev.fit_duration:
        # Clean trim/pad with tight 5ms/12ms fades — ZERO muddy librosa.time_stretch!
        if len(processed) >= target_len:
            out = processed[:target_len].copy()
        else:
            out = np.zeros(target_len, dtype=np.float32)
            out[: len(processed)] = processed
        fi = min(int(SR * 0.005), len(processed) // 4)
        fo = min(int(SR * 0.012), len(processed) // 3)
        if fi > 1:
            out[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
        end_p = min(len(processed), target_len)
        if fo > 1 and end_p >= fo:
            out[end_p - fo: end_p] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    else:
        out = _loop_or_trim(processed, target_len)

    gain = float(10.0 ** (ev.gain_db / 20.0))
    return (out * gain).astype(np.float32)
def render_audio_mix(edl: EDL, out_dir: Path) -> tuple[Path, Path, Path]:
    """Render vocal-forward stereo mix WAV (with automatic sidechain ducking), lead stem, and backing stem."""
    out_dir.mkdir(parents=True, exist_ok=True)
    total_samples = int(np.ceil(edl.duration_ms * SR / 1000.0)) + SR // 5
    bk_l = np.zeros(total_samples, dtype=np.float32)
    bk_r = np.zeros(total_samples, dtype=np.float32)
    lead_l = np.zeros(total_samples, dtype=np.float32)
    lead_r = np.zeros(total_samples, dtype=np.float32)
    band_l = np.zeros(total_samples, dtype=np.float32)
    band_r = np.zeros(total_samples, dtype=np.float32)
    lead_mono = np.zeros(total_samples, dtype=np.float32)
    src_cache: dict[str, np.ndarray] = {}
    for s in edl.sources:
        y, _ = sf.read(s.audio_path, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        src_cache[s.id] = y

    # 1) Load & RMS-normalize backing track cleanly so it supports (never drowns) the human voice
    if edl.backing_track.type != "none":
        if edl.backing_track.type == "preset" and edl.backing_track.preset_id:
            loops = max(1, int(np.ceil(edl.duration_ms / max(1, int(4 * 4 * 60000 / edl.bpm)))))
            bk_wav = render_preset_backing(edl.backing_track.preset_id, out_dir / "backing.wav", loops=loops)
        elif edl.backing_track.path:
            bk_wav = Path(edl.backing_track.path)
        else:
            bk_wav = None

        if bk_wav and bk_wav.exists():
            bk, bk_sr = sf.read(str(bk_wav), dtype="float32", always_2d=True)
            if bk_sr != SR:
                resamp = out_dir / "backing_44k.wav"
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(bk_wav), "-ar", str(SR), "-ac", "2", str(resamp)],
                    check=True, capture_output=True,
                )
                bk, _ = sf.read(str(resamp), dtype="float32", always_2d=True)
            if bk.shape[1] == 1:
                bk = np.repeat(bk, 2, axis=1)
            # Level backing track to consistent -16.5 dBFS RMS baseline before applying gain_db
            bk_rms = float(np.sqrt(np.mean(bk ** 2) + 1e-12))
            if bk_rms > 1e-5:
                bk = bk * (0.14 / bk_rms)
            bk_gain = float(10.0 ** (edl.backing_track.gain_db / 20.0))
            off = int(edl.backing_track.beat_offset_ms * SR / 1000)
            s_dst = max(0, off)
            s_src = max(0, -off)
            n = min(total_samples - s_dst, len(bk) - s_src)
            if n > 0:
                bk_l[s_dst: s_dst + n] = bk[s_src: s_src + n, 0] * bk_gain
                bk_r[s_dst: s_dst + n] = bk[s_src: s_src + n, 1] * bk_gain

    # Optional original Demucs guide vocals for continuous melody pitch transfer (follow_guide)
    guide_audio: np.ndarray | None = None
    if edl.backing_track.guide_vocals_path and Path(edl.backing_track.guide_vocals_path).exists():
        gy, gsr = sf.read(edl.backing_track.guide_vocals_path, dtype="float32", always_2d=False)
        if gy.ndim > 1:
            gy = np.mean(gy, axis=1)
        if gsr == SR:
            guide_audio = gy

    # 2) Synthesize and place every human instrument event
    primary_lead_id = next((t.id for t in edl.tracks if t.role in ("melody", "phrase")), None)
    for tr in edl.tracks:
        is_lead = (tr.id == primary_lead_id)
        mix_role = "lead" if is_lead else ("bass" if tr.role == "bass" else ("percussion" if tr.role == "percussion" else "harmony"))
        for ev in tr.events:
            if not ev.audio:
                continue
            src_y = src_cache.get(ev.source_id)
            if src_y is None:
                continue
            seg = _synth_event_audio(src_y, ev, guide_audio=guide_audio, mix_role=mix_role)
            start_s = max(0, int(round(ev.timeline_start_ms * SR / 1000.0)))
            end_s = min(total_samples, start_s + len(seg))
            if end_s <= start_s:
                continue
            clipped = seg[: end_s - start_s]
            pan = float(np.clip(ev.pan, -1.0, 1.0))
            gl = np.sqrt(0.5 * (1.0 - pan))
            gr = np.sqrt(0.5 * (1.0 + pan))
            if is_lead:
                lead_l[start_s:end_s] += clipped * gl
                lead_r[start_s:end_s] += clipped * gr
                lead_mono[start_s:end_s] += clipped
            else:
                band_l[start_s:end_s] += clipped * gl
                band_r[start_s:end_s] += clipped * gr

    # 2a) Lead-Priority SATB Sidechain Ducking: carve 1k-4kHz & duck Choir/Bass/Beatbox (-5.5 dB) while Lead speaks,
    #     then BLOOM the A Cappella band right back up in every breath/rest (zero overlapping dialogue clutter!)
    if float(np.max(np.abs(band_l))) > 1e-5 or float(np.max(np.abs(band_r))) > 1e-5:
        win_ld = int(SR * 0.065)
        ld_env = np.convolve(np.abs(lead_mono), np.ones(win_ld, dtype=np.float32) / win_ld, mode="same")
        ld_amt = np.clip(ld_env / 0.045, 0.0, 1.0)
        band_duck = np.clip(1.0 - 0.48 * ld_amt, 0.50, 1.0)
        sos_bmid = butter(2, [1000.0, 4200.0], btype="bandpass", fs=SR, output="sos")
        bm_l = sosfilt(sos_bmid, band_l).astype(np.float32)
        bm_r = sosfilt(sos_bmid, band_r).astype(np.float32)
        band_l = (band_l - 0.55 * ld_amt * bm_l) * band_duck
        band_r = (band_r - 0.55 * ld_amt * bm_r) * band_duck
    voc_l = lead_l + band_l
    voc_r = lead_r + band_r
    # 2b) Studio A Cappella stereo vocal plate/hall reverb glue (unifies different rooms/mics into 1 band!)
    if float(np.max(np.abs(voc_l))) > 1e-4 or float(np.max(np.abs(voc_r))) > 1e-4:
        rev_len = int(SR * 0.55)
        rng = np.random.default_rng(42)
        t_rev = np.arange(rev_len, dtype=np.float32) / float(SR)
        decay = np.exp(-t_rev / 0.16).astype(np.float32)
        pre = int(SR * 0.016)
        ir_l = rng.standard_normal(rev_len).astype(np.float32) * decay
        ir_r = rng.standard_normal(rev_len).astype(np.float32) * decay
        ir_l[:pre] = 0.0
        ir_r[:pre] = 0.0
        sos_rev_lp = butter(2, 3800.0, btype="lowpass", fs=SR, output="sos")
        ir_l = sosfilt(sos_rev_lp, ir_l).astype(np.float32)
        ir_r = sosfilt(sos_rev_lp, ir_r).astype(np.float32)
        ir_l /= float(np.sqrt(np.sum(ir_l ** 2)) + 1e-9)
        ir_r /= float(np.sqrt(np.sum(ir_r ** 2)) + 1e-9)
        from scipy.signal import fftconvolve
        wet_l = fftconvolve(voc_l, ir_l, mode="full")[:total_samples].astype(np.float32)
        wet_r = fftconvolve(voc_r, ir_r, mode="full")[:total_samples].astype(np.float32)
        # Gentle lush studio glue (15% wet) — glues choir & lead without muddying diction
        voc_l = voc_l + 0.15 * wet_l
        voc_r = voc_r + 0.15 * wet_r
    # 3) JFF Ted Chang mix rule: Dynamic 1kHz-4kHz vocal-priority mid-range carving (-4.5 dB) + smooth sidechain ducking
    win = int(SR * 0.08)
    voc_abs = np.maximum(np.abs(voc_l), np.abs(voc_r))
    kernel = np.ones(win, dtype=np.float32) / win
    env = np.convolve(voc_abs, kernel, mode="same")
    active_amt = np.clip(env / 0.055, 0.0, 1.0)
    duck = np.clip(1.0 - 0.34 * active_amt, 0.64, 1.0)
    # Carve 1kHz-4kHz out of backing track while human voice is speaking so words sit upfront without harsh gain
    if float(np.max(np.abs(bk_l))) > 1e-5:
        sos_mid = butter(2, [1000.0, 4000.0], btype="bandpass", fs=SR, output="sos")
        mid_l = sosfilt(sos_mid, bk_l).astype(np.float32)
        mid_r = sosfilt(sos_mid, bk_r).astype(np.float32)
        bk_duck_l = (bk_l - 0.45 * active_amt * mid_l) * duck
        bk_duck_r = (bk_r - 0.45 * active_amt * mid_r) * duck
    else:
        bk_duck_l = bk_l * duck
        bk_duck_r = bk_r * duck

    exact_n = int(round(edl.duration_ms * SR / 1000.0))
    mix_l = bk_duck_l[:exact_n] + voc_l[:exact_n]
    mix_r = bk_duck_r[:exact_n] + voc_r[:exact_n]
    stereo = np.stack([mix_l, mix_r], axis=1)
    peak = float(np.max(np.abs(stereo)) + 1e-9)
    if peak > 0.88:
        stereo = np.tanh(stereo / peak * 1.12) * 0.90
    else:
        stereo = np.clip(stereo, -0.92, 0.92)

    mix_path = out_dir / "mix.wav"
    lead_path = out_dir / "lead_stem.wav"
    backing_path = out_dir / "backing_stem.wav"
    sf.write(str(mix_path), stereo, SR, subtype="PCM_16")
    sf.write(str(lead_path), np.clip(lead_mono[:exact_n], -0.95, 0.95), SR, subtype="PCM_16")
    sf.write(str(backing_path), np.stack([bk_duck_l[:exact_n], bk_duck_r[:exact_n]], axis=1), SR, subtype="PCM_16")
    return mix_path, lead_path, backing_path

def _render_panel_video(edl: EDL, track_idx: int, out_mp4: Path, panel_w: int, panel_h: int) -> Path:
    """Render one track's sequence of visual clips cleanly via FFmpeg concat."""
    tr = edl.tracks[track_idx]
    src_map = {s.id: s for s in edl.sources}
    seg_dir = out_mp4.parent / f"segs_{tr.id}"
    seg_dir.mkdir(parents=True, exist_ok=True)
    concat_lines: list[str] = []

    events = sorted(tr.events, key=lambda e: e.timeline_start_ms)
    cursor_ms = 0
    seg_counter = 0
    # Pre-extract a dimmed idle freeze-frame from this track's first video clip so multi-panel bands never show dead black holes
    idle_still: Path | None = None
    if events:
        first_src = src_map.get(events[0].source_id)
        if first_src and first_src.has_video:
            cand_jpg = seg_dir / "idle_still.jpg"
            src_ar0 = first_src.width / max(1, first_src.height)
            panel_ar0 = panel_w / max(1, panel_h)
            if (src_ar0 / max(0.01, panel_ar0)) > 1.45:
                fc0 = (
                    f"[0:v]split=2[bg][fg];"
                    f"[bg]scale={panel_w}:{panel_h}:force_original_aspect_ratio=increase,crop={panel_w}:{panel_h},boxblur=18:2[bgb];"
                    f"[fg]scale={panel_w}:-2:force_original_aspect_ratio=decrease[fgs];"
                    f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,eq=brightness=-0.28:saturation=0.35[v]"
                )
                cmd0 = ["ffmpeg", "-y", "-ss", f"{events[0].clip_start_ms / 1000.0:.3f}", "-i", first_src.path, "-filter_complex", fc0, "-map", "[v]", "-vframes", "1", "-q:v", "4", str(cand_jpg)]
            else:
                cmd0 = ["ffmpeg", "-y", "-ss", f"{events[0].clip_start_ms / 1000.0:.3f}", "-i", first_src.path, "-vf", f"scale={panel_w}:{panel_h}:force_original_aspect_ratio=increase,crop={panel_w}:{panel_h},eq=brightness=-0.28:saturation=0.35", "-vframes", "1", "-q:v", "4", str(cand_jpg)]
            if subprocess.run(cmd0, check=False, capture_output=True).returncode == 0 and cand_jpg.exists():
                idle_still = cand_jpg

    def _add_black(dur_ms: int) -> None:
        nonlocal seg_counter
        if dur_ms < 20:
            return
        seg_counter += 1
        p = seg_dir / f"seg_{seg_counter:04d}.mp4"
        if idle_still is not None:
            subprocess.run([
                "ffmpeg", "-y", "-loop", "1", "-i", str(idle_still),
                "-t", f"{dur_ms / 1000.0:.3f}", "-r", "30",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-an", str(p),
            ], check=True, capture_output=True)
        else:
            subprocess.run([
                "ffmpeg", "-y", "-f", "lavfi",
                "-i", f"color=c=0x10131c:s={panel_w}x{panel_h}:r=30:d={dur_ms / 1000.0:.3f}",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-an", str(p),
            ], check=True, capture_output=True)
        concat_lines.append(f"file '{p.resolve()}'")

    for ev in events:
        if ev.timeline_start_ms > cursor_ms + 25:
            _add_black(ev.timeline_start_ms - cursor_ms)
            cursor_ms = ev.timeline_start_ms

        dur_ms = max(40, ev.timeline_end_ms - cursor_ms)
        if dur_ms <= 0:
            continue
        src = src_map.get(ev.source_id)
        if not src or not src.has_video:
            _add_black(dur_ms)
            cursor_ms += dur_ms
            continue

        seg_counter += 1
        p = seg_dir / f"seg_{seg_counter:04d}.mp4"
        clip_dur_s = max(0.05, (ev.clip_end_ms - ev.clip_start_ms) / 1000.0)
        target_dur_s = dur_ms / 1000.0
        pts_factor = np.clip(target_dur_s / clip_dur_s, 0.35, 3.0)

        crop_f = ""
        src_w, src_h = src.width, src.height
        if ev.visual_fx.crop is not None:
            cx, cy, cw, ch = ev.visual_fx.crop
            crop_f = f"crop=iw*{cw:.4f}:ih*{ch:.4f}:iw*{cx:.4f}:ih*{cy:.4f},"
            src_w, src_h = src.width * cw, src.height * ch
        src_ar = src_w / max(1, src_h)
        panel_ar = panel_w / max(1, panel_h)
        need_letterbox = (src_ar / max(0.01, panel_ar)) > 1.45

        if need_letterbox:
            flip_f = ",hflip" if ev.visual_fx.flip_h else ""
            rev_f = ",reverse" if ev.visual_fx.reverse else ""
            zw = int(panel_w * ev.visual_fx.zoom_punch) // 2 * 2
            zh = int(panel_h * ev.visual_fx.zoom_punch) // 2 * 2
            fg_w = int(panel_w * min(1.06, ev.visual_fx.zoom_punch)) // 2 * 2
            fc = (
                f"[0:v]{crop_f}setpts={pts_factor:.4f}*PTS{flip_f}{rev_f},fps=30,split=2[bg][fg];"
                f"[bg]scale={zw}:{zh}:force_original_aspect_ratio=increase,crop={panel_w}:{panel_h},boxblur=18:2[bgb];"
                f"[fg]scale={fg_w}:-2:force_original_aspect_ratio=decrease[fgs];"
                f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2:shortest=1[v]"
            )
            subprocess.run([
                "ffmpeg", "-y",
                "-ss", f"{ev.clip_start_ms / 1000.0:.3f}",
                "-t", f"{clip_dur_s:.3f}",
                "-i", src.path,
                "-filter_complex", fc, "-map", "[v]",
                "-t", f"{target_dur_s:.3f}",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-an",
                str(p),
            ], check=True, capture_output=True)
        else:
            vf_parts = [
                f"{crop_f}setpts={pts_factor:.4f}*PTS",
                f"scale={int(panel_w * ev.visual_fx.zoom_punch)}:{int(panel_h * ev.visual_fx.zoom_punch)}:force_original_aspect_ratio=increase",
                f"crop={panel_w}:{panel_h}",
            ]
            if ev.visual_fx.flip_h:
                vf_parts.append("hflip")
            if ev.visual_fx.reverse:
                vf_parts.append("reverse")
            vf_parts.append("fps=30")

            subprocess.run([
                "ffmpeg", "-y",
                "-ss", f"{ev.clip_start_ms / 1000.0:.3f}",
                "-t", f"{clip_dur_s:.3f}",
                "-i", src.path,
                "-vf", ",".join(vf_parts),
                "-t", f"{target_dur_s:.3f}",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-an",
                str(p),
            ], check=True, capture_output=True)
        concat_lines.append(f"file '{p.resolve()}'")
        cursor_ms += dur_ms

    if cursor_ms < edl.duration_ms - 25:
        _add_black(edl.duration_ms - cursor_ms)

    concat_txt = seg_dir / "concat.txt"
    concat_txt.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-t", f"{edl.duration_ms / 1000.0:.3f}", "-an", str(out_mp4),
    ], check=True, capture_output=True)
    return out_mp4

def _load_caption_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _render_caption_pngs(
    edl: EDL, out_dir: Path, canvas_w: int, canvas_h: int
) -> list[tuple[Path, float, float]]:
    """Render crisp transparent Korean caption PNGs (works on every FFmpeg without libass/freetype)."""
    if not edl.captions:
        return []
    cap_dir = out_dir / "cap_pngs"
    cap_dir.mkdir(parents=True, exist_ok=True)
    font = _load_caption_font(max(34, int(canvas_w * 0.068)))
    overlays: list[tuple[Path, float, float]] = []
    max_w = int(canvas_w * 0.90)

    for idx, cap in enumerate(edl.captions[:40]):
        txt = cap.text.replace("\n", " ").strip()
        if not txt:
            continue
        # Filter repetitive single-char STT hallucinations (e.g. "c c c c c")
        toks = txt.split()
        if len(toks) >= 5 and len(set(toks)) <= 2:
            txt = " ".join(toks[:2]) + "!!"
        if len(txt) > 22:
            txt = txt[:22].rstrip() + "…"
        img = Image.new("RGBA", (canvas_w, int(canvas_h * 0.16)), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        bbox = draw.textbbox((0, 0), txt, font=font, stroke_width=5)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        use_font = font
        if tw > max_w:
            scaled = max(24, int(font.size * max_w / max(1, tw))) if hasattr(font, "size") else 28
            use_font = _load_caption_font(scaled)
            bbox = draw.textbbox((0, 0), txt, font=use_font, stroke_width=4)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
        x = (canvas_w - tw) // 2
        y = (img.height - th) // 2 - bbox[1]
        pad_x, pad_y = 22, 12
        draw.rounded_rectangle(
            [max(8, x - pad_x), max(4, (img.height - th) // 2 - pad_y),
             min(canvas_w - 8, x + tw + pad_x), min(img.height - 4, (img.height + th) // 2 + pad_y)],
            radius=18,
            fill=(16, 18, 24, 175),
        )
        draw.text(
            (x, y), txt, font=use_font,
            fill=(255, 232, 74, 255),
            stroke_width=5, stroke_fill=(12, 14, 18, 255),
        )
        p = cap_dir / f"cap_{idx:03d}.png"
        img.save(str(p))
        overlays.append((p, cap.start_ms / 1000.0, cap.end_ms / 1000.0))
    return overlays


def render_edl(edl: EDL, out_mp4: Path, work_dir: Path | None = None) -> dict[str, Path]:
    """Render full audio+video music video MP4 plus diagnostic stems."""
    out_mp4 = out_mp4.resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    wdir = (work_dir or (out_mp4.parent / "_render_tmp")).resolve()
    wdir.mkdir(parents=True, exist_ok=True)

    mix_wav, lead_wav, backing_wav = render_audio_mix(edl, wdir)
    canvas_w, canvas_h = ASPECT_SIZES[edl.aspect_ratio]

    panel_files: list[tuple[Path, int, int]] = []
    for idx, tr in enumerate(edl.tracks):
        pw_px = max(64, int(round(tr.panel.w * canvas_w)) // 2 * 2)
        ph_px = max(64, int(round(tr.panel.h * canvas_h)) // 2 * 2)
        px = int(round(tr.panel.x * canvas_w))
        py = int(round(tr.panel.y * canvas_h))
        p_mp4 = _render_panel_video(edl, idx, wdir / f"panel_{idx}_{tr.id}.mp4", pw_px, ph_px)
        panel_files.append((p_mp4, px, py))

    cap_overlays = _render_caption_pngs(edl, wdir, canvas_w, canvas_h)
    dur_s = edl.duration_ms / 1000.0
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"color=c=0x0b0d12:s={canvas_w}x{canvas_h}:r=30:d={dur_s:.3f}",
    ]
    for p_mp4, _, _ in panel_files:
        cmd.extend(["-i", str(p_mp4)])
    for cap_png, _, _ in cap_overlays:
        cmd.extend(["-i", str(cap_png)])
    cmd.extend(["-i", str(mix_wav)])

    audio_input_idx = 1 + len(panel_files) + len(cap_overlays)
    fc_lines: list[str] = []
    prev = "[0:v]"
    for i, (_, px, py) in enumerate(panel_files):
        inp = f"[{i + 1}:v]"
        out_label = f"[v{i}]"
        fc_lines.append(f"{prev}{inp}overlay={px}:{py}:shortest=0{out_label}")
        prev = out_label

    cap_y = int(canvas_h * 0.77)
    for j, (_, cs, ce) in enumerate(cap_overlays):
        inp_idx = 1 + len(panel_files) + j
        out_label = f"[vc{j}]"
        fc_lines.append(
            f"{prev}[{inp_idx}:v]overlay=0:{cap_y}:enable='between(t,{cs:.3f},{ce:.3f})'{out_label}"
        )
        prev = out_label

    if prev == "[0:v]":
        fc_lines.append("[0:v]null[vout]")
    else:
        fc_lines.append(f"{prev}null[vout]")

    cmd.extend([
        "-filter_complex", ";".join(fc_lines),
        "-map", "[vout]",
        "-map", f"{audio_input_idx}:a",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-t", f"{dur_s:.3f}",
        "-movflags", "+faststart",
        str(out_mp4),
    ])
    subprocess.run(cmd, check=True, capture_output=True)

    return {
        "video": out_mp4,
        "mix_wav": mix_wav,
        "lead_wav": lead_wav,
        "backing_wav": backing_wav,
        "work_dir": wdir,
    }
