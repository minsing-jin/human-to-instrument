"""Strict 2-Stage Beat, Pitch, Harmonic-Key, Vocal-SNR & Native-Audio-Critic Verification."""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
from pathlib import Path
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import pyworld as pw
import soundfile as sf

from h2i.arrange import apply_edl_patches
from h2i.presets import SR, hz_to_midi, midi_to_hz
from h2i.render import render_edl
from h2i.schema import AudioCriticResult, EDL, VerificationIssue, VerificationReport


BEAT_MEDIAN_THRESHOLD_MS = 35.0
BACKING_BEAT_THRESHOLD_MS = 35.0
PITCH_MEDIAN_THRESHOLD_CENTS = 35.0
PITCH_IN_TUNE_MIN_PCT = 60.0
HARMONIC_CONSONANCE_MIN = 0.45
VOCAL_SNR_MIN_DB = 2.5


def _probe_stream_durations(mp4_path: Path) -> tuple[float, float]:
    proc = subprocess.run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_streams", str(mp4_path),
    ], check=True, capture_output=True, text=True)
    streams = json.loads(proc.stdout).get("streams", [])
    v_dur = next((float(s.get("duration", 0)) for s in streams if s.get("codec_type") == "video"), 0.0)
    a_dur = next((float(s.get("duration", 0)) for s in streams if s.get("codec_type") == "audio"), 0.0)
    return v_dur, a_dur


def _generate_audio_diagnostic_png(
    lead_y: np.ndarray,
    edl: EDL,
    measured_events: list[dict],
    out_png: Path,
    backing_beats_ms: list[float] | None = None,
) -> Path:
    """Render visual waveform + real backing beat grid + target-vs-measured F0 pitch dashboard PNG."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.2), dpi=130, sharex=True)
    fig.patch.set_facecolor("#111318")
    for ax in (ax1, ax2):
        ax.set_facecolor("#181c24")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    t_sec = np.linspace(0, len(lead_y) / SR, num=len(lead_y), endpoint=False)
    ds = max(1, len(lead_y) // 4000)
    ax1.plot(t_sec[::ds], lead_y[::ds], color="#60a5fa", linewidth=0.7, alpha=0.85)

    # Real backing track beats in faint green
    for bm in (backing_beats_ms or []):
        ax1.axvline(bm / 1000.0, color="#22c55e", linestyle=":", linewidth=0.7, alpha=0.45)

    for ev in measured_events:
        t_tgt = ev["timeline_start_ms"] / 1000.0
        t_act = (ev["timeline_start_ms"] + ev["beat_err_ms"]) / 1000.0
        ax1.axvline(t_tgt, color="#22c55e", linestyle="--", linewidth=0.8, alpha=0.65)
        bad = (abs(ev["beat_err_ms"]) > BEAT_MEDIAN_THRESHOLD_MS) or (abs(ev.get("backing_err_ms", 0.0)) > BACKING_BEAT_THRESHOLD_MS)
        ax1.axvline(t_act, color="#ef4444" if bad else "#eab308", linestyle="-", linewidth=0.95, alpha=0.85)

    ax1.set_title("Stage 1 Strict Beat Alignment (Green = Backing/Target Beat, Yellow/Red = Measured Vocal Onset)", color="#f8fafc", fontsize=10)
    ax1.set_ylabel("Amplitude", color="#cbd5e1", fontsize=8)

    for ev in measured_events:
        if ev["target_midi"] is None:
            continue
        x0 = ev["timeline_start_ms"] / 1000.0
        x1 = ev["timeline_end_ms"] / 1000.0
        ax2.hlines(ev["target_midi"], x0, x1, colors="#22c55e", linewidth=3.0, alpha=0.85)
        if ev["measured_midi"] > 0:
            bad_p = abs(ev["pitch_err_cents"]) > PITCH_MEDIAN_THRESHOLD_CENTS or ev.get("in_tune_pct", 100.0) < PITCH_IN_TUNE_MIN_PCT
            ax2.hlines(ev["measured_midi"], x0, x1, colors="#ef4444" if bad_p else "#38bdf8", linewidth=2.0)

    ax2.set_title("Stage 1 Strict Pitch Accuracy (Green = Target MIDI, Cyan/Red = Measured F0)", color="#f8fafc", fontsize=10)
    ax2.set_ylabel("MIDI Note", color="#cbd5e1", fontsize=8)
    ax2.set_xlabel("Time (seconds)", color="#cbd5e1", fontsize=8)
    ax2.grid(color="#334155", alpha=0.35, linestyle=":")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png


def _generate_storyboard_png(mp4_path: Path, edl: EDL, out_png: Path, grid: tuple[int, int] = (4, 4)) -> Path:
    cols, rows = grid
    total = cols * rows
    tmp_dir = out_png.parent / "_sb_frames"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cell_w, cell_h = 220, 320 if edl.aspect_ratio == "9:16" else 160
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)

    bar_ms = (60.0 / edl.bpm) * 4000.0
    for idx in range(total):
        t_ms = int((idx + 0.5) * edl.duration_ms / total)
        frame_jpg = tmp_dir / f"f_{idx:02d}.jpg"
        subprocess.run([
            "ffmpeg", "-y", "-ss", f"{t_ms / 1000.0:.3f}", "-i", str(mp4_path),
            "-vframes", "1", "-vf", f"scale={cell_w}:{cell_h}:force_original_aspect_ratio=decrease",
            "-q:v", "4", str(frame_jpg),
        ], check=False, capture_output=True)

        cx = (idx % cols) * cell_w
        cy = (idx // cols) * cell_h
        if frame_jpg.exists():
            im = Image.open(frame_jpg).convert("RGB")
            sheet.paste(im, (cx + (cell_w - im.width) // 2, cy + (cell_h - im.height) // 2))

        bar_num = int(t_ms // bar_ms) + 1
        beat_in_bar = int(((t_ms % bar_ms) / (bar_ms / 4.0))) + 1
        label = f"B{bar_num}.{beat_in_bar} | {t_ms / 1000.0:.2f}s"
        draw.rectangle([cx + 4, cy + 4, cx + 128, cy + 22], fill=(0, 0, 0))
        draw.text((cx + 8, cy + 7), label, fill=(255, 220, 90))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(out_png))
    return out_png


def _extract_backing_subbeats_ms(bk_y: np.ndarray, expected_bpm: float) -> tuple[list[float], list[float]]:
    """Extract real beat and 1/8-note sub-beat grid from the actual backing audio."""
    _, beat_frames = librosa.beat.beat_track(y=bk_y, sr=SR, hop_length=512, start_bpm=expected_bpm)
    beats = [float(t * 1000.0) for t in librosa.frames_to_time(beat_frames, sr=SR, hop_length=512)]
    if len(beats) < 2:
        return beats, beats
    # Build 16th/8th sub-beat grid between consecutive real beats
    subbeats: list[float] = []
    for a, b in zip(beats[:-1], beats[1:]):
        dt = b - a
        subbeats.extend([a, a + dt * 0.25, a + dt * 0.5, a + dt * 0.75])
    subbeats.append(beats[-1])
    return beats, subbeats


def critique_audio_with_gemini(
    mix_wav: Path,
    song_context: str = "",
    model: str = "google/gemini-4-hydrogen",
) -> AudioCriticResult | None:
    """Stage 2 Ruthless Native-Audio Listening Critic via OpenRouter Gemini."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        return None
    try:
        import requests
    except Exception:
        return None

    mp3_path = mix_wav.with_suffix(".critic.mp3")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(mix_wav), "-ac", "1", "-b:a", "96k", str(mp3_path)],
        check=True, capture_output=True,
    )
    b64 = base64.b64encode(mp3_path.read_bytes()).decode("ascii")

    rubric = (
        "You are a ruthless professional music producer and viral YTPMV/remix audio critic (like JFF / Schmoyoho). "
        f"Context: {song_context or 'Human-to-instrument music video remix'}.\n"
        "LISTEN CAREFULLY to the full audio track. Do NOT flatter or inflate scores! If the voice is off-beat, "
        "off-key/clashing with the backing chords, muddy, robotic, or unintelligible, give it a LOW score (1-5).\n"
        "Return ONLY valid JSON with these exact keys:\n"
        "{\n"
        '  "beat_sync_score": <int 1-10: do vocal cuts genuinely lock to the backing drums/rhythm?>,\n'
        '  "pitch_match_score": <int 1-10: do vocal pitches genuinely sound IN KEY with the backing song melody/chords?>,\n'
        '  "voice_clarity_score": <int 1-10: can you clearly hear the original human voice, words, and character?>,\n'
        '  "musical_comedy_score": <int 1-10: does it actually sound like a catchy, funny, recognizable edited song?>,\n'
        '  "verdict": "<1-2 concise sentences of honest critique>",\n'
        '  "timestamped_issues": ["<e.g. 4.2s-6.0s: vocal drags behind the beat and clashes sharp>", ...]\n'
        "}"
    )

    try:
        resp = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "max_tokens": 2000,
                "reasoning": {"effort": "low"},
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": rubric},
                        {"type": "input_audio", "input_audio": {"data": b64, "format": "mp3"}},
                    ],
                }],
            },
            timeout=90,
        )
        resp.raise_for_status()
        raw = (resp.json()["choices"][0]["message"].get("content") or "").strip()
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            return None
        parsed = json.loads(m.group(0))
        bs = int(parsed.get("beat_sync_score", 0))
        pm = int(parsed.get("pitch_match_score", 0))
        vc = int(parsed.get("voice_clarity_score", 0))
        mc = int(parsed.get("musical_comedy_score", 0))
        passed = (bs >= 7 and pm >= 7 and vc >= 7)
        return AudioCriticResult(
            model=model,
            beat_sync_score=bs,
            pitch_match_score=pm,
            voice_clarity_score=vc,
            musical_comedy_score=mc,
            passed=passed,
            verdict=str(parsed.get("verdict", "")),
            timestamped_issues=[str(x) for x in parsed.get("timestamped_issues", [])],
        )
    except Exception:
        return None


def verify_render(
    edl: EDL,
    mp4_path: Path,
    mix_wav: Path,
    lead_wav: Path,
    out_dir: Path,
    backing_wav: Path | None = None,
    enable_audio_critic: bool = False,
    song_context: str = "",
) -> VerificationReport:
    """Run STRICT Stage 1 DSP & harmonic/beat-lock checks + optional Stage 2 Gemini native-audio critic."""
    mix_y, _ = sf.read(str(mix_wav), dtype="float32", always_2d=True)
    lead_y, _ = sf.read(str(lead_wav), dtype="float32", always_2d=False)
    if lead_y.ndim > 1:
        lead_y = np.mean(lead_y, axis=1)
    bk_y = None
    if backing_wav is not None and Path(backing_wav).exists():
        bk_y, _ = sf.read(str(backing_wav), dtype="float32", always_2d=False)
        if bk_y.ndim > 1:
            bk_y = np.mean(bk_y, axis=1)

    backing_beats: list[float] = []
    backing_subbeats: list[float] = []
    if bk_y is not None and float(np.max(np.abs(bk_y))) > 1e-4:
        backing_beats, backing_subbeats = _extract_backing_subbeats_ms(bk_y, edl.bpm)

    issues: list[VerificationIssue] = []
    beat_errors: list[float] = []
    backing_beat_errors: list[float] = []
    pitch_errors: list[float] = []
    in_tune_ratios: list[float] = []
    measured_events: list[dict] = []
    primary_lead = next((t for t in edl.tracks if t.role in ("melody", "phrase")), None)
    lead_tracks = [primary_lead] if primary_lead else []

    for tr in lead_tracks:
        for ev in tr.events:
            s0 = max(0, int(ev.timeline_start_ms * SR / 1000))
            s1 = min(len(lead_y), int(ev.timeline_end_ms * SR / 1000))
            seg = lead_y[s0:s1]
            if len(seg) < int(SR * 0.03):
                continue

            # 1) Measure internal attack offset inside the event window
            hop = int(SR * 0.005)
            rms = librosa.feature.rms(y=seg, frame_length=min(512, len(seg)), hop_length=hop, center=False)[0]
            peak_rms = float(np.max(rms)) if len(rms) > 0 else 0.0
            beat_err_ms = 0.0
            if peak_rms > 1e-4:
                hits = np.where(rms >= peak_rms * 0.20)[0]
                if len(hits) > 0:
                    beat_err_ms = float(hits[0] * 5.0)
            beat_errors.append(abs(beat_err_ms))

            if abs(beat_err_ms) > BEAT_MEDIAN_THRESHOLD_MS:
                issues.append(VerificationIssue(
                    event_id=ev.id, track_id=tr.id, kind="beat_drift", severity="error",
                    measured=beat_err_ms, target=0.0, delta=beat_err_ms,
                    suggestion=f"Advance clip_start_ms by +{int(beat_err_ms)}ms to snap attack to event start.",
                ))

            # 1b) Measure distance from actual vocal onset to the REAL backing track sub-beat grid!
            actual_onset_ms = ev.timeline_start_ms + beat_err_ms
            bk_err_ms = 0.0
            if backing_subbeats:
                bk_err_ms = min(abs(actual_onset_ms - sb) for sb in backing_subbeats)
                backing_beat_errors.append(bk_err_ms)

            # 2) Strict pitch & frame-level stability measurement
            measured_midi = 0.0
            pitch_err_cents = 0.0
            ev_in_tune_pct = 100.0
            if ev.target_midi is not None and ev.pitch_mode != "none":
                y64 = seg.astype(np.float64)
                f0_raw, t = pw.dio(y64, SR, f0_floor=65.0, f0_ceil=1000.0, frame_period=5.0)
                f0 = pw.stonemask(y64, f0_raw, t, SR)
                voiced = f0[f0 > 0]
                if len(voiced) >= 3:
                    med_hz = float(np.median(voiced))
                    measured_midi = hz_to_midi(med_hz)
                    tgt_hz = midi_to_hz(ev.target_midi)
                    # Measure TRUE absolute cents (no % 1200 octave hiding!) so octave flips are caught immediately
                    frame_cents = 1200.0 * np.log2(voiced / tgt_hz)
                    pitch_err_cents = float(np.median(frame_cents))
                    ev_in_tune_pct = float(100.0 * np.mean(np.abs(frame_cents) <= 45.0))
                    pitch_errors.append(abs(pitch_err_cents))
                    if ev.pitch_mode == "flatten_and_shift":
                        in_tune_ratios.append(ev_in_tune_pct)

                    if abs(pitch_err_cents) > PITCH_MEDIAN_THRESHOLD_CENTS:
                        corr_st = round(-pitch_err_cents / 100.0, 2)
                        issues.append(VerificationIssue(
                            event_id=ev.id, track_id=tr.id, kind="pitch_error", severity="error",
                            measured=round(pitch_err_cents, 1), target=0.0, delta=round(pitch_err_cents, 1),
                            suggestion=f"Adjust pitch_shift_st by {corr_st:+.2f} st.",
                        ))
                    elif ev.pitch_mode == "flatten_and_shift" and ev_in_tune_pct < PITCH_IN_TUNE_MIN_PCT:
                        issues.append(VerificationIssue(
                            event_id=ev.id, track_id=tr.id, kind="pitch_instability", severity="warning",
                            measured=round(ev_in_tune_pct, 1), target=PITCH_IN_TUNE_MIN_PCT,
                            delta=round(PITCH_IN_TUNE_MIN_PCT - ev_in_tune_pct, 1),
                            suggestion="Replace noisy clip with a cleaner vowel clip for tighter pitch lock.",
                        ))

            measured_events.append({
                "event_id": ev.id,
                "timeline_start_ms": ev.timeline_start_ms,
                "timeline_end_ms": ev.timeline_end_ms,
                "target_midi": ev.target_midi,
                "measured_midi": measured_midi,
                "beat_err_ms": beat_err_ms,
                "backing_err_ms": bk_err_ms,
                "pitch_err_cents": pitch_err_cents,
                "in_tune_pct": ev_in_tune_pct,
            })

    # 3) Mix loudness, peak, Vocal-to-Backing SNR, and Harmonic Key Consonance
    true_peak = float(np.max(np.abs(mix_y)) + 1e-9)
    true_peak_db = float(20.0 * np.log10(true_peak))
    rms_all = float(np.sqrt(np.mean(mix_y ** 2) + 1e-12))
    lufs_approx = float(20.0 * np.log10(rms_all) - 0.691)

    vocal_snr_db = 6.0
    harmonic_consonance = 1.0
    if bk_y is not None and len(bk_y) > 0 and float(np.max(np.abs(bk_y))) > 1e-4:
        n_min = min(len(lead_y), len(bk_y))
        active_mask = np.abs(lead_y[:n_min]) > 0.015
        if np.sum(active_mask) > int(SR * 0.1):
            v_rms = float(np.sqrt(np.mean(lead_y[:n_min][active_mask] ** 2) + 1e-12))
            b_rms = float(np.sqrt(np.mean(bk_y[:n_min][active_mask] ** 2) + 1e-12))
            vocal_snr_db = round(float(20.0 * np.log10(v_rms / max(b_rms, 1e-6))), 2)
            if vocal_snr_db < VOCAL_SNR_MIN_DB:
                issues.append(VerificationIssue(
                    kind="low_vocal_snr", severity="error", measured=vocal_snr_db,
                    target=4.5, delta=round(4.5 - vocal_snr_db, 2),
                    suggestion=f"Voice buried ({vocal_snr_db:.1f} dB SNR). Lower backing_track.gain_db by -3.0 dB.",
                ))

        # True harmonic key consonance between pitched vocals and real backing track
        if pitch_errors and n_min > SR:
            ch_v = librosa.feature.chroma_cqt(y=lead_y[:n_min], sr=SR).mean(axis=1)
            ch_b = librosa.feature.chroma_cqt(y=bk_y[:n_min], sr=SR).mean(axis=1)
            denom = float(np.linalg.norm(ch_v) * np.linalg.norm(ch_b))
            if denom > 1e-6:
                harmonic_consonance = round(float(np.dot(ch_v, ch_b) / denom), 3)
                if harmonic_consonance < HARMONIC_CONSONANCE_MIN:
                    issues.append(VerificationIssue(
                        kind="key_mismatch", severity="error", measured=harmonic_consonance,
                        target=HARMONIC_CONSONANCE_MIN,
                        delta=round(HARMONIC_CONSONANCE_MIN - harmonic_consonance, 3),
                        suggestion="Lead vocal pitches clash with backing track key! Extract notes via guide.py from original vocals.",
                    ))

    if true_peak_db > -0.2:
        issues.append(VerificationIssue(
            kind="clipping", severity="error", measured=round(true_peak_db, 2),
            target=-0.8, delta=round(true_peak_db + 0.8, 2),
            suggestion="Lower backing_track.gain_db by -2.0 dB.",
        ))

    v_dur, a_dur = _probe_stream_durations(mp4_path)
    av_drift_ms = round(abs(v_dur - a_dur) * 1000.0, 1)
    if av_drift_ms > 60.0:
        issues.append(VerificationIssue(
            kind="av_drift", severity="warning", measured=av_drift_ms,
            target=0.0, delta=av_drift_ms,
            suggestion="Re-mux with exact -t duration match.",
        ))

    beat_med = round(float(np.median(beat_errors)), 1) if beat_errors else 0.0
    beat_p90 = round(float(np.percentile(beat_errors, 90)), 1) if beat_errors else 0.0
    bk_beat_med = round(float(np.median(backing_beat_errors)), 1) if backing_beat_errors else 0.0
    pitch_med = round(float(np.median(pitch_errors)), 1) if pitch_errors else 0.0
    pitch_p90 = round(float(np.percentile(pitch_errors, 90)), 1) if pitch_errors else 0.0
    in_tune_pct = round(float(np.mean(in_tune_ratios)), 1) if in_tune_ratios else 100.0

    if backing_beat_errors and bk_beat_med > BACKING_BEAT_THRESHOLD_MS:
        issues.append(VerificationIssue(
            kind="backing_beat_mismatch", severity="error", measured=bk_beat_med,
            target=BACKING_BEAT_THRESHOLD_MS, delta=round(bk_beat_med - BACKING_BEAT_THRESHOLD_MS, 1),
            suggestion="Vocal events do not land on the real backing track beat grid! Snap timeline_start_ms to backing beats.",
        ))

    diag_audio = _generate_audio_diagnostic_png(lead_y, edl, measured_events, out_dir / "diag_audio.png", backing_beats)
    diag_sb = _generate_storyboard_png(mp4_path, edl, out_dir / "diag_storyboard.png")

    critic: AudioCriticResult | None = None
    if enable_audio_critic:
        critic = critique_audio_with_gemini(mix_wav, song_context=song_context)
        if critic is not None and not critic.passed:
            issues.append(VerificationIssue(
                kind="audio_critic_fail", severity="error",
                measured=float(min(critic.beat_sync_score, critic.pitch_match_score, critic.voice_clarity_score)),
                target=7.0,
                delta=float(7 - min(critic.beat_sync_score, critic.pitch_match_score, critic.voice_clarity_score)),
                suggestion=f"Gemini audio critic rejected: {critic.verdict}",
            ))

    passed = (
        beat_med <= BEAT_MEDIAN_THRESHOLD_MS
        and bk_beat_med <= BACKING_BEAT_THRESHOLD_MS
        and pitch_med <= PITCH_MEDIAN_THRESHOLD_CENTS
        and in_tune_pct >= PITCH_IN_TUNE_MIN_PCT
        and harmonic_consonance >= HARMONIC_CONSONANCE_MIN
        and true_peak_db <= -0.2
        and vocal_snr_db >= VOCAL_SNR_MIN_DB
        and (critic is None or critic.passed)
    )

    return VerificationReport(
        passed=passed,
        beat_median_err_ms=beat_med,
        beat_p90_err_ms=beat_p90,
        backing_beat_median_err_ms=bk_beat_med,
        pitch_median_err_cents=pitch_med,
        pitch_p90_err_cents=pitch_p90,
        pitch_in_tune_pct=in_tune_pct,
        harmonic_consonance=harmonic_consonance,
        vocal_to_backing_snr_db=vocal_snr_db,
        lufs_approx=round(lufs_approx, 1),
        true_peak_db=round(true_peak_db, 2),
        av_drift_ms=av_drift_ms,
        issues=issues,
        diag_audio_path=str(diag_audio),
        diag_storyboard_path=str(diag_sb),
        audio_critic=critic,
        gemini_critique=critic.verdict if critic else None,
    )


def render_and_verify_loop(
    edl: EDL,
    out_mp4: Path,
    work_dir: Path,
    max_passes: int = 3,
    enable_audio_critic: bool = False,
    song_context: str = "",
) -> tuple[EDL, VerificationReport, dict[str, Path]]:
    """Multi-pass render -> strict DSP verify -> auto-patch -> final Gemini audio critic."""
    cur_edl = edl
    last_report: VerificationReport | None = None
    last_artifacts: dict[str, Path] = {}

    for p_idx in range(1, max_passes + 1):
        pass_dir = work_dir / f"pass_{p_idx}"
        last_artifacts = render_edl(cur_edl, out_mp4, work_dir=pass_dir)
        # Run DSP checks every pass; run Gemini listening critic on final pass (or once DSP passes)
        last_report = verify_render(
            cur_edl,
            last_artifacts["video"],
            last_artifacts["mix_wav"],
            last_artifacts["lead_wav"],
            out_dir=pass_dir,
            backing_wav=last_artifacts.get("backing_wav"),
            enable_audio_critic=False,
            song_context=song_context,
        )
        has_fixable_errors = any(
            i.kind in ("beat_drift", "pitch_error", "clipping", "low_vocal_snr")
            for i in last_report.issues
        )
        if (last_report.passed and not has_fixable_errors) or p_idx == max_passes:
            if enable_audio_critic:
                last_report = verify_render(
                    cur_edl,
                    last_artifacts["video"],
                    last_artifacts["mix_wav"],
                    last_artifacts["lead_wav"],
                    out_dir=pass_dir,
                    backing_wav=last_artifacts.get("backing_wav"),
                    enable_audio_critic=True,
                    song_context=song_context,
                )
            break

        patches: list[dict] = []
        ev_lookup = {ev.id: ev for tr in cur_edl.tracks for ev in tr.events}
        for issue in last_report.issues:
            if issue.kind == "beat_drift" and issue.event_id in ev_lookup:
                ev = ev_lookup[issue.event_id]
                shift = int(round(issue.delta))
                new_start = min(ev.clip_end_ms - 45, ev.clip_start_ms + shift)
                patches.append({
                    "op": "update_event",
                    "event_id": ev.id,
                    "fields": {"clip_start_ms": max(0, new_start)},
                })
            elif issue.kind == "pitch_error" and issue.event_id in ev_lookup:
                ev = ev_lookup[issue.event_id]
                corr_st = round(-issue.delta / 100.0, 2)
                patches.append({
                    "op": "update_event",
                    "event_id": ev.id,
                    "fields": {
                        "pitch_shift_st": round(ev.pitch_shift_st + corr_st, 2),
                    },
                })
            elif issue.kind == "clipping":
                patches.append({
                    "op": "set_backing",
                    "gain_db": round(cur_edl.backing_track.gain_db - 2.0, 1),
                })
            elif issue.kind == "low_vocal_snr":
                patches.append({
                    "op": "set_backing",
                    "gain_db": round(cur_edl.backing_track.gain_db - 3.0, 1),
                })

        if not patches:
            if enable_audio_critic:
                last_report = verify_render(
                    cur_edl, last_artifacts["video"], last_artifacts["mix_wav"],
                    last_artifacts["lead_wav"], out_dir=pass_dir,
                    backing_wav=last_artifacts.get("backing_wav"),
                    enable_audio_critic=True, song_context=song_context,
                )
            break
        cur_edl = apply_edl_patches(cur_edl, patches)

    assert last_report is not None
    return cur_edl, last_report, last_artifacts
