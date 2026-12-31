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


def _critic_measurements(mix_wav: Path, edl: EDL) -> list[dict]:
    """Per lead event: what a listener would hear, measured (sung pitch vs target, loudness, voicing)."""
    y, _ = sf.read(str(mix_wav), dtype="float32", always_2d=True)
    mono = y.mean(axis=1)
    out: list[dict] = []
    lead = next((t for t in edl.tracks if t.role in ("melody", "phrase")), None)
    for ev in (lead.events if lead else []):
        if not ev.audio:
            continue
        seg = mono[int(ev.timeline_start_ms * SR / 1000): int(ev.timeline_end_ms * SR / 1000)].astype(np.float64)
        row = {"event_id": ev.id, "t": f"{ev.timeline_start_ms / 1000:.2f}-{ev.timeline_end_ms / 1000:.2f}s", "text": ev.text,
               "target_midi": ev.target_midi, "shift_st": ev.pitch_shift_st}
        if len(seg) >= int(SR * 0.04):
            row["rms_db"] = round(float(20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)), 1)
            f0, _t = pw.harvest(seg, SR, f0_floor=75.0, f0_ceil=1000.0, frame_period=10.0)
            v = f0[f0 > 0]
            row["voiced_pct"] = round(100.0 * len(v) / max(1, len(f0)))
            if len(v) >= 4:
                row["heard_midi"] = round(float(hz_to_midi(float(np.median(v)))), 1)
        out.append(row)
    return out


def critique_render(
    mix_wav: Path,
    edl: EDL,
    diag_audio_png: Path | None,
    storyboard_png: Path | None,
    song_context: str = "",
) -> AudioCriticResult | None:
    """Stage 2 critic on the omp vision role (e.g. myproxy/devin/gemini-3-8-flash).

    The omp proxy models accept images but not audio, so the critic "listens" through what Stage 1 measured:
    the pitch/beat dashboard PNG, the 4x4 storyboard PNG, and per-event heard pitch / loudness from the mix.
    """
    from h2i.cloud_api import call_llm_json, resolve_llm_route

    route = resolve_llm_route("vision")
    if route is None:
        return None
    measures = _critic_measurements(mix_wav, edl)
    rubric = (
        "You are a ruthless producer reviewing a JFF(제프프)-style meme music video: real people's catchphrases are cut into "
        "syllables and retuned so they SING the original song's melody over its instrumental, with fast beat-synced video cuts.\n"
        f"Context: {song_context or 'human-to-instrument lyric parody'}\n"
        "Image 1 = audio dashboard (top: lead waveform + beat grid; bottom: green target MIDI vs measured pitch per note).\n"
        "Image 2 = 4x4 storyboard of the rendered video (bar.beat | time).\n"
        f"Per-event measurements from the final mix (heard_midi vs target_midi, loudness, voiced %):\n{json.dumps(measures, ensure_ascii=False)[:6000]}\n"
        "Judge as if listening: a note sounds sung when heard_midi is within ~0.5 st of target_midi and voiced_pct is high; "
        "|shift_st| near 3 risks robotic timbre; rms_db far below the others means buried words; visuals must change on beats and show faces.\n"
        "NEVER inflate scores. Return ONLY JSON:\n"
        '{"beat_sync_score": <1-10>, "pitch_match_score": <1-10>, "voice_clarity_score": <1-10>, "naturalness_score": <1-10>, '
        '"musical_comedy_score": <1-10>, "verdict": "<1-2 sentences>", "timestamped_issues": ["<t: issue>"], '
        '"recommended_patches": [{"op": "update_event", "event_id": "<id>", "fields": {"pitch_shift_st": <float>, "gain_db": <float>}}, '
        '{"op": "set_backing", "gain_db": <float>}]}'
    )
    content: list[dict] = [{"type": "text", "text": rubric}]
    for png in (diag_audio_png, storyboard_png):
        if png is not None and Path(png).exists():
            b64 = base64.b64encode(Path(png).read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    parsed = call_llm_json(content, role="vision", max_tokens=2200)
    if not parsed:
        return None
    try:
        bs, pm_, vc, ns, mc = (int(parsed.get(k, 0)) for k in (
            "beat_sync_score", "pitch_match_score", "voice_clarity_score", "naturalness_score", "musical_comedy_score"))
        rec = parsed.get("recommended_patches", [])
        return AudioCriticResult(
            model=route["model"],
            beat_sync_score=bs,
            pitch_match_score=pm_,
            voice_clarity_score=vc,
            naturalness_score=ns,
            musical_comedy_score=mc,
            passed=(bs >= 7 and pm_ >= 7 and vc >= 7 and ns >= 7),
            verdict=str(parsed.get("verdict", "")),
            timestamped_issues=[str(x) for x in parsed.get("timestamped_issues", [])],
            recommended_patches=[p for p in rec if isinstance(p, dict)] if isinstance(rec, list) else [],
        )
    except (TypeError, ValueError):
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
            if not ev.audio:
                continue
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
            onset_ms = beat_err_ms
            beat_err_ms -= ev.pickup_ms  # a deliberate lead-in is not drift
            beat_errors.append(abs(beat_err_ms))

            if abs(beat_err_ms) > BEAT_MEDIAN_THRESHOLD_MS:
                issues.append(VerificationIssue(
                    event_id=ev.id, track_id=tr.id, kind="beat_drift", severity="error",
                    measured=beat_err_ms, target=0.0, delta=beat_err_ms,
                    suggestion=f"Advance clip_start_ms by +{int(beat_err_ms)}ms to snap attack to event start.",
                ))

            # 1b) Measure distance from actual vocal onset to the REAL backing track sub-beat grid!
            actual_onset_ms = ev.timeline_start_ms + (ev.pickup_ms if ev.pickup_ms else onset_ms)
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
                if ev.exact_shift:  # same estimator the arranger used; dio drops octaves on shouted phrases
                    f0, t = pw.harvest(y64, SR, f0_floor=70.0, f0_ceil=800.0, frame_period=10.0)
                else:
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

            # Generalized Full-Phrase Completion Gate: catch mid-word cuts on lead phrases (>=260ms, non-stutter)
            clip_dur_ms = max(1, ev.clip_end_ms - ev.clip_start_ms)
            slot_dur_ms = max(1, ev.timeline_end_ms - ev.timeline_start_ms)
            is_stutter = ev.sung_note or ev.text.strip().endswith("-") or clip_dur_ms < 260
            if not is_stutter and tr.role == "phrase" and ev.fit_duration:
                if slot_dur_ms + 25 < clip_dur_ms and not ev.exact_shift:
                    issues.append(VerificationIssue(
                        event_id=ev.id, track_id=tr.id, kind="phrase_truncation", severity="error",
                        measured=float(slot_dur_ms), target=float(clip_dur_ms),
                        delta=float(clip_dur_ms - slot_dur_ms),
                        suggestion=f"Timeline slot ({slot_dur_ms}ms) cuts off full phrase ({clip_dur_ms}ms). Extend timeline_end_ms.",
                    ))
                elif len(seg) >= int(SR * 0.25):
                    tail_n = int(SR * 0.045)
                    peak_rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
                    tail_rms = float(np.sqrt(np.mean(seg[-tail_n:] ** 2) + 1e-12))
                    # Check if source audio STILL has active speech immediately after clip_end_ms
                    src_obj = next((s for s in edl.sources if s.id == ev.source_id), None)
                    if src_obj and peak_rms > 1e-4 and (tail_rms / peak_rms) > 0.42:
                        try:
                            src_y_chk, src_sr_chk = sf.read(src_obj.audio_path, dtype="float32", always_2d=False)
                            if src_y_chk.ndim > 1:
                                src_y_chk = np.mean(src_y_chk, axis=1)
                            c_e = int(ev.clip_end_ms * src_sr_chk / 1000)
                            after = src_y_chk[c_e : min(len(src_y_chk), c_e + int(src_sr_chk * 0.14))]
                            if len(after) >= int(src_sr_chk * 0.05):
                                after_rms = float(np.sqrt(np.mean(after ** 2) + 1e-12))
                                src_sub = src_y_chk[max(0, int(ev.clip_start_ms * src_sr_chk / 1000)) : c_e]
                                src_pk = float(np.sqrt(np.mean(src_sub ** 2) + 1e-12)) if len(src_sub) > 32 else peak_rms
                                if after_rms > src_pk * 0.32:
                                    issues.append(VerificationIssue(
                                        event_id=ev.id, track_id=tr.id, kind="phrase_truncation", severity="error",
                                        measured=round(after_rms / max(src_pk, 1e-6), 2), target=0.25,
                                        delta=180.0,
                                        suggestion=f"Phrase '{ev.text}' cut mid-syllable at clip_end_ms={ev.clip_end_ms}. Extend clip_end_ms by +180ms.",
                                    ))
                        except Exception:
                            pass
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
        critic = critique_render(mix_wav, edl, diag_audio, diag_sb, song_context=song_context)
        if critic is not None and not critic.passed:
            issues.append(VerificationIssue(
                kind="audio_critic_fail", severity="error",
                measured=float(min(critic.beat_sync_score, critic.pitch_match_score, critic.voice_clarity_score)),
                target=7.0,
                delta=float(7 - min(critic.beat_sync_score, critic.pitch_match_score, critic.voice_clarity_score)),
                suggestion=f"Stage 2 critic rejected: {critic.verdict}",
            ))

    truncated_count = sum(1 for iss in issues if iss.kind == "phrase_truncation")

    passed = (
        beat_med <= BEAT_MEDIAN_THRESHOLD_MS
        and bk_beat_med <= BACKING_BEAT_THRESHOLD_MS
        and pitch_med <= PITCH_MEDIAN_THRESHOLD_CENTS
        and in_tune_pct >= PITCH_IN_TUNE_MIN_PCT
        and harmonic_consonance >= HARMONIC_CONSONANCE_MIN
        and truncated_count == 0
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
        truncated_phrase_count=truncated_count,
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
    max_passes: int = 5,
    enable_audio_critic: bool = False,
    song_context: str = "",
) -> tuple[EDL, VerificationReport, dict[str, Path]]:
    """Multi-pass RSI loop: render -> strict DSP verify -> omp-routed critic -> apply DSP + critic patches."""
    cur_edl = edl
    best_edl = edl
    best_score = -10**9
    best_report: VerificationReport | None = None
    best_artifacts: dict[str, Path] = {}

    for p_idx in range(1, max_passes + 1):
        pass_dir = work_dir / f"pass_{p_idx}"
        artifacts = render_edl(cur_edl, out_mp4, work_dir=pass_dir)
        # Stage 1 DSP every pass; Stage 2 critic (omp vision role) reads that pass's dashboards + measurements
        report = verify_render(
            cur_edl,
            artifacts["video"],
            artifacts["mix_wav"],
            artifacts["lead_wav"],
            out_dir=pass_dir,
            backing_wav=artifacts.get("backing_wav"),
            enable_audio_critic=False,
            song_context=song_context,
        )
        report.pass_number = p_idx

        if enable_audio_critic:
            critic = critique_render(
                artifacts["mix_wav"], cur_edl,
                Path(report.diag_audio_path) if report.diag_audio_path else None,
                Path(report.diag_storyboard_path) if report.diag_storyboard_path else None,
                song_context=song_context,
            )
            if critic is not None:
                report.audio_critic = critic
                report.gemini_critique = critic.verdict
                if not critic.passed:
                    report.passed = False
                    min_sc = min(critic.beat_sync_score, critic.pitch_match_score, critic.voice_clarity_score, critic.naturalness_score)
                    report.issues.append(VerificationIssue(
                        kind="audio_critic_fail", severity="error",
                        measured=float(min_sc), target=7.0, delta=float(7 - min_sc),
                        suggestion=f"Pass {p_idx} critic ({critic.beat_sync_score}/{critic.pitch_match_score}/{critic.voice_clarity_score}/{critic.naturalness_score}): {critic.verdict}",
                    ))

        # Track the highest-scoring pass so we never regress!
        score = (
            (report.audio_critic.beat_sync_score + report.audio_critic.pitch_match_score
             + report.audio_critic.voice_clarity_score + report.audio_critic.naturalness_score
             + report.audio_critic.musical_comedy_score)
            if report.audio_critic
            else (100 if report.passed else 0) - len(report.issues) * 5
        )
        if score >= best_score:
            best_score = score
            best_edl = cur_edl.model_copy(deep=True)
            best_report = report
            best_artifacts = artifacts

        has_fixable = any(
            i.kind in ("beat_drift", "pitch_error", "clipping", "low_vocal_snr", "audio_critic_fail")
            for i in report.issues
        )
        if (report.passed and not has_fixable) or p_idx == max_passes:
            break

        patches: list[dict] = []
        ev_lookup = {ev.id: ev for tr in cur_edl.tracks for ev in tr.events}
        for issue in report.issues:
            if issue.kind == "beat_drift" and issue.event_id in ev_lookup:
                ev = ev_lookup[issue.event_id]
                new_start = min(ev.clip_end_ms - 45, ev.clip_start_ms + int(round(issue.delta)))
                patches.append({"op": "update_event", "event_id": ev.id, "fields": {"clip_start_ms": max(0, new_start)}})
            elif issue.kind == "pitch_error" and issue.event_id in ev_lookup:
                ev = ev_lookup[issue.event_id]
                corr_st = round(-issue.delta / 100.0, 2)
                lim = 3.0 if ev.pitch_mode == "preserve_contour" else 8.0
                new_st = round(float(np.clip(ev.pitch_shift_st + corr_st, -lim, lim)), 2)
                patches.append({"op": "update_event", "event_id": ev.id, "fields": {"pitch_shift_st": new_st}})
            elif issue.kind == "clipping":
                patches.append({"op": "set_backing", "gain_db": round(cur_edl.backing_track.gain_db - 2.0, 1)})
            elif issue.kind == "low_vocal_snr":
                patches.append({"op": "set_backing", "gain_db": round(cur_edl.backing_track.gain_db - 3.0, 1)})
            elif issue.kind == "phrase_truncation" and issue.event_id in ev_lookup:
                ev = ev_lookup[issue.event_id]
                src_obj = next((s for s in cur_edl.sources if s.id == ev.source_id), None)
                max_src_ms = src_obj.duration_ms if src_obj else (ev.clip_end_ms + 300)
                ext_ms = max(120, min(320, int(round(issue.delta))))
                new_clip_end = min(max_src_ms, ev.clip_end_ms + ext_ms)
                # Find next event start on same track so extension never overlaps the next speaker
                tr_events = next((t.events for t in cur_edl.tracks if any(e.id == ev.id for e in t.events)), [])
                next_starts = [e.timeline_start_ms for e in tr_events if e.timeline_start_ms > ev.timeline_start_ms]
                max_slot_end = (min(next_starts) - 20) if next_starts else cur_edl.duration_ms
                needed_slot_end = ev.timeline_start_ms + (new_clip_end - ev.clip_start_ms) + 40
                new_tl_end = min(max_slot_end, max(ev.timeline_end_ms, needed_slot_end))
                patches.append({
                    "op": "update_event",
                    "event_id": ev.id,
                    "fields": {"clip_end_ms": new_clip_end, "timeline_end_ms": new_tl_end},
                })

        # Merge the Stage 2 critic's structured patches (sung notes keep the ±3 st no-robot limit)
        if report.audio_critic and report.audio_critic.recommended_patches:
            for cp in report.audio_critic.recommended_patches[:8]:
                op = cp.get("op")
                if op == "set_backing" and "gain_db" in cp:
                    val = float(np.clip(float(cp["gain_db"]), -10.0, 6.0))
                    patches.append({"op": "set_backing", "gain_db": val})
                elif op == "update_event" and cp.get("event_id") in ev_lookup and isinstance(cp.get("fields"), dict):
                    safe_fields = {}
                    for k, v in cp["fields"].items():
                        if k == "pitch_mode" and v in ("follow_guide", "flatten_and_shift", "preserve_contour", "none"):
                            safe_fields[k] = v
                        elif k == "pitch_shift_st":
                            lim = 3.0 if ev_lookup[cp["event_id"]].sung_note or ev_lookup[cp["event_id"]].exact_shift else 8.0
                            safe_fields[k] = float(np.clip(float(v), -lim, lim))
                        elif k == "gain_db":
                            safe_fields[k] = float(np.clip(float(v), -6.0, 6.0))
                        elif k in ("timeline_start_ms", "timeline_end_ms", "clip_start_ms", "clip_end_ms"):
                            safe_fields[k] = max(0, int(v))
                    if safe_fields:
                        patches.append({"op": "update_event", "event_id": cp["event_id"], "fields": safe_fields})

        # Closed-loop Opus 5.6 Surgical Refiner: when Gemini 4 Neon critic rejects, have Claude Opus 5.6
        # read the full critique + DSP telemetry and synthesize exact non-truncating EDL patches!
        if report.audio_critic and not report.audio_critic.passed and p_idx < max_passes:
            try:
                from h2i.cloud_api import refine_edl_with_opus
                ev_summary = [
                    {
                        "id": ev.id, "text": ev.text,
                        "timeline_start_ms": ev.timeline_start_ms, "timeline_end_ms": ev.timeline_end_ms,
                        "clip_start_ms": ev.clip_start_ms, "clip_end_ms": ev.clip_end_ms,
                        "target_midi": ev.target_midi, "pitch_mode": ev.pitch_mode,
                        "pitch_shift_st": ev.pitch_shift_st, "gain_db": ev.gain_db,
                    }
                    for ev in (cur_edl.tracks[0].events if cur_edl.tracks else [])
                ]
                dsp_sum = {
                    "beat_ms": report.beat_median_err_ms,
                    "backing_beat_ms": report.backing_beat_median_err_ms,
                    "pitch_cents": report.pitch_median_err_cents,
                    "harmony": report.harmonic_consonance,
                    "snr_db": report.vocal_to_backing_snr_db,
                    "truncated": report.truncated_phrase_count,
                }
                opus_patches = refine_edl_with_opus(
                    ev_summary, cur_edl.backing_track.gain_db, cur_edl.bpm, cur_edl.key,
                    dsp_sum, report.audio_critic.verdict, report.audio_critic.timestamped_issues,
                )
                for op_p in opus_patches[:10]:
                    op = op_p.get("op")
                    if op == "set_backing" and "gain_db" in op_p:
                        patches.append({"op": "set_backing", "gain_db": float(np.clip(float(op_p["gain_db"]), -10.0, 4.0))})
                    elif op == "update_event" and op_p.get("event_id") in ev_lookup and isinstance(op_p.get("fields"), dict):
                        ev_cur = ev_lookup[op_p["event_id"]]
                        sf_map = {}
                        for k, v in op_p["fields"].items():
                            if k == "pitch_mode" and v in ("follow_guide", "flatten_and_shift", "preserve_contour", "none"):
                                sf_map[k] = v
                            elif k == "pitch_shift_st":
                                sf_map[k] = float(np.clip(float(v), -3.0, 3.0))
                            elif k == "gain_db":
                                sf_map[k] = float(np.clip(float(v), -4.0, 5.0))
                            elif k in ("timeline_start_ms", "timeline_end_ms", "clip_start_ms", "clip_end_ms"):
                                sf_map[k] = max(0, int(v))
                        # Enforce non-truncation invariant on refiner patches (sung notes are retimed syllables, exempt)
                        ns = sf_map.get("timeline_start_ms", ev_cur.timeline_start_ms)
                        ne = sf_map.get("timeline_end_ms", ev_cur.timeline_end_ms)
                        cd = sf_map.get("clip_end_ms", ev_cur.clip_end_ms) - sf_map.get("clip_start_ms", ev_cur.clip_start_ms)
                        if not (ev_cur.sung_note or ev_cur.exact_shift) and ne - ns < cd:
                            sf_map["timeline_end_ms"] = min(cur_edl.duration_ms - 10, ns + cd + 30)
                        if sf_map:
                            patches.append({"op": "update_event", "event_id": op_p["event_id"], "fields": sf_map})
            except Exception:
                pass

        # If naturalness < 7 and critic gave no mode patch, relax harsh flatten_and_shift -> preserve_contour
        if report.audio_critic and report.audio_critic.naturalness_score < 7 and not any(
            p.get("fields", {}).get("pitch_mode") for p in patches
        ):
            for tr in cur_edl.tracks[:1]:
                for ev in tr.events:
                    if ev.pitch_mode == "flatten_and_shift":
                        patches.append({"op": "update_event", "event_id": ev.id, "fields": {"pitch_mode": "preserve_contour"}})

        if not patches:
            break
        cur_edl = apply_edl_patches(cur_edl, patches)

    # Ensure out_mp4 holds the BEST pass (never a worse regression!)
    assert best_report is not None
    if best_artifacts.get("video") and best_edl is not cur_edl:
        best_artifacts = render_edl(best_edl, out_mp4, work_dir=work_dir / "best_final")
    return best_edl, best_report, best_artifacts
