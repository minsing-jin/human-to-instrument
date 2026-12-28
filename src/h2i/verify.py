"""2-Stage Beat, Pitch, Audio-Integrity & Visual Storyboard Verification + Auto-Refinement."""

from __future__ import annotations

import json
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
from h2i.schema import EDL, VerificationIssue, VerificationReport


BEAT_MEDIAN_THRESHOLD_MS = 35.0
PITCH_MEDIAN_THRESHOLD_CENTS = 40.0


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
) -> Path:
    """Render visual waveform + beat error + target-vs-measured F0 pitch dashboard PNG."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.2), dpi=130, sharex=True)
    fig.patch.set_facecolor("#111318")
    for ax in (ax1, ax2):
        ax.set_facecolor("#181c24")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    t_sec = np.linspace(0, len(lead_y) / SR, num=len(lead_y), endpoint=False)
    ds = max(1, len(lead_y) // 4000)
    ax1.plot(t_sec[::ds], lead_y[::ds], color="#60a5fa", linewidth=0.7, alpha=0.85, label="Lead Stem Waveform")

    for ev in measured_events:
        t_tgt = ev["timeline_start_ms"] / 1000.0
        t_act = (ev["timeline_start_ms"] + ev["beat_err_ms"]) / 1000.0
        ax1.axvline(t_tgt, color="#22c55e", linestyle="--", linewidth=0.8, alpha=0.65)
        col = "#ef4444" if abs(ev["beat_err_ms"]) > BEAT_MEDIAN_THRESHOLD_MS else "#eab308"
        ax1.axvline(t_act, color=col, linestyle="-", linewidth=0.9, alpha=0.8)

    ax1.set_title("Stage 1 Beat Alignment (Green dashed = Target Beat, Yellow/Red = Measured Onset)", color="#f8fafc", fontsize=10)
    ax1.set_ylabel("Amplitude", color="#cbd5e1", fontsize=8)

    # Bottom panel: Target MIDI vs Measured F0
    for ev in measured_events:
        if ev["target_midi"] is None:
            continue
        x0 = ev["timeline_start_ms"] / 1000.0
        x1 = ev["timeline_end_ms"] / 1000.0
        ax2.hlines(ev["target_midi"], x0, x1, colors="#22c55e", linewidth=3.0, alpha=0.85)
        if ev["measured_midi"] > 0:
            col = "#ef4444" if abs(ev["pitch_err_cents"]) > PITCH_MEDIAN_THRESHOLD_CENTS else "#38bdf8"
            ax2.hlines(ev["measured_midi"], x0, x1, colors=col, linewidth=2.0, linestyles="-")

    ax2.set_title("Stage 1 Pitch Accuracy (Green = Target MIDI, Cyan/Red = Measured F0)", color="#f8fafc", fontsize=10)
    ax2.set_ylabel("MIDI Note", color="#cbd5e1", fontsize=8)
    ax2.set_xlabel("Time (seconds)", color="#cbd5e1", fontsize=8)
    ax2.grid(color="#334155", alpha=0.35, linestyle=":")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png


def _generate_storyboard_png(mp4_path: Path, edl: EDL, out_png: Path, grid: tuple[int, int] = (4, 4)) -> Path:
    """Extract a 4x4 timestamped contact sheet so Claude Code / GPT can inspect visual cuts."""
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
            ox = cx + (cell_w - im.width) // 2
            oy = cy + (cell_h - im.height) // 2
            sheet.paste(im, (ox, oy))

        bar_num = int(t_ms // bar_ms) + 1
        beat_in_bar = int(((t_ms % bar_ms) / (bar_ms / 4.0))) + 1
        label = f"B{bar_num}.{beat_in_bar} | {t_ms / 1000.0:.2f}s"
        draw.rectangle([cx + 4, cy + 4, cx + 128, cy + 22], fill=(0, 0, 0))
        draw.text((cx + 8, cy + 7), label, fill=(255, 220, 90))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(out_png))
    return out_png


def verify_render(
    edl: EDL,
    mp4_path: Path,
    mix_wav: Path,
    lead_wav: Path,
    out_dir: Path,
    backing_wav: Path | None = None,
) -> VerificationReport:
    """Run Stage 1 deterministic DSP & A/V verification + generate visual diagnostic PNGs."""
    mix_y, _ = sf.read(str(mix_wav), dtype="float32", always_2d=True)
    lead_y, _ = sf.read(str(lead_wav), dtype="float32", always_2d=False)
    if lead_y.ndim > 1:
        lead_y = np.mean(lead_y, axis=1)
    bk_y = None
    if backing_wav is not None and Path(backing_wav).exists():
        bk_y, _ = sf.read(str(backing_wav), dtype="float32", always_2d=False)
        if bk_y.ndim > 1:
            bk_y = np.mean(bk_y, axis=1)
    issues: list[VerificationIssue] = []
    beat_errors: list[float] = []
    pitch_errors: list[float] = []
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

            # 1) Measure onset offset inside the event window (5ms resolution)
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
                    event_id=ev.id,
                    track_id=tr.id,
                    kind="beat_drift",
                    severity="error",
                    measured=beat_err_ms,
                    target=0.0,
                    delta=beat_err_ms,
                    suggestion=f"Advance clip_start_ms by +{int(beat_err_ms)}ms to snap attack to beat.",
                ))

            # 2) Measure actual F0 pitch error in cents vs target MIDI
            measured_midi = 0.0
            pitch_err_cents = 0.0
            if ev.target_midi is not None and ev.pitch_mode != "none":
                y64 = seg.astype(np.float64)
                f0_raw, t = pw.dio(y64, SR, f0_floor=65.0, f0_ceil=1000.0, frame_period=5.0)
                f0 = pw.stonemask(y64, f0_raw, t, SR)
                voiced = f0[f0 > 0]
                if len(voiced) >= 3:
                    med_hz = float(np.median(voiced))
                    measured_midi = hz_to_midi(med_hz)
                    tgt_hz = midi_to_hz(ev.target_midi)
                    pitch_err_cents = float(1200.0 * np.log2(med_hz / tgt_hz))
                    # Fold octave ambiguity only if > 900 cents
                    while pitch_err_cents > 600.0:
                        pitch_err_cents -= 1200.0
                    while pitch_err_cents < -600.0:
                        pitch_err_cents += 1200.0
                    pitch_errors.append(abs(pitch_err_cents))

                    if abs(pitch_err_cents) > PITCH_MEDIAN_THRESHOLD_CENTS:
                        corr_st = round(-pitch_err_cents / 100.0, 2)
                        issues.append(VerificationIssue(
                            event_id=ev.id,
                            track_id=tr.id,
                            kind="pitch_error",
                            severity="error",
                            measured=round(pitch_err_cents, 1),
                            target=0.0,
                            delta=round(pitch_err_cents, 1),
                            suggestion=f"Adjust pitch_shift_st by {corr_st:+.2f} st.",
                        ))

            measured_events.append({
                "event_id": ev.id,
                "timeline_start_ms": ev.timeline_start_ms,
                "timeline_end_ms": ev.timeline_end_ms,
                "target_midi": ev.target_midi,
                "measured_midi": measured_midi,
                "beat_err_ms": beat_err_ms,
                "pitch_err_cents": pitch_err_cents,
            })

    # 3) Mix loudness, peak, Vocal-to-Backing SNR audibility gate, and A/V sync
    true_peak = float(np.max(np.abs(mix_y)) + 1e-9)
    true_peak_db = float(20.0 * np.log10(true_peak))
    rms_all = float(np.sqrt(np.mean(mix_y ** 2) + 1e-12))
    lufs_approx = float(20.0 * np.log10(rms_all) - 0.691)

    vocal_snr_db = 6.0
    if bk_y is not None and len(bk_y) > 0:
        n_min = min(len(lead_y), len(bk_y))
        active_mask = np.abs(lead_y[:n_min]) > 0.015
        if np.sum(active_mask) > int(SR * 0.1):
            v_rms = float(np.sqrt(np.mean(lead_y[:n_min][active_mask] ** 2) + 1e-12))
            b_rms = float(np.sqrt(np.mean(bk_y[:n_min][active_mask] ** 2) + 1e-12))
            vocal_snr_db = round(float(20.0 * np.log10(v_rms / max(b_rms, 1e-6))), 2)
            if vocal_snr_db < 2.5:
                issues.append(VerificationIssue(
                    kind="low_vocal_snr",
                    severity="error",
                    measured=vocal_snr_db,
                    target=4.5,
                    delta=round(4.5 - vocal_snr_db, 2),
                    suggestion=f"Voice is buried under backing ({vocal_snr_db:.1f} dB SNR). Lower backing_track.gain_db by -3.0 dB.",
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
    pitch_med = round(float(np.median(pitch_errors)), 1) if pitch_errors else 0.0
    pitch_p90 = round(float(np.percentile(pitch_errors, 90)), 1) if pitch_errors else 0.0

    diag_audio = _generate_audio_diagnostic_png(lead_y, edl, measured_events, out_dir / "diag_audio.png")
    diag_sb = _generate_storyboard_png(mp4_path, edl, out_dir / "diag_storyboard.png")

    passed = (
        beat_med <= BEAT_MEDIAN_THRESHOLD_MS
        and pitch_med <= PITCH_MEDIAN_THRESHOLD_CENTS
        and true_peak_db <= -0.2
        and vocal_snr_db >= 2.5
    )

    return VerificationReport(
        passed=passed,
        beat_median_err_ms=beat_med,
        beat_p90_err_ms=beat_p90,
        pitch_median_err_cents=pitch_med,
        pitch_p90_err_cents=pitch_p90,
        vocal_to_backing_snr_db=vocal_snr_db,
        lufs_approx=round(lufs_approx, 1),
        true_peak_db=round(true_peak_db, 2),
        av_drift_ms=av_drift_ms,
        issues=issues,
        diag_audio_path=str(diag_audio),
        diag_storyboard_path=str(diag_sb),
    )

def render_and_verify_loop(
    edl: EDL,
    out_mp4: Path,
    work_dir: Path,
    max_passes: int = 3,
) -> tuple[EDL, VerificationReport, dict[str, Path]]:
    """Multi-pass render -> DSP verify -> auto-patch loop until beat & pitch gates pass."""
    cur_edl = edl
    last_report: VerificationReport | None = None
    last_artifacts: dict[str, Path] = {}

    for p_idx in range(1, max_passes + 1):
        pass_dir = work_dir / f"pass_{p_idx}"
        last_artifacts = render_edl(cur_edl, out_mp4, work_dir=pass_dir)
        last_report = verify_render(
            cur_edl,
            last_artifacts["video"],
            last_artifacts["mix_wav"],
            last_artifacts["lead_wav"],
            out_dir=pass_dir,
            backing_wav=last_artifacts.get("backing_wav"),
        )
        has_fixable_errors = any(
            i.kind in ("beat_drift", "pitch_error", "clipping", "low_vocal_snr")
            for i in last_report.issues
        )
        if (last_report.passed and not has_fixable_errors) or p_idx == max_passes:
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
                        "pitch_mode": "flatten_and_shift",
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
            break
        cur_edl = apply_edl_patches(cur_edl, patches)

    assert last_report is not None
    return cur_edl, last_report, last_artifacts
