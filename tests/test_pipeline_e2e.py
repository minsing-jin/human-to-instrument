"""End-to-end tests for h2i analyze -> arrange -> render -> multi-pass verify & MCP tools."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
import numpy as np
import soundfile as sf

from h2i.analyze import analyze_sources
from h2i.arrange import apply_edl_patches, generate_edl
from h2i.mcp_server import list_presets, mcp
from h2i.presets import SR
from h2i.verify import render_and_verify_loop


def _make_synthetic_human_video(out_mp4: Path) -> Path:
    """Create a realistic 4.5s human-like video (pitched vowels + percussive claps + animated frames)."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    dur = 4.5
    n = int(SR * dur)
    audio = np.zeros(n, dtype=np.float32)

    def _vowel_burst(start_s: float, length_s: float, f0: float) -> None:
        s0 = int(start_s * SR)
        m = int(length_s * SR)
        t = np.linspace(0, length_s, m, endpoint=False)
        # Harmonic vocal-like buzz (fundamental + 2nd + 3rd + 4th formants)
        sig = (
            0.55 * np.sin(2 * np.pi * f0 * t)
            + 0.30 * np.sin(2 * np.pi * 2 * f0 * t)
            + 0.18 * np.sin(2 * np.pi * 3 * f0 * t)
            + 0.08 * np.sin(2 * np.pi * 4 * f0 * t)
        )
        env = np.minimum(1.0, t / 0.015) * np.minimum(1.0, (length_s - t) / 0.025)
        audio[s0: s0 + m] += (sig * env * 0.65).astype(np.float32)

    def _clap_hit(start_s: float, length_s: float = 0.09) -> None:
        rng = np.random.default_rng(int(start_s * 1000))
        s0 = int(start_s * SR)
        m = int(length_s * SR)
        t = np.linspace(0, length_s, m, endpoint=False)
        sig = rng.standard_normal(m) * np.exp(-t * 40.0)
        audio[s0: s0 + m] += (sig * 0.7).astype(np.float32)

    # Sustained vowels (melodic candidates) + phrases + short percussive hits
    _vowel_burst(0.20, 0.55, 220.0)   # A3
    _clap_hit(1.05, 0.08)
    _vowel_burst(1.35, 0.65, 246.94)  # B3
    _clap_hit(2.30, 0.09)
    _vowel_burst(2.65, 0.75, 196.0)   # G3
    _vowel_burst(3.65, 0.50, 261.63)  # C4

    wav_path = out_mp4.with_suffix(".wav")
    sf.write(str(wav_path), audio, SR, subtype="PCM_16")

    subprocess.run([
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size=320x240:rate=30:duration={dur}",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-shortest",
        str(out_mp4),
    ], check=True, capture_output=True)
    return out_mp4


def test_melodic_instrument_pipeline_passes_beat_and_pitch_gates(tmp_path: Path) -> None:
    src_mp4 = _make_synthetic_human_video(tmp_path / "friend.mp4")
    work = tmp_path / "work"

    bank = analyze_sources([src_mp4], work, extract_thumbs=True)
    assert len(bank.sources) == 1
    assert len(bank.clips) >= 4
    assert any(c.role == "vowel" and c.f0_hz > 150 for c in bank.clips)
    assert any(c.role == "percussion" for c in bank.clips)

    edl = generate_edl(bank, mode="melodic_instrument", preset_id="ode_128", aspect_ratio="9:16", loops=1)
    assert len(edl.tracks) == 3

    out_mp4 = work / "ode_remix.mp4"
    final_edl, report, artifacts = render_and_verify_loop(edl, out_mp4, work_dir=work / "passes", max_passes=3)

    assert artifacts["video"].exists() and artifacts["video"].stat().st_size > 10_000
    assert Path(report.diag_audio_path).exists()
    assert Path(report.diag_storyboard_path).exists()
    assert report.passed, f"Verification failed: {report.model_dump_json(indent=2)}"
    assert report.beat_median_err_ms <= 35.0
    assert report.pitch_median_err_cents <= 40.0
    assert report.true_peak_db <= -0.2

    # Test surgical EDL patching
    lead_ev_id = final_edl.tracks[0].events[0].id
    patched = apply_edl_patches(final_edl, [
        {"op": "update_event", "event_id": lead_ev_id, "fields": {"flip_h": True, "pitch_shift_st": 3.0}}
    ])
    assert patched.tracks[0].events[0].visual_fx.flip_h is True
    assert patched.tracks[0].events[0].pitch_shift_st == 3.0


def test_dialogue_flow_and_rap_beat_modes_render_cleanly(tmp_path: Path) -> None:
    src_mp4 = _make_synthetic_human_video(tmp_path / "friend.mp4")
    from h2i.presets import render_preset_backing
    user_beat = render_preset_backing("boombap_95", tmp_path / "user_rap_beat.wav", loops=2)
    bank = analyze_sources([src_mp4], tmp_path / "bank", music_path=user_beat, extract_thumbs=False)

    for mode, preset in [
        ("rap_beat", None),
        ("dialogue_musical", "musical_110"),
        ("flow_mashup", "funk_130"),
    ]:
        edl = generate_edl(bank, mode=mode, preset_id=preset, aspect_ratio="1:1", loops=1)
        out_mp4 = tmp_path / f"{mode}.mp4"
        _, report, _ = render_and_verify_loop(edl, out_mp4, work_dir=tmp_path / f"w_{mode}", max_passes=2)
        assert out_mp4.exists()
        assert report.beat_median_err_ms <= 35.0
        assert report.true_peak_db <= -0.2


def test_generalized_human_instrument_compiler_and_acappella(tmp_path: Path) -> None:
    from h2i.instrument import (
        analyze_song_key_and_grid, compile_human_instrument,
        compose_instrument_edl, compose_video_acappella_edl,
        compose_gokseong_hybrid_edl, find_silence_bounded_phrase,
    )
    from h2i.presets import render_preset_backing
    src_mp4 = _make_synthetic_human_video(tmp_path / "friend.mp4")
    song_wav = render_preset_backing("funk_130", tmp_path / "song.wav", loops=2)
    bank = analyze_sources([src_mp4], tmp_path / "inst_bank", extract_thumbs=False)
    profile = compile_human_instrument(bank, priority_keywords=["vowel"])
    assert len(profile.signatures) >= 1
    assert len(profile.melodic_notes) >= 1
    song = analyze_song_key_and_grid(song_wav)
    assert len(song.scale_pitch_classes) == 7
    edl = compose_instrument_edl(profile, song, max_duration_ms=8000)
    assert len(edl.tracks[0].events) >= 3
    # Verify Pure Human Video A Cappella (zero external backing track, 4 vocal layers)
    aca = compose_video_acappella_edl(profile, bpm=112.0, bars=4, aspect_ratio="9:16")
    assert aca.backing_track.type == "none"
    assert len(aca.tracks) == 4
    assert all(len(t.events) >= 1 for t in aca.tracks)
    # Verify generalized full-phrase completion invariant (no non-stutter lead event truncated by its slot)
    for ev in aca.tracks[0].events:
        if not ev.text.strip().endswith("-"):
            assert (ev.timeline_end_ms - ev.timeline_start_ms) + 25 >= (ev.clip_end_ms - ev.clip_start_ms)
    cs, ce, f0 = find_silence_bounded_phrase(bank.sources[0].audio_path, 450, 750)
    assert ce > cs + 100 and f0 > 0.0
    # Verify Gokseong Hybrid (syllable melodic pitch-riff sequencer + full-phrase punchlines)
    gk = compose_gokseong_hybrid_edl(profile, bpm=116.0, bars=4, aspect_ratio="9:16")
    assert gk.backing_track.type == "none" and len(gk.tracks) == 4
    assert len(gk.tracks[0].events) >= 1 and len(gk.tracks[1].events) >= 6

def test_mcp_server_exposes_expected_tools() -> None:
    presets = json.loads(list_presets())
    assert len(presets) == 5
    tool_names = set(mcp._tool_manager._tools.keys())
    assert {
        "list_presets",
        "extract_reference_song_guide",
        "analyze_video_sources",
        "create_remix_edl",
        "patch_remix_edl",
        "render_and_verify_remix",
        "auto_human_to_instrument",
        "build_human_instrument_remix",
    }.issubset(tool_names)
