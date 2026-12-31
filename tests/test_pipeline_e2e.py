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

def test_lyric_director_fit_check_and_composite_backing(tmp_path: Path) -> None:
    from h2i.cloud_api import available_cloud_providers
    from h2i.lyric_director import (
        CatchphraseEntry, LyricSlot, SongLyricMap, assess_source_fit,
        compose_lyric_parody_edl, count_syllables, detect_p_center_offset_ms,
        direct_lyric_parody,
    )
    from h2i.presets import render_preset_backing
    provs = available_cloud_providers()
    assert "stems" in provs and "stt" in provs
    assert count_syllables("줴줴이야!") == 4
    assert count_syllables("L을 가져가!") == 5
    src_mp4 = _make_synthetic_human_video(tmp_path / "friend.mp4")
    bank = analyze_sources([src_mp4], tmp_path / "bank", extract_thumbs=False)
    fit = assess_source_fit(bank, has_vocal_song=True)
    assert fit.recommended_mode == "lyric_substitution"

    bk_wav = render_preset_backing("funk_130", tmp_path / "bk.wav", loops=1)
    vc_wav = render_preset_backing("funk_130", tmp_path / "vc.wav", loops=1)
    smap = SongLyricMap(
        song_path=str(bk_wav), vocals_wav=str(vc_wav), backing_wav=str(bk_wav),
        duration_ms=5000, bpm=130.0, key_label="C major", scale_pitch_classes=[0, 2, 4, 5, 7, 9, 11],
        slots=[
            LyricSlot(slot_id="slot_01", start_ms=200, end_ms=1100, duration_ms=900, text="체포하겠어", syllables=5, median_midi=64, f0_hz=329.6, rms_db=-12.0),
            LyricSlot(slot_id="slot_02", start_ms=1300, end_ms=2300, duration_ms=1000, text="지금 당장 손들어", syllables=7, median_midi=67, f0_hz=392.0, rms_db=-11.0),
            LyricSlot(slot_id="slot_03", start_ms=2500, end_ms=3400, duration_ms=900, text="꼼짝 마라", syllables=4, median_midi=64, f0_hz=329.6, rms_db=-11.0),
            LyricSlot(slot_id="slot_04", start_ms=3600, end_ms=4600, duration_ms=1000, text="체포하겠어", syllables=5, median_midi=62, f0_hz=293.7, rms_db=-11.0),
        ],
    )
    cps = [
        CatchphraseEntry(id="cp1", source_id=bank.sources[0].id, source_name="f", clip_start_ms=400, clip_end_ms=950, duration_ms=550, text="줴줴이야!", syllables=4, f0_hz=220.0),
        CatchphraseEntry(id="cp2", source_id=bank.sources[0].id, source_name="f", clip_start_ms=1200, clip_end_ms=1800, duration_ms=600, text="L을 가져가!", syllables=5, f0_hz=260.0),
    ]
    script = direct_lyric_parody(smap, cps, use_llm=False)
    assert any(a.action == "keep_original" for a in script.assignments)
    assert any(a.action == "substitute" for a in script.assignments)
    edl = compose_lyric_parody_edl(smap, bank.sources, cps, script, tmp_path / "out")
    assert Path(edl.backing_track.path).exists()
    assert len(edl.tracks[0].events) >= 2
    # render.py treats pitch_shift_st as the total shift from source_f0_hz; a 0.0 there silently cancels target_midi
    from h2i.presets import hz_to_midi
    tuned = [ev for ev in edl.tracks[0].events if ev.target_midi is not None]
    assert tuned
    for ev in tuned:
        assert abs(ev.pitch_shift_st - (ev.target_midi - hz_to_midi(ev.source_f0_hz))) < 0.02

    # Sung delivery: every substituted line becomes one event per syllable inside its lyric slot, shifts capped at ±3 st
    from h2i.lyric_director import _melody_notes
    # Pitched guide vocal: a sung-vowel-like tone (harmonics + light vibrato) at each slot's melody note
    t = np.arange(int(SR * 5.0)) / SR
    guide = np.zeros_like(t)
    for sl in smap.slots:
        m = (t >= sl.start_ms / 1000) & (t < sl.end_ms / 1000)
        f0 = 440.0 * 2 ** ((sl.median_midi - 69) / 12) * (1 + 0.004 * np.sin(2 * np.pi * 5.5 * t[m]))
        ph = 2 * np.pi * np.cumsum(f0) / SR
        guide[m] = sum(0.3 / h * np.sin(h * ph) for h in range(1, 6))
    sf.write(tmp_path / "guide.wav", guide.astype(np.float32), SR)
    smap = smap.model_copy(update={"vocals_wav": str(tmp_path / "guide.wav")})
    sung = compose_lyric_parody_edl(smap, bank.sources, cps, script, tmp_path / "out_sung", delivery="sung")
    notes = [ev for ev in sung.tracks[0].events if ev.sung_note]
    assert notes and all(ev.audio for ev in notes)
    slots = {s.slot_id: s for s in smap.slots}
    for a in (a for a in script.assignments if a.action == "substitute"):
        sl = slots[a.slot_id]
        line = [ev for ev in notes if sl.start_ms <= ev.timeline_start_ms < sl.end_ms]
        assert len(line) == next(c.syllables for c in cps if c.id == a.catchphrase_id)
        assert all(abs(ev.pitch_shift_st) <= 3.0 for ev in line)
        assert all(line[i].timeline_end_ms <= line[i + 1].timeline_start_ms for i in range(len(line) - 1))
    f0 = np.zeros(300)
    f0[10:60], f0[60:110], f0[150:200] = 261.6, 329.6, 392.0  # C4, E4, gap, G4
    assert [round(m) for _, _, m in _melody_notes(f0, 0, 3000, 3)] == [60, 64, 67]
    p_off = detect_p_center_offset_ms(bank.sources[0].audio_path, 400, 950)
    assert 0 <= p_off <= 160

    # Full delivery: every phrase is played whole (clip bounds untouched, exact retime), never overlapping
    full = compose_lyric_parody_edl(smap, bank.sources, cps, script, tmp_path / "out_full", delivery="full")
    said = [ev for ev in full.tracks[0].events if ev.audio]
    by_id = {c.id: c for c in cps}
    assert said and all(ev.exact_shift and not ev.sung_note for ev in said)
    for ev in said:
        cp = by_id[ev.clip_id]
        assert (ev.clip_start_ms, ev.clip_end_ms) == (cp.clip_start_ms, cp.clip_end_ms)
        assert 0.85 * cp.duration_ms - 1 <= ev.timeline_end_ms - ev.timeline_start_ms <= 1.2 * cp.duration_ms + 1
        assert abs(ev.pitch_shift_st) <= 3.0
    assert all(a.timeline_end_ms <= b.timeline_start_ms for a, b in zip(said, said[1:]))
    # the screen is covered end to end (no black gaps) and never mirrored
    cursor = 0
    for ev in full.tracks[0].events:
        assert ev.timeline_start_ms <= cursor + 25 and not ev.visual_fx.flip_h
        cursor = max(cursor, ev.timeline_end_ms)
    assert cursor >= smap.duration_ms - 25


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
        "build_lyric_parody_remix",
    }.issubset(tool_names)


def test_sing_makes_a_video_sing_the_song_melody(tmp_path: Path, monkeypatch) -> None:
    import h2i.sing as sing

    # a "song vocal" of four notes, a rest, then four more
    tune = [64, 67, 69, 67, None, 62, 64, 65, 64]
    parts = []
    for midi in tune:
        t = np.arange(int(SR * (0.9 if midi is None else 0.35))) / SR
        if midi is None:
            parts.append(np.zeros_like(t))
            continue
        hz = 440.0 * 2 ** ((midi - 69) / 12)
        env = np.minimum(1.0, np.minimum(t / 0.02, (t[-1] - t) / 0.05))
        parts.append(sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 5)) * env * 0.4)
    song = tmp_path / "song.wav"
    sf.write(str(song), np.concatenate(parts).astype(np.float32), SR)
    video = _make_synthetic_human_video(tmp_path / "friend.mp4")

    def _no_separation(media: Path, out_dir: Path, start_s: float = 0.0, duration_s: float | None = None):
        wav = tmp_path / f"{Path(media).stem}_voice.wav"
        subprocess.run(["ffmpeg", "-y", "-i", str(media), "-vn", "-ar", str(SR), "-ac", "1", str(wav)], check=True, capture_output=True)
        quiet = tmp_path / "bed.wav"
        if not quiet.exists():
            sf.write(str(quiet), np.zeros(int(SR * 4.1), dtype=np.float32), SR)
        return wav, quiet

    monkeypatch.setattr(sing, "separate_local", _no_separation)
    report = sing.sing_remix([video], song, tmp_path / "out", seconds=4.1)

    assert report["song_notes"] == 8
    assert report["notes_measured"] >= 6
    assert report["within_50_cents"] >= report["notes_measured"] - 2
    assert Path(report["video"]).stat().st_size > 10_000

    # no note is ever edited hard: capped pitch move, capped length change
    syllable = {"start": 0, "end": 200, "midi": 57.0}
    for midi, length in ((72, 1000), (50, 80), (58, 250)):
        _, src_ms, out_ms, shift = sing.sing_note(np.ones(SR, dtype=np.float32) * 0.1, syllable, midi, length, tmp_path, "cap")
        assert abs(shift) <= sing.MAX_SHIFT + 1 and sing.MIN_STRETCH - 0.01 <= out_ms / src_ms <= sing.MAX_STRETCH + 0.01
        assert out_ms <= length
