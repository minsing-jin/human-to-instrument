"""Command-line interface for human-to-instrument (used directly or by Agent Skills)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from h2i.analyze import analyze_sources
from h2i.arrange import apply_edl_patches, generate_edl, save_edl
from h2i.presets import list_presets_summary
from h2i.render import render_edl
from h2i.schema import ClipBank, EDL
from h2i.verify import render_and_verify_loop, verify_render


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="h2i",
        description="Edit-only human-to-instrument music video CLI (Skill & MCP engine).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # presets
    sub.add_parser("presets", help="List built-in CC0 Content-ID-safe musical presets")

    # analyze
    p_an = sub.add_parser("analyze", help="Analyze 1..N human videos (+ optional song) into clip_bank.json")
    p_an.add_argument("--sources", nargs="+", required=True, help="Input video/audio paths")
    p_an.add_argument("--music", default=None, help="Optional reference song/music path")
    p_an.add_argument("--out-dir", required=True, help="Workspace output directory")
    p_an.add_argument("--stt", action="store_true", help="Enable optional faster-whisper word timestamps")
    p_an.add_argument("--no-thumbs", action="store_true", help="Skip thumbnail extraction")

    # arrange
    p_ar = sub.add_parser("arrange", help="Generate an initial Canonical EDL JSON from a ClipBank")
    p_ar.add_argument("--bank", required=True, help="Path to clip_bank.json")
    p_ar.add_argument("--mode", choices=["rap_beat", "dialogue_musical", "melodic_instrument", "flow_mashup"], default="rap_beat")
    p_ar.add_argument("--preset", default=None, help="Preset ID (funk_130, musical_110, ytpmv_150, boombap_95, ode_128)")
    p_ar.add_argument("--aspect", choices=["9:16", "1:1", "16:9"], default="9:16")
    p_ar.add_argument("--loops", type=int, default=1)
    p_ar.add_argument("--out", required=True, help="Output EDL JSON path")

    # patch
    p_pa = sub.add_parser("patch", help="Apply surgical JSON patches to an existing EDL")
    p_pa.add_argument("--edl", required=True, help="Input EDL JSON path")
    p_pa.add_argument("--patches-json", required=True, help="JSON array string or path to JSON patch file")
    p_pa.add_argument("--out", required=True, help="Output EDL JSON path")

    # render
    p_re = sub.add_parser("render", help="Render an EDL JSON to MP4 + stems")
    p_re.add_argument("--edl", required=True, help="Input EDL JSON path")
    p_re.add_argument("--out", required=True, help="Output MP4 path")
    p_re.add_argument("--work-dir", default=None, help="Intermediate directory")

    # verify
    p_ve = sub.add_parser("verify", help="Run Stage 1 DSP beat/pitch verification + PNG diagnostic sheets")
    p_ve.add_argument("--edl", required=True)
    p_ve.add_argument("--video", required=True)
    p_ve.add_argument("--mix-wav", required=True)
    p_ve.add_argument("--lead-wav", required=True)
    p_ve.add_argument("--out-dir", required=True)

    # auto (one-shot analyze -> arrange -> multi-pass render & verify loop)
    p_au = sub.add_parser("auto", help="End-to-end analyze -> arrange -> multi-pass verified render")
    p_au.add_argument("--sources", nargs="+", required=True)
    p_au.add_argument("--music", default=None)
    p_au.add_argument("--mode", choices=["rap_beat", "dialogue_musical", "melodic_instrument", "flow_mashup"], default="rap_beat")
    p_au.add_argument("--preset", default=None)
    p_au.add_argument("--aspect", choices=["9:16", "1:1", "16:9"], default="9:16")
    p_au.add_argument("--loops", type=int, default=1)
    p_au.add_argument("--max-passes", type=int, default=5)
    p_au.add_argument("--stt", action="store_true", help="Enable faster-whisper speech/caption extraction")
    p_au.add_argument("--isolate-vocals", action="store_true", help="Run Demucs vocal isolation on noisy source videos")
    p_au.add_argument("--critic", action="store_true", help="Enable Stage 2 Gemini native-audio listening critic & RSI patching")
    p_au.add_argument("--out-dir", required=True)

    # instrument (generalized Human-to-Instrument profile + key-matched 5-pass RSI pipeline)
    p_in = sub.add_parser("instrument", help="Compile 1..N human videos into a key-matched instrument or Pure Video A Cappella + 5-pass RSI")
    p_in.add_argument("--sources", nargs="+", required=True, help="Input human video files")
    p_in.add_argument("--music", default=None, help="Target song/instrumental audio path (omit for Pure Video A Cappella)")
    p_in.add_argument("--style", choices=["ensemble_hook", "acappella", "gokseong_hybrid"], default="ensemble_hook")
    p_in.add_argument("--bpm", type=float, default=112.0, help="BPM when running pure acappella mode")
    p_in.add_argument("--keywords", nargs="*", default=[], help="Signature catchphrase keywords to prioritize")
    p_in.add_argument("--aspect", choices=["9:16", "1:1", "16:9"], default="9:16")
    p_in.add_argument("--duration-ms", type=int, default=18000)
    p_in.add_argument("--max-passes", type=int, default=5)
    p_in.add_argument("--no-isolate", action="store_true", help="Skip Demucs source vocal isolation")
    p_in.add_argument("--critic", action="store_true", help="Enable Stage 2 Gemini native-audio listening critic")
    p_in.add_argument("--out-dir", required=True)

    # studio (real lightweight Web Alignment Studio wired to local h2i engine)
    p_st = sub.add_parser("studio", help="Launch lightweight local Web Alignment Studio (Video/Music Embed + Drag/Click Timeline Editor)")
    p_st.add_argument("--host", default="127.0.0.1")
    p_st.add_argument("--port", type=int, default=8765)
    p_st.add_argument("--workspace", default="tmp/studio_work", help="Directory for studio projects and renders")

    # lyric-remix (JFF-style famous vocal song lyric substitution with automatic source fit_check & LyricSlotDirector)
    p_lr = sub.add_parser("lyric-remix", help="Replace a famous vocal song's sung lyrics with human catchphrases (automatic fit_check + LyricSlotDirector)")
    p_lr.add_argument("--sources", nargs="+", required=True, help="Input human video files")
    p_lr.add_argument("--song", required=True, help="Famous vocal song audio/video path (with original vocals)")
    p_lr.add_argument("--instrumental", default=None, help="Optional clean studio/karaoke MR path (auto-synced at sample precision for 0% vocal bleed, zero local ML)")
    p_lr.add_argument("--start-s", type=float, default=0.0, help="Song chorus start second")
    p_lr.add_argument("--duration-s", type=float, default=20.0, help="Song slice duration in seconds")
    p_lr.add_argument("--language", default="ko", help="Song lyric language (ko/en/auto)")
    p_lr.add_argument("--intent", default="", help="Optional one-line comedy concept (leave blank for automatic direction)")
    p_lr.add_argument("--aspect", choices=["9:16", "1:1", "16:9"], default="9:16")
    p_lr.add_argument("--delivery", choices=["full", "sung", "phrase"], default="full", help="full = every catchphrase said whole, placed and tuned on the melody line by the arranger; sung = one syllable per melody note; phrase = whole catchphrase dropped into the lyric slot")
    p_lr.add_argument("--max-passes", type=int, default=3)
    p_lr.add_argument("--critic", action="store_true", help="Enable Stage 2 critic on the omp vision model (reads diag dashboards + per-note measurements)")
    p_lr.add_argument("--out-dir", required=True)
    # sing (automatic: any person's video + any song -> the person sings the melody)
    p_sg = sub.add_parser("sing", help="Turn a person's video into the singer of a song (automatic: voice separation, notes, syllables, edit)")
    p_sg.add_argument("--sources", nargs="+", required=True, help="Videos of the person(s); background music is removed")
    p_sg.add_argument("--song", required=True, help="Song with its original vocal (audio or video)")
    p_sg.add_argument("--start-s", type=float, default=0.0)
    p_sg.add_argument("--duration-s", type=float, default=20.0)
    p_sg.add_argument("--plan", default=None, help="Edited plan.json from an earlier run (which phrase goes on which line / rest)")
    p_sg.add_argument("--acappella", action="store_true", help="No instrumental: voice only")
    p_sg.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)

    if args.cmd == "presets":
        print(json.dumps(list_presets_summary(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "analyze":
        bank = analyze_sources(
            [Path(p) for p in args.sources],
            Path(args.out_dir),
            music_path=Path(args.music) if args.music else None,
            enable_stt=args.stt,
            extract_thumbs=not args.no_thumbs,
        )
        print(json.dumps({
            "bank_path": str((Path(args.out_dir) / "clip_bank.json").resolve()),
            "sources": len(bank.sources),
            "clips": len(bank.clips),
            "by_role": {
                r: sum(1 for c in bank.clips if c.role == r)
                for r in ("phrase", "vowel", "percussion")
            },
            "reference_bpm": bank.reference_music.bpm if bank.reference_music else None,
        }, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "arrange":
        bank = ClipBank.model_validate_json(Path(args.bank).read_text(encoding="utf-8"))
        edl = generate_edl(bank, mode=args.mode, preset_id=args.preset, aspect_ratio=args.aspect, loops=args.loops)
        out = save_edl(edl, Path(args.out))
        print(json.dumps({
            "edl_path": str(out.resolve()),
            "mode": edl.mode,
            "bpm": edl.bpm,
            "duration_ms": edl.duration_ms,
            "tracks": len(edl.tracks),
            "total_events": sum(len(t.events) for t in edl.tracks),
        }, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "patch":
        edl = EDL.model_validate_json(Path(args.edl).read_text(encoding="utf-8"))
        raw = args.patches_json
        if Path(raw).exists():
            patches = json.loads(Path(raw).read_text(encoding="utf-8"))
        else:
            patches = json.loads(raw)
        updated = apply_edl_patches(edl, patches)
        out = save_edl(updated, Path(args.out))
        print(json.dumps({"edl_path": str(out.resolve()), "patches_applied": len(patches)}, indent=2))
        return 0

    if args.cmd == "render":
        edl = EDL.model_validate_json(Path(args.edl).read_text(encoding="utf-8"))
        art = render_edl(edl, Path(args.out), work_dir=Path(args.work_dir) if args.work_dir else None)
        print(json.dumps({k: str(v) for k, v in art.items()}, indent=2))
        return 0

    if args.cmd == "verify":
        edl = EDL.model_validate_json(Path(args.edl).read_text(encoding="utf-8"))
        rep = verify_render(edl, Path(args.video), Path(args.mix_wav), Path(args.lead_wav), Path(args.out_dir))
        print(rep.model_dump_json(indent=2))
        return 0 if rep.passed else 2

    if args.cmd == "auto":
        out_dir = Path(args.out_dir).resolve()
        bank = analyze_sources(
            [Path(p) for p in args.sources],
            out_dir,
            music_path=Path(args.music) if args.music else None,
            enable_stt=args.stt,
            isolate_vocals=args.isolate_vocals,
        )
        edl = generate_edl(bank, mode=args.mode, preset_id=args.preset, aspect_ratio=args.aspect, loops=args.loops)
        final_edl, report, artifacts = render_and_verify_loop(
            edl,
            out_dir / "final_music_video.mp4",
            work_dir=out_dir / "passes",
            max_passes=args.max_passes,
            enable_audio_critic=args.critic,
        )
        edl_path = save_edl(final_edl, out_dir / "final.h2i.json")
        print(json.dumps({
            "edl_path": str(edl_path),
            "bank_path": str(out_dir / "clip_bank.json"),
            "verification": report.model_dump(),
        }, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "instrument":
        from h2i.instrument import build_human_instrument_pipeline
        out_dir = Path(args.out_dir).resolve()
        profile, song, edl = build_human_instrument_pipeline(
            [Path(p) for p in args.sources],
            Path(args.music) if args.music else None,
            out_dir,
            priority_keywords=args.keywords,
            aspect_ratio=args.aspect,
            max_duration_ms=args.duration_ms,
            isolate_vocals=not args.no_isolate,
            enable_stt=True,
            style=args.style,
            acappella_bpm=args.bpm,
        )
        ctx = (
            f"Pure Human Video A Cappella ({edl.bpm} BPM, {edl.key})"
            if song is None
            else f"Generalized Human-to-Instrument remix on {Path(args.music).name} ({song.bpm} BPM, key {song.key_label})"
        )
        final_edl, report, artifacts = render_and_verify_loop(
            edl,
            out_dir / "human_instrument.mp4",
            work_dir=out_dir / "passes",
            max_passes=args.max_passes,
            enable_audio_critic=args.critic,
            song_context=ctx,
        )
        edl_path = save_edl(final_edl, out_dir / "instrument.h2i.json")
        print(json.dumps({
            "video_path": str(artifacts["video"]),
            "edl_path": str(edl_path),
            "profile_path": str(out_dir / "instrument_profile.json"),
            "style": args.style,
            "song_bpm": edl.bpm,
            "song_key": edl.key,
            "signatures_found": len(profile.signatures),
            "melodic_samples": len(profile.melodic_notes),
            "verification": report.model_dump(),
        }, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "studio":
        from h2i.studio_server import serve_studio
        serve_studio(host=args.host, port=args.port, workspace=Path(args.workspace))
        return 0
    if args.cmd == "sing":
        from h2i.sing import sing_remix
        report = sing_remix([Path(p) for p in args.sources], Path(args.song), Path(args.out_dir), start_s=args.start_s,
                            seconds=args.duration_s, plan_path=Path(args.plan) if args.plan else None, acappella=args.acappella)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "lyric-remix":
        from h2i.lyric_director import (
            assess_source_fit, build_catchphrase_catalog, compose_lyric_parody_edl,
            direct_lyric_parody, extract_song_lyric_slots,
        )
        out_dir = Path(args.out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        bank = analyze_sources([Path(p) for p in args.sources], out_dir / "bank", enable_stt=True, extract_thumbs=False, isolate_vocals=False)
        fit = assess_source_fit(bank, has_vocal_song=True)
        smap = extract_song_lyric_slots(Path(args.song), out_dir / "song", start_s=args.start_s, duration_s=args.duration_s, language=args.language, instrumental_path=Path(args.instrumental) if args.instrumental else None)
        catalog = build_catchphrase_catalog(bank)
        script = direct_lyric_parody(smap, catalog, user_intent=args.intent, use_llm=True, delivery=args.delivery)
        edl = compose_lyric_parody_edl(smap, bank.sources, catalog, script, out_dir, aspect_ratio=args.aspect, delivery=args.delivery)
        final_edl, report, artifacts = render_and_verify_loop(
            edl, out_dir / "lyric_parody.mp4", work_dir=out_dir / "passes",
            max_passes=args.max_passes, enable_audio_critic=args.critic,
            song_context=f"JFF-style Lyric Substitution Parody on {Path(args.song).name} ({smap.bpm} BPM, {smap.key_label})",
        )
        edl_path = save_edl(final_edl, out_dir / "lyric_parody.h2i.json")
        print(json.dumps({
            "video_path": str(artifacts["video"]),
            "edl_path": str(edl_path),
            "fit_report": fit.model_dump(),
            "parody_script": script.model_dump(),
            "verification": report.model_dump(),
        }, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
