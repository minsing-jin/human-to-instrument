"""Model Context Protocol (MCP) server for human-to-instrument.

Exposes edit-only human-to-instrument tools to Claude Code, Claude Desktop,
OpenAI Codex, Cursor, Gemini CLI, and any MCP-compatible agent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:  # mcp 1.x fallback
    from mcp.server.fastmcp import FastMCP as _MCPServer

from h2i.analyze import analyze_sources
from h2i.arrange import apply_edl_patches, generate_edl, save_edl
from h2i.presets import list_presets_summary
from h2i.render import render_edl
from h2i.schema import ClipBank, EDL
from h2i.verify import render_and_verify_loop, verify_render


mcp = _MCPServer(
    "human-to-instrument",
    instructions=(
        "Edit-only human-to-instrument music video remix engine. "
        "Workflow: 1) list_presets -> 2) analyze_video_sources -> 3) create_remix_edl -> "
        "4) render_and_verify_remix (multi-pass beat/pitch gate + diagnostic PNGs) -> "
        "5) inspect diag_audio.png and diag_storyboard.png visually -> "
        "6) patch_remix_edl & re-render until musical and funny."
    ),
)


@mcp.tool()
def list_presets() -> str:
    """List built-in 100% CC0 Content-ID-safe musical presets (BPM, key, mode hint)."""
    return json.dumps(list_presets_summary(), ensure_ascii=False, indent=2)


@mcp.tool()
def analyze_video_sources(
    source_paths: list[str],
    work_dir: str,
    reference_music_path: str | None = None,
    enable_stt: bool = False,
) -> str:
    """Analyze 1..N human videos (+ optional reference music) into a pitch/onset-indexed clip_bank.json.

    Returns counts by role (phrase, vowel, percussion) and the top candidate clips so the agent
    can pick the funniest phrases, cleanest sustained vowels, and punchiest percussion hits.
    """
    wdir = Path(work_dir).resolve()
    bank = analyze_sources(
        [Path(p) for p in source_paths],
        wdir,
        music_path=Path(reference_music_path) if reference_music_path else None,
        enable_stt=enable_stt,
    )
    top_clips = [c.model_dump() for c in bank.clips[:20]]
    return json.dumps({
        "bank_path": str(wdir / "clip_bank.json"),
        "sources": len(bank.sources),
        "total_clips": len(bank.clips),
        "counts": {
            r: sum(1 for c in bank.clips if c.role == r)
            for r in ("phrase", "vowel", "percussion")
        },
        "reference_music": bank.reference_music.model_dump() if bank.reference_music else None,
        "sample_clips": top_clips,
    }, ensure_ascii=False, indent=2)


@mcp.tool()
def create_remix_edl(
    bank_path: str,
    out_edl_path: str,
    mode: Literal["rap_beat", "dialogue_musical", "melodic_instrument", "flow_mashup"] = "rap_beat",
    preset_id: str | None = None,
    aspect_ratio: Literal["9:16", "1:1", "16:9"] = "9:16",
    loops: int = 1,
) -> str:
    """Generate an editable Canonical EDL JSON from a clip_bank.json.

    Modes:
      - dialogue_musical: Mode A (JFF style — intact punchline phrases + beat + comic captions)
      - melodic_instrument: Mode B (OtoMAD/YTPMV — flattened vowel melodies + drum hits + multi-panel)
      - flow_mashup: Mode C (4-bar Brazilian funk / rap sentence-mix formula)
    """
    bank = ClipBank.model_validate_json(Path(bank_path).read_text(encoding="utf-8"))
    edl = generate_edl(bank, mode=mode, preset_id=preset_id, aspect_ratio=aspect_ratio, loops=loops)
    saved = save_edl(edl, Path(out_edl_path))
    return json.dumps({
        "edl_path": str(saved.resolve()),
        "mode": edl.mode,
        "bpm": edl.bpm,
        "duration_ms": edl.duration_ms,
        "tracks": [{"id": t.id, "role": t.role, "events": len(t.events)} for t in edl.tracks],
    }, ensure_ascii=False, indent=2)


@mcp.tool()
def patch_remix_edl(
    edl_path: str,
    patches: list[dict],
    out_edl_path: str | None = None,
) -> str:
    """Apply surgical edits to an EDL JSON (pitch_shift_st, clip_start_ms, timeline_start_ms, flip_h, reverse, delete_event, set_backing)."""
    src = Path(edl_path).resolve()
    edl = EDL.model_validate_json(src.read_text(encoding="utf-8"))
    updated = apply_edl_patches(edl, patches)
    dest = Path(out_edl_path).resolve() if out_edl_path else src
    save_edl(updated, dest)
    return json.dumps({"edl_path": str(dest), "patches_applied": len(patches)}, indent=2)


@mcp.tool()
def extract_reference_song_guide(
    song_path: str,
    out_dir: str,
    start_s: float = 0.0,
    duration_s: float = 20.0,
) -> str:
    """Split any real song via Demucs into (guide_vocals.wav, guide_backing.wav) + exact BPM/beats/sung MIDI notes."""
    from h2i.guide import extract_song_guide
    g = extract_song_guide(Path(song_path), Path(out_dir), start_s=start_s, duration_s=duration_s)
    return g.model_dump_json(indent=2)


@mcp.tool()
def render_and_verify_remix(
    edl_path: str,
    out_mp4_path: str,
    work_dir: str,
    max_passes: int = 5,
    enable_audio_critic: bool = True,
    song_context: str = "",
) -> str:
    """Render EDL to MP4 and run 5-pass RSI verification (strict DSP + Gemini native-audio listening critic & auto-patch)."""
    src = Path(edl_path).resolve()
    edl = EDL.model_validate_json(src.read_text(encoding="utf-8"))
    final_edl, report, artifacts = render_and_verify_loop(
        edl,
        Path(out_mp4_path).resolve(),
        work_dir=Path(work_dir).resolve(),
        max_passes=max_passes,
        enable_audio_critic=enable_audio_critic,
        song_context=song_context,
    )
    save_edl(final_edl, src)
    return json.dumps({
        "video_path": str(artifacts["video"]),
        "edl_path": str(src),
        "verification": report.model_dump(),
    }, ensure_ascii=False, indent=2)


@mcp.tool()
def auto_human_to_instrument(
    source_paths: list[str],
    out_dir: str,
    mode: Literal["rap_beat", "dialogue_musical", "melodic_instrument", "flow_mashup"] = "rap_beat",
    preset_id: str | None = None,
    reference_music_path: str | None = None,
    aspect_ratio: Literal["9:16", "1:1", "16:9"] = "9:16",
    loops: int = 1,
    max_passes: int = 5,
    enable_stt: bool = True,
    isolate_vocals: bool = True,
    enable_audio_critic: bool = True,
) -> str:
    """One-shot 5-pass RSI pipeline: Demucs clean analyze -> arrange -> 5-pass DSP+Gemini verified render."""
    odir = Path(out_dir).resolve()
    bank = analyze_sources(
        [Path(p) for p in source_paths],
        odir,
        music_path=Path(reference_music_path) if reference_music_path else None,
        enable_stt=enable_stt,
        isolate_vocals=isolate_vocals,
    )
    edl = generate_edl(bank, mode=mode, preset_id=preset_id, aspect_ratio=aspect_ratio, loops=loops)
    final_edl, report, artifacts = render_and_verify_loop(
        edl,
        odir / "final_music_video.mp4",
        work_dir=odir / "passes",
        max_passes=max_passes,
        enable_audio_critic=enable_audio_critic,
    )
    edl_path = save_edl(final_edl, odir / "final.h2i.json")
    return json.dumps({
        "video_path": str(artifacts["video"]),
        "edl_path": str(edl_path),
        "bank_path": str(odir / "clip_bank.json"),
        "verification": report.model_dump(),
    }, ensure_ascii=False, indent=2)


@mcp.tool()
def build_human_instrument_remix(
    source_paths: list[str],
    out_dir: str,
    music_path: str | None = None,
    style: Literal["ensemble_hook", "acappella", "gokseong_hybrid"] = "ensemble_hook",
    acappella_bpm: float = 112.0,
    priority_keywords: list[str] | None = None,
    aspect_ratio: Literal["9:16", "1:1", "16:9"] = "9:16",
    max_duration_ms: int = 18000,
    max_passes: int = 5,
    isolate_vocals: bool = True,
    enable_audio_critic: bool = True,
) -> str:
    """Generalized Human-to-Instrument / Video A Cappella tool: compile 1..N human videos into a key-matched song remix OR pure 2x2 Video A Cappella + 5-pass RSI."""
    from h2i.instrument import build_human_instrument_pipeline
    odir = Path(out_dir).resolve()
    profile, song, edl = build_human_instrument_pipeline(
        [Path(p) for p in source_paths],
        Path(music_path) if music_path else None,
        odir,
        priority_keywords=priority_keywords,
        aspect_ratio=aspect_ratio,
        max_duration_ms=max_duration_ms,
        isolate_vocals=isolate_vocals,
        enable_stt=True,
        style=style,
        acappella_bpm=acappella_bpm,
    )
    ctx = (
        f"Pure Human Video A Cappella ({edl.bpm} BPM, {edl.key})"
        if song is None
        else f"Generalized Human-to-Instrument remix on {Path(music_path).name} ({song.bpm} BPM, key {song.key_label})"
    )
    final_edl, report, artifacts = render_and_verify_loop(
        edl,
        odir / "human_instrument.mp4",
        work_dir=odir / "passes",
        max_passes=max_passes,
        enable_audio_critic=enable_audio_critic,
        song_context=ctx,
    )
    edl_path = save_edl(final_edl, odir / "instrument.h2i.json")
    return json.dumps({
        "video_path": str(artifacts["video"]),
        "edl_path": str(edl_path),
        "profile_path": str(odir / "instrument_profile.json"),
        "style": style,
        "song_bpm": edl.bpm,
        "song_key": edl.key,
        "verification": report.model_dump(),
    }, ensure_ascii=False, indent=2)


@mcp.tool()
def build_lyric_parody_remix(
    source_paths: list[str],
    song_path: str,
    out_dir: str,
    instrumental_path: str | None = None,
    start_s: float = 0.0,
    duration_s: float = 20.0,
    language: str = "ko",
    user_intent: str = "",
    aspect_ratio: Literal["9:16", "1:1", "16:9"] = "9:16",
    delivery: Literal["full", "sung", "phrase"] = "full",
    max_passes: int = 3,
    enable_audio_critic: bool = True,
) -> str:
    """JFF-style Famous-Song Lyric Substitution: fit check, song/MR split, catchphrases mapped onto sung lyric slots, RSI verification. delivery='full' (default) says every catchphrase whole, placed and tuned on the melody line by the arranger; 'sung' sings one syllable per melody note."""
    from h2i.lyric_director import (
        assess_source_fit, build_catchphrase_catalog, compose_lyric_parody_edl,
        direct_lyric_parody, extract_song_lyric_slots,
    )
    odir = Path(out_dir).resolve()
    odir.mkdir(parents=True, exist_ok=True)
    bank = analyze_sources([Path(p) for p in source_paths], odir / "bank", enable_stt=True, extract_thumbs=False, isolate_vocals=False)
    fit = assess_source_fit(bank, has_vocal_song=True)
    smap = extract_song_lyric_slots(Path(song_path), odir / "song", start_s=start_s, duration_s=duration_s, language=language, instrumental_path=Path(instrumental_path) if instrumental_path else None)
    catalog = build_catchphrase_catalog(bank)
    script = direct_lyric_parody(smap, catalog, user_intent=user_intent, use_llm=True, delivery=delivery)
    edl = compose_lyric_parody_edl(smap, bank.sources, catalog, script, odir, aspect_ratio=aspect_ratio, delivery=delivery)
    final_edl, report, artifacts = render_and_verify_loop(
        edl, odir / "lyric_parody.mp4", work_dir=odir / "passes",
        max_passes=max_passes, enable_audio_critic=enable_audio_critic,
        song_context=f"JFF-style Lyric Substitution Parody on {Path(song_path).name} ({smap.bpm} BPM, {smap.key_label})",
    )
    edl_path = save_edl(final_edl, odir / "lyric_parody.h2i.json")
    return json.dumps({
        "video_path": str(artifacts["video"]),
        "edl_path": str(edl_path),
        "fit_report": fit.model_dump(),
        "parody_script": script.model_dump(),
        "verification": report.model_dump(),
    }, ensure_ascii=False, indent=2)
def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
