---
name: human-to-instrument-remix
description: Turn existing human video clips (friends, memes, reference scenes) into playable musical instruments and beat/pitch-accurate music videos through pure cut-editing, pitch tuning, and multi-pass verification (no AI video/music generation). Use when the user wants YTPMV, OtoMAD, JFF-style dialogue beats, sentence-mixing mashups, or human-to-instrument video remixing.
license: MIT
compatibility: Requires Python 3.10+, ffmpeg/ffprobe, and the h2i package (or h2i-mcp MCP server).
metadata:
  author: minsing-jin
  version: "0.1.0"
  spec: agentskills.io
---

# Human-to-Instrument Remix Skill

Turn any person in existing video clips into a musical instrument and beat-synced music video using **pure editing** (no generative AI video or AI voice cloning).
Works identically across **omp**, **Claude Code (Opus/Sonnet)**, **OpenAI Codex / ChatGPT**, and **Gemini CLI / Neon** via either the `h2i` CLI or the `h2i-mcp` MCP server.

## Music-First Principle & 4 Remix Modes

**Always match the user's supplied music/beat (`--music <beat_or_song>`) first** — extract its exact BPM, beat timestamps (`beat_times_ms`), and melody notes, then chop & align 1..N human videos directly onto that track. Only fall back to built-in CC0 presets (`h2i presets`) when the user provides videos without a music file.

Choose the mode matching the user's reference style:

1. **`rap_beat` (Default when a rap/hip-hop beat is given — Pad Terminator / Auctioneer Rap Battle style)**: Extract punchy natural speech phrases + short hype stutters across ALL input videos (round-robin switching), lock every attack to the real beat grid of `--music`, gently fit phrase duration without robotic pitch-flattening, and burn bold Korean/English captions.
2. **`dialogue_musical` (Mode A — JFF / 제프프 style)**: Keep funny/iconic spoken phrases intact, snap them to rhythmic bars over music, apply gentle pitch contour shifting (`preserve_contour`), and add punchline captions.
3. **`melodic_instrument` (Mode B — YTPMV / 음MAD / 함정카드 style)**: Extract sustained vowels for melody & bass and short plosives/hits for kick/snare, flatten F0 accurately onto target MIDI/music notes (`flatten_and_shift`), and render a multi-panel grid with alternating horizontal flips and zoom punches.
4. **`flow_mashup` (Mode C — 4-Bar Funk / Sentence-Mix style)**: Lock phrases to a 4-bar groove: Bar 1 dry setup → Bar 2 1/8-note syllable stutter → Bar 3 `+4 st` comic lift → Bar 4 syncopated vowel-chop slam.

## Required Multi-Pass Workflow

Always run the full **Analyze → Arrange → Render & Verify → Visual Critique → Patch** loop. Never stop after a single unverified render.

### Step 1: Analyze Input Videos + User's Music (`--music`)
- CLI: `h2i auto --sources <vid1.mp4> <vid2.mp4> <vid3.mp4> --music <beat.wav|song.mp3> --mode rap_beat --stt --out-dir ./work`
- Or step-by-step: `h2i analyze --sources ... --music <song> --stt --out-dir ./work`
- MCP: `analyze_video_sources(source_paths=[...], work_dir="./work", reference_music_path="<song>", enable_stt=True)`
- *(Only if no music file is provided, run `h2i presets` or `list_presets()` to pick a built-in CC0 beat.)*

### Step 2: Analyze Input Videos (+ Optional Reference Music)
- CLI: `h2i analyze --sources <vid1.mp4> [vid2.mp4 ...] [--music song.mp3] --out-dir ./work`
- MCP: `analyze_video_sources(source_paths=[...], work_dir="./work", reference_music_path=...)`
- Inspect `clip_bank.json`: verify you have clean `vowel` clips (`f0_confidence >= 0.4`) for melody and crisp `percussion` clips (`duration_ms <= 200`) for drums.

### Step 3: Generate Initial Editable EDL
- CLI: `h2i arrange --bank ./work/clip_bank.json --mode <mode> [--preset <id>] --aspect 9:16 --out ./work/remix.h2i.json`
- MCP: `create_remix_edl(...)`

### Step 4: Render & Multi-Pass DSP Verification
- CLI: `h2i auto --sources ... --out-dir ./work --max-passes 3` (or `h2i render` + `h2i verify`)
- MCP: `render_and_verify_remix(edl_path="./work/remix.h2i.json", out_mp4_path="./work/out.mp4", work_dir="./work/passes", max_passes=3)`
- **Hard Quality Gates**:
  - Beat alignment median error **≤ 35 ms**
  - Pitch accuracy median error **≤ 40 cents**
  - True peak **≤ -0.2 dBFS** (zero clipping)
  - A/V duration drift **≤ 60 ms**

### Step 5: Visual & Director Critique (Mandatory!)
Read the two generated PNG diagnostic sheets using your image/file reader:
1. **`diag_audio.png`**: Check green dashed target beats vs. yellow/red measured onsets, and green target MIDI bars vs. cyan/red measured F0 pitch lines.
2. **`diag_storyboard.png`**: Check the 4×4 bar-timestamped contact sheet for dead/black frames, repetitive poses, missing L/R flip variety, or awkward crops.
- *(If running in Gemini or with `GEMINI_API_KEY`, also inspect the rendered `.mp4` natively for comedic timing and vocal intelligibility.)*

### Step 6: Surgical Patch & Re-Render
If any event looks visually stale or drifts rhythmically/melodically, apply surgical patches instead of starting over:
- CLI: `h2i patch --edl ./work/remix.h2i.json --patches-json '[{"op":"update_event","event_id":"lead_003","fields":{"pitch_shift_st":2.0,"flip_h":true}}]' --out ./work/remix.h2i.json`
- MCP: `patch_remix_edl(...)`
Then run `render_and_verify_remix` again and report final verification metrics (`beat_median_err_ms`, `pitch_median_err_cents`, output MP4 path, and `.h2i.json` path).

## Detailed References
- [EDL JSON Schema](references/edl-schema.md)
- [Mode Recipes & Quality Tuning](references/mode-recipes.md)
