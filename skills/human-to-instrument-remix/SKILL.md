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

## Experimental: `h2i sing` (rejected in listening, do not offer as a finished result)

On 2026-12-31 the user listened to its output and rejected it as not valid. Its pitch numbers were good, so passing `report.json` is not evidence that the result sounds like singing. Use it only to experiment.

```
h2i sing --sources <person.mp4> [more.mp4 ...] --song <song with its vocal> --start-s 65 --duration-s 20 --out-dir ./work
```

Fully automatic, no timestamps or notes typed by anyone: Demucs removes background music from the video and isolates the song's vocal; the vocal becomes notes; the person's speech becomes a pool of syllables; each note gets the syllable needing the least editing (pitch moved at most a few semitones, length 0.7x-1.5x, long notes released early); the instrumental is moved to the speaker's key; the longest rests keep whole untouched phrases; the frame follows the main person's face. Needs `demucs` and `rubberband` installed.

Outputs: `sing.mp4`, `plan.json` (which syllable is on which note, which phrase in which rest, every phrase with its time range), `sing.h2i.json`, `report.json`.

Your job as the agent is the choice, not the cutting: look at `plan.json`, watch the named time ranges, change `notes[].syllable` or `hooks`, add `caption`, and re-run with `--plan`. Pitch numbers compare against notes the tool itself extracted, so they do not say whether it sounds good; ask the user to listen. Pick a part of the song that is sung, not chanted or rapped.

Best input: one person, close-up, speaking clearly. Shouts and whispers give fewer measurable notes.

## Generalized Human-to-Instrument & Video A Cappella Pipeline

Any 1..N human videos can be compiled automatically into a key-aware `HumanInstrumentProfile` (Complete Untruncated Signature Catchphrases + Melodic Vowels + Human Beatbox Percussion):

- **Commercial-API-First Editing Agent (ZERO local ML models!)**:
  - Cloud Ears/STT: `GROQ_API_KEY` (`whisper-large-v3-turbo`), `DEEPGRAM_API_KEY` (`nova-3`), or `OPENROUTER_API_KEY` (`google/gemini-4-neon` native audio — hears Korean memes & K-pop singing directly!).
  - Cloud Stem Separation: `H2I_STEM_API_URL` (Modal BS-RoFormer-1297 / Meta Stem Fission v1-Small, ~$0.004/song), `LALAL_API_KEY` (LALAL.AI v1), or zero-ML FFmpeg stereo Mid-Side fallback.
  - Director & Critic: routed through your omp config (`~/.omp/agent/config.yml` `modelRoles.default` → director, `modelRoles.vision` → critic; provider `baseUrl`/`apiKey` from `models.yml`, e.g. `myproxy/devin/claude-opus-5-5` + `myproxy/devin/gemini-3-8-flash`). Override with `H2I_DIRECTOR_MODEL` / `H2I_VISION_MODEL` (`provider/model`). The omp proxy models take images, not audio, so the critic judges the Stage 1 dashboard PNG + storyboard PNG + per-note heard-pitch/loudness measurements.
- **Famous-Song Lyric Substitution Parody (RECOMMENDED for spoken memes/catchphrases — JFF `황정민 - Kitsch` / `성기훈 - 얼음` style)**:
  `h2i lyric-remix --sources <vid1.mp4> [vid2.mp4 ...] --song <famous_vocal_song.mp3|m4a> [--instrumental <official_MR.m4a>] [--delivery full|sung|phrase] --start-s 65 --duration-s 20 --critic --out-dir ./work`
  - `--delivery full` (default): every catchphrase is said **whole and uncut**. The arranger gets a measured fit table (per lyric line: which phrases fit, stretch, semitones to the melody) and decides which phrase goes on which line, when it starts (`offset_ms`, may add a second echo line), its `stretch` (0.85–1.2) and one `transpose_st` for the whole utterance (max ±3, so intonation survives). Events carry `exact_shift: true`, so nothing is trimmed; a phrase with no room is dropped, never cut. Soft lead-ins ("엄...", "아...") start early (`pickup_ms`) so the accent lands on the beat, gaps are filled with speaker cuts (no black, no mirroring of burned-in captions).
    - Before using a clip, confirm its words against on-screen captions or subtitles and re-listen to the exact cut. Hand-timed catalogs and LLM-reported timestamps have both been wrong by seconds. If the director model is unreachable, the agent can write the arrangement itself from `measure_fit(song_map, catalog)` as a `ParodyScript` JSON.
  - `--delivery sung` (JFF syllable style): every catchphrase is cut into syllables and each syllable is retimed + retuned (Rubber Band R3, formant-preserving, octave-folded, max ±3 st) onto one note of the original singer's melody in that slot. Each note is its own EDL event (`sung_note: true`, id `lyr_<line>_<note>`), so the web timeline can fix single notes. Captions build up syllable by syllable; empty beats get visual-only reaction cuts (`audio: false`) rotating through every speaker. Unvoiced shouts (F0 = 0, e.g. "T1!!") keep their pitch and only follow the rhythm, so put them on short hook slots.
  - `--delivery phrase`: the whole catchphrase is dropped into the lyric slot (spoken, gently key-matched).
  - `--instrumental` (MCP `instrumental_path`): official MR of the same master. It is bass-correlated to the song slice (±4s around `--start-s`), used as 0%-bleed backing under substituted lines, and spectrally subtracted from the original to get the melody that sung delivery follows. Without it, cloud/Mid-Side stem separation is used.
- **Pure Human Video A Cappella (ONLY when sources have clean sustained vowels — verified by `assess_source_fit`)**:
  `h2i instrument --sources <vid1.mp4> [vid2.mp4 ...] --style acappella --bpm 112 --keywords <catchphrase1> --critic --max-passes 5 --out-dir ./work`
- **Gokseong Hybrid (alternating melodic syllable pitch-riff sequencer bars + 100% full uncut catchphrase punchline bars)**:
  `h2i instrument --sources <vid1.mp4> [vid2.mp4 ...] --style gokseong_hybrid --bpm 116 --keywords <catchphrase1> --critic --max-passes 5 --out-dir ./work`
- **Interactive Web Alignment Studio (Video/Music Embed + Drag/Click Timeline Editor)**:
  `h2i studio --port 8765`
- **MCP Tools**:
  `build_lyric_parody_remix(source_paths=[...], song_path="<song>", out_dir="./work")` · `build_human_instrument_remix(...)`
## Step-by-Step Multi-Pass Workflow (Manual / Custom Control)

Always run the full **Analyze → Curate → Render & 5-Pass Verify → Visual Critique → Patch** loop.

### Step 1: Analyze Input Videos + User's Music (`--music`)
- CLI: `h2i analyze --sources <vid1.mp4> [vid2.mp4 ...] --music <song> --stt --out-dir ./work`
- MCP: `analyze_video_sources(source_paths=[...], work_dir="./work", reference_music_path="<song>", enable_stt=True)`
- *(Only if no music file is provided, run `h2i presets` or `list_presets()` to pick a built-in CC0 beat.)*
### Step 2: Signature Catchphrase & Comedy Curation (Mandatory — Never Blindly Auto-Pick!)
Read `clip_bank.json` transcripts BEFORE arranging:
- **Verify authenticity**: Reject fake AI-voiced/TTS skits; keep 100% real human clips (`isolate_vocals=True` when source has BGM/crowd noise).
- **Signature catchphrases & homophone hooks** (JFF `황정민 - Kitsch`, `호날두 SIUUU` standard): Preserve the person's iconic phrases, grit, and cadence intact; pick clips whose natural F0 is within ±0–4 semitones of the song's key so **Rubber Band R3 (`-3 --fine --formant`)** produces **ZERO metallic/robotic artifacts**.
- **Never guess a famous song's melody or timing by hand**: Run `extract_reference_song_guide` (Demucs) to extract exact beats & vocal contour first, then snap every cut to the real backing beats.

### Step 3: Render & STRICT 5-Pass RSI Verification (`render_and_verify_remix`)
- CLI: `h2i auto --sources ... --music <song> --stt --isolate-vocals --critic --max-passes 5 --out-dir ./work`
- MCP: `render_and_verify_remix(edl_path="./work/remix.h2i.json", out_mp4_path="./work/out.mp4", work_dir="./work/passes", max_passes=5, enable_audio_critic=True)`
- **5-Pass RSI Quality Gates (all must pass; best pass is always retained without regression)**:
  1. **True Backing-Beat Sync**: Vocal onsets vs. actual `backing_stem.wav` beats/sub-beats median ≤ 35 ms
  2. **True Absolute-Octave Pitch**: Median error ≤ 35 cents (NO `% 1200` octave hiding!) & frame stability ≥ 60%
  3. **True Harmonic Consonance**: Lead-vs-Backing chroma cosine similarity ≥ 0.45
  4. **Vocal-to-Backing SNR**: ≥ +2.5 dB (sweet spot `+5 to +8 dB`)
  5. **Full-Phrase Completion Gate (`truncated_phrase_count == 0`)**: Every non-stutter lead catchphrase MUST finish its natural silence tail (auto-extended in RSI loop if cut mid-syllable — NEVER chop `"줴줴이야!"`, `"L을 가져가!"`, `"아뇨아뇨아뇨!"` mid-word!)
  6. **Stage 2 Ruthless Native-Audio Critic (Gemini 4 Hydrogen)**: `beat_sync >= 7`, `pitch_match >= 7`, `voice_clarity >= 7`, AND **`naturalness >= 7` (zero metallic slop)** — automatically applies Gemini's `recommended_patches` across Passes 1→5!

### Step 4: Visual & Director Critique (Mandatory!)
Read `diag_audio.png` and `diag_storyboard.png` with your image reader, verify faces/captions/framing, and apply any final `patch_remix_edl` polish.
## Detailed References
- [EDL JSON Schema](references/edl-schema.md)
- [Mode Recipes & Quality Tuning](references/mode-recipes.md)
- [RSI Lessons Learned](references/rsi-lessons.md)
