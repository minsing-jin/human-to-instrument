# human-to-instrument · Human Video A Cappella

> **Turn a person in a video into a playable a cappella ensemble and music video through pure editing (zero AI video or music generation).**
>
> **Stopped on 2026-12-31.** No version passed the listening test: "does it sound like singing?"

The idea: take faces, moments and catchphrases from clips of friends, memes or reference scenes (`SIUUU`, `줴줴이야`, `L을 가져가`, `얼음!`), and combine them with **cut editing, beat alignment and pitch tuning (Rubber Band R3, PSOLA)** into a **human video a cappella** (four layers: choir, bass, beatbox) or a **music video that follows an existing song**.

1. **Cross-LLM agent skill (`agentskills.io`), MCP server (`h2i-mcp`) and CLI (`h2i`)** for `omp`, Claude Code, Gemini CLI and OpenAI Codex, with a multi-pass verification loop (DSP checks plus an LLM listener).
2. **Web Alignment Studio** (prototype only): embed a video and a song, then fix beat and pitch alignment on a timeline.

| Mode | Reference benchmark | Core technique |
|---|---|---|
| **A · Dialogue Beat Musical** | [JFF `성기훈 - 얼음`](https://youtu.be/u_ziPVJyO1o) | Keeps the original lines and exclamations, aligns only their rhythm and pitch to a beat, adds comic captions |
| **B · Melodic / Drum Instrument (YTPMV, OtoMAD)** | [이로이로TV `함정카드`](https://youtu.be/pevQ2BvCFLI) | Flattens the pitch of short vowels, screams and hits with `pyworld`, plays them as MIDI notes and drums, with mirrored and multi-panel video |
| **C · Flow / Sentence-Mix Mashup** | [정했다일기석 `에미넴 - 사랑찾아 인생찾아 Remix`](https://youtu.be/__dikMFhMRY) | Fits words and syllables, force-aligned with `WhisperX`, to the flow and BPM of a target song |

## Demos (as of the stop)

The attempts and why they failed are written up in the [retrospective](docs/07-retrospective.md) (Korean). All videos are also recorded in [issue #1](https://github.com/minsing-jin/human-to-instrument/issues/1) (Korean).

### Last automatic version (`h2i sing`): speech scene + ILLIT

https://github.com/user-attachments/assets/44f6006e-3d6b-443e-9351-3fae448b6ea7

### Last automatic version (`h2i sing`): talk video + APT

https://github.com/user-attachments/assets/29edfbba-4126-44f6-a891-71d518fa2ddf

<details>
<summary><b>Show the earlier versions and a comparison</b></summary>

**1. One syllable per note (meme clips + ILLIT)**

https://github.com/user-attachments/assets/285a0609-0b29-45cb-a978-18e32af614af

**2. Whole catchphrases placed on lyric lines**

https://github.com/user-attachments/assets/3015bc91-e394-482d-8efd-069a5ee0f444

**3. Edited note by note by the agent**

https://github.com/user-attachments/assets/f59bbd0d-2d24-4bb3-b6dc-d2d25b92dcb1

**4. First automatic version: speech scene + ILLIT**

https://github.com/user-attachments/assets/1c4b4f8b-a451-4f37-b063-e8906485d662

**5. First automatic version: talk video + APT**

https://github.com/user-attachments/assets/30d3b0e5-d722-4321-98c6-0bad84261a37

**Note-by-note edit, before and after**

https://github.com/user-attachments/assets/06932bef-9368-4f64-86a6-d9f961a3d8bc

</details>

Rights to the source videos and songs belong to their owners. Before making this repository public, remove the videos from this README and issue #1, or replace them with footage used with consent and songs you are licensed to use.

## Documentation

The documents are in Korean.

| # | Document | Contents |
|---|---|---|
| 01 | [`docs/01-concept-and-requirements.md`](docs/01-concept-and-requirements.md) | Original idea and requirements, three reference videos taken apart, input/output spec, the edit-only principle |
| 02 | [`docs/02-market-research-and-lessons.md`](docs/02-market-research-and-lessons.md) | Survey of 7 regions, 31 open-source projects and main channels; 10 failure, shutdown and copyright cases |
| 03 | [`docs/03-ui-ux-benchmark-and-spec.md`](docs/03-ui-ux-benchmark-and-spec.md) | UI/UX of successful tools (Tweenslop, Koala Sampler, MercMix, rip chopper, Mixy, Beatleap) and the web editor spec |
| 04 | [`docs/04-technical-architecture.md`](docs/04-technical-architecture.md) | Cross-LLM skill standard, EDL JSON schema, beat/pitch/video verification loop, license-clean DSP and browser rendering stack |
| 05 | [`docs/05-monetization-and-unit-economics.md`](docs/05-monetization-and-unit-economics.md) | Payment providers (Creem, Paddle, Polar, Stripe), measured cost per 60 seconds, coin-pack pricing |
| 06 | [`docs/06-implementation-roadmap.md`](docs/06-implementation-roadmap.md) | Phase 1 (open-source skill and quality proof), Phase 2 (web app and editor), Phase 3 (payments and growth) |
| 07 | [`docs/07-retrospective.md`](docs/07-retrospective.md) | Why it stopped: approaches tried, listening verdicts, causes, what is reusable, how to restart |

## Quickstart (CLI · MCP server · agent skill)

```bash
# 1. Install the Python engine and MCP server
uv venv --python 3.10 .venv
uv pip install -e . --python .venv/bin/python

# 2. Run a one-shot verified remix (analyze -> arrange -> beat/pitch verification)
.venv/bin/h2i auto --sources friend.mp4 --mode melodic_instrument --preset ode_128 --out-dir ./out

# 3. Install the agent skill (Claude Code, OpenAI Codex, Gemini CLI)
./skills/human-to-instrument-remix/scripts/install.sh

# 4. Register the MCP server (Claude Code, Cursor, Codex)
claude mcp add human-to-instrument -- "$(pwd)/.venv/bin/h2i-mcp"
```

## Project status

**Stopped (2026-12-31).** The code and tests (6 end-to-end tests passing) remain, but the goal, a video in which a person sounds like they are singing, was not reached. The beat and pitch numbers the tests check do not guarantee how it sounds.

- **Phase 0 (research and planning):** done (2026-12-28)
- **Phase 1 (`h2i-core` engine, MCP server, agent skill, verification loop):** built, failed the listening test
- **Phase 2 (web app and timeline editor):** prototype only, in `prototype/index.html`
