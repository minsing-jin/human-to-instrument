# human-to-instrument · Human Video A Cappella

> **사람 비디오 기반 아카펠라 & 악기화 편집 엔진 — Turn any person in a video into a playable A Cappella ensemble & music video through pure editing (zero AI video/music generation).**

친구 영상, 밈 영상, 레퍼런스 영상 속 사람의 표정·장면·유행어(`SIUUU`, `줴줴이야`, `L을 가져가`, `얼음!`)를 **순수 컷편집·박자 정렬·무금속성 음정 튜닝(Rubber Band R3)**으로 조합해 **사람 기반 비디오 아카펠라(4레이어 합창/베이스/비트박스)** 또는 **원곡 맞춤 뮤직비디오**로 만드는 오픈소스 도구입니다.

1. **Cross-LLM Open-Source Agent Skill (`agentskills.io`) + MCP (`h2i-mcp`) + CLI (`h2i`)** — `omp`, Claude Code(Opus/Sonnet), Gemini Neon/CLI, OpenAI Codex/GPT 모두에서 `h2i instrument --style acappella` 한 줄로 실행 + **5-Pass RSI 자동 검증(DSP + Gemini 실청취 자동 패치)**.
2. **Web Alignment Studio** — 영상 임베드 + 음악 임베드 → 자동 박자·음정 Alignment 타임라인에서 바로 클릭 수정.

| Mode | Reference Benchmark | Core Technique |
|---|---|---|
| **Mode A · Dialogue Beat Musical** | [제프프 `성기훈 - 얼음`](https://youtu.be/u_ziPVJyO1o) | 원본 대사·감탄사를 보존하고 비트 위에 리듬·음정만 정밀 정렬 + 코믹 자막 |
| **Mode B · Melodic / Drum Instrument (YTPMV·음MAD)** | [이로이로TV `함정카드`](https://youtu.be/pevQ2BvCFLI) | 짧은 모음·비명·타격음을 `pyworld` 피치 평탄화 후 MIDI 음계·드럼으로 연주 + 좌우반전·멀티패널 분할 |
| **Mode C · Flow / Sentence-Mix Mashup** | [정했다일기석 `에미넴 - 사랑찾아 인생찾아 Remix`](https://youtu.be/__dikMFhMRY) | `WhisperX` 강제정렬로 단어·음절을 타깃 곡의 랩/보컬 플로우·BPM에 밀착 조합 |

## 데모 (프로젝트 중단 시점의 결과물)

> **2026-12-31 중단.** 어느 버전도 "노래처럼 들린다"는 청취 기준을 통과하지 못했습니다. 시도한 방식과 실패 원인은 [회고](docs/07-retrospective.md), 전체 기록은 [이슈 #1](https://github.com/minsing-jin/human-to-instrument/issues/1)에 있습니다.

### 마지막 자동 버전 (`h2i sing`): 연설 장면 + ILLIT

https://github.com/user-attachments/assets/6164dfbf-075f-4d73-98da-acdfa0fe2fa1

### 마지막 자동 버전 (`h2i sing`): 토크 영상 + APT

https://github.com/user-attachments/assets/1adeb2c1-452a-4d26-9d6f-caf7c71b3655

<details>
<summary><b>이전 버전 5개 보기</b></summary>

**1. 음절 단위 sung (밈 클립 + ILLIT)**

https://github.com/user-attachments/assets/285a0609-0b29-45cb-a978-18e32af614af

**2. 유행어 통째 배치**

https://github.com/user-attachments/assets/3015bc91-e394-482d-8efd-069a5ee0f444

**3. 에이전트가 음표별로 손 편집**

https://github.com/user-attachments/assets/f59bbd0d-2d24-4bb3-b6dc-d2d25b92dcb1

**4. 자동 1차: 연설 장면 + ILLIT**

https://github.com/user-attachments/assets/1c4b4f8b-a451-4f37-b063-e8906485d662

**5. 자동 1차: 토크 영상 + APT**

https://github.com/user-attachments/assets/30d3b0e5-d722-4321-98c6-0bad84261a37

</details>

원본 영상과 음원의 권리는 각 권리자에게 있습니다. 이 저장소를 공개하기 전에는 README와 이슈 #1의 영상을 내리거나, 동의를 받은 영상과 사용 허락을 받은 곡으로 바꿔야 합니다.

## Documentation Index

| # | Document | Contents |
|---|---|---|
| 01 | [`docs/01-concept-and-requirements.md`](docs/01-concept-and-requirements.md) | 원본 아이디어·요구사항, 레퍼런스 3종 해부, 입출력 스펙 및 비생성(Edit-Only) 원칙 |
| 02 | [`docs/02-market-research-and-lessons.md`](docs/02-market-research-and-lessons.md) | 전 세계 7개 권역·OSS 31개·주요 채널 전수조사, 실패·종료·저작권 사례 10선 및 배울 점 |
| 03 | [`docs/03-ui-ux-benchmark-and-spec.md`](docs/03-ui-ux-benchmark-and-spec.md) | 잘되는 UI/UX 해부(Tweenslop·Koala Sampler·MercMix·rip chopper·Mixy·Beatleap) 및 웹 화면·에디터 스펙 |
| 04 | [`docs/04-technical-architecture.md`](docs/04-technical-architecture.md) | 크로스-LLM 스킬 표준, EDL JSON 스키마, 2-Stage 박자·음정·비디오 다중 검증 루프, 클린 라이선스 DSP·브라우저 렌더 스택 |
| 05 | [`docs/05-monetization-and-unit-economics.md`](docs/05-monetization-and-unit-economics.md) | 글로벌 결제 스택(Creem vs Paddle vs Polar vs Stripe), 60초 실측 원가, 15% 순마진 뽑기기계 코인팩 수학 |
| 06 | [`docs/06-implementation-roadmap.md`](docs/06-implementation-roadmap.md) | Phase 1(오픈소스 스킬 & 품질 실증) → Phase 2(뽑기 웹 & 에디터) → Phase 3(글로벌 결제 & 성장) 실행 계획 |
| 07 | [`docs/07-retrospective.md`](docs/07-retrospective.md) | 중단 회고: 시도한 방식, 청취 평가, 실패 원인, 남은 코드, 다시 시작하는 법 |

## Quickstart (CLI · MCP Server · Cross-LLM Skill)

```bash
# 1. Install Python engine + MCP server
uv venv --python 3.10 .venv
uv pip install -e . --python .venv/bin/python

# 2. Run one-shot verified remix (Analyze -> Arrange -> Multi-Pass Beat/Pitch Verify)
.venv/bin/h2i auto --sources friend.mp4 --mode melodic_instrument --preset ode_128 --out-dir ./out

# 3. Install Cross-LLM Skill (Claude Code + OpenAI Codex + Gemini CLI)
./skills/human-to-instrument-remix/scripts/install.sh

# 4. Register MCP Server (Claude Code / Cursor / Codex)
claude mcp add human-to-instrument -- "$(pwd)/.venv/bin/h2i-mcp"
```

## Project Status

**중단 (2026-12-31).** 코드와 테스트(E2E 6개 통과)는 남아 있지만, 목표였던 "사람이 노래하는 것처럼 들리는 영상"은 달성하지 못했습니다. 테스트가 확인하는 박자·음정 수치는 청취 품질을 보장하지 않습니다.

- **Phase 0 (Research & Planning)**: 완료 (2026-12-28)
- **Phase 1 (`h2i-core` 엔진 · MCP 서버 · Cross-LLM Skill · 검증 루프)**: 구현됨, 청취 기준 미달
- **Phase 2 (Gacha Web App + Timeline Editor)**: `prototype/index.html` 프로토타입까지
