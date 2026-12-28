# 04. Technical Architecture: Cross-LLM Skill, Verification Loop & Web Stack

> 핵심 철학: **하나의 결정론적 미디어 엔진(`h2i-core`) + JSON EDL 계약** 위에 **① Cross-LLM Open-Source Skill**과 **② Web App(Gacha + Editor)**을 나란히 얹는다.

---

## 1. 시스템 전체 아키텍처 (Single Core, Dual Surface)

```mermaid
flowchart TB
  subgraph Surfaces["2개의 진입면 (동일한 EDL 스펙 공유)"]
    SKILL["Surface 1: Cross-LLM OSS Skill<br/>agentskills.io SKILL.md<br/>Claude Code · Codex/GPT · Gemini Neon"]
    WEB["Surface 2: Web App (Cloudflare Pages/Workers)<br/>Gacha 뽑기기계 + WebAudio/WebCodecs 에디터"]
  end

  subgraph Core["공유 핵심 엔진: h2i-core (Python, Permissive Licenses)"]
    INGEST["1. Ingest & Bank Builder<br/>Demucs MIT · WhisperX BSD-2<br/>RMVPE Apache-2 · basic-pitch Apache-2"]
    EDL["2. Canonical EDL JSON<br/>tracks · clips · pitch_midi · timing_ms<br/>visual_fx · panels · captions"]
    RENDER["3. Audio/Video Synthesizer<br/>pyworld MIT 피치평탄화/시프트<br/>FFmpeg filter_complex 컷·반전·멀티패널"]
    VERIFY["4. 2-Stage QA Verifier<br/>Stage 1: DSP 정량 게이트 ($0)<br/>+ 시각 진단 PNG 시트 생성<br/>Stage 2: 멀티모달 연출 검수 (Gemini / Vision)"]
  end

  SKILL --> INGEST & EDL & RENDER & VERIFY
  WEB --> |"Modal Serverless GPU/CPU"| INGEST & RENDER & VERIFY
  WEB --> |"브라우저 즉시 수정 ($0)"| BROWSER["Browser Engine<br/>WebAudio + SoundTouchJS<br/>WebCodecs + Mediabunny MPL-2"]
  EDL <--> BROWSER
```

---

## 2. Cross-LLM Skill 표준 설계 (`agentskills.io`)

2026년 12월 기준 **Anthropic Claude Code, OpenAI Codex/ChatGPT, Google Gemini CLI** 3대 진영이 모두 `agentskills.io` `SKILL.md` 표준으로 수렴했다.

### 2.1 디렉토리 구조 (Repo 내 즉시 배포 가능)
```
skills/
└── human-to-instrument-remix/     # Codex v0.176+ 호환을 위해 반드시 자기설명적 폴더명 사용!
    ├── SKILL.md                   # 표준 6개 Frontmatter 키만 사용 (<500줄, <5,000 토큰)
    ├── agents/
    │   └── openai.yaml            # Codex/ChatGPT UI 메타데이터 (Claude/Gemini는 안전하게 무시)
    ├── scripts/
    │   ├── analyze.py             # 입력 영상/음악 → Demucs + WhisperX + RMVPE + basic-pitch → clip_bank.json
    │   ├── auto_edl.py            # 규칙/Viterbi 기반 초안 EDL 생성 (Mode A/B/C)
    │   ├── render.py              # EDL JSON → pyworld 오디오 합성 + FFmpeg 영상 합성 → out.mp4
    │   ├── verify.py              # Stage 1 DSP 게이트(ms/cents/LUFS) + 진단 PNG 시트 + 선택 Stage 2 Gemini 호출
    │   └── install.sh             # .agents/skills/ 설치 + .claude/skills/ 심볼릭 링크 자동 생성
    ├── references/
    │   ├── edl-schema.md          # EDL JSON 스키마 상세 명세
    │   ├── mode-recipes.md        # Mode A(제프프) / B(음MAD) / C(랩매시업) 편곡 레시피
    │   └── troubleshooting.md     # 음정 이탈·박자 밀림·노이즈 대응 가이드
    └── assets/
        └── presets/               # CC0 내장 MIDI·드럼 패턴·4마디 펑크 템플릿
```

### 2.2 3대 에이전트 호환성 규칙 (함정 회피)
1. **폴더명**: Codex v0.176+는 초기 목록에서 `description`을 생략하고 폴더명만 보여주므로 `human-to-instrument-remix`처럼 이름 자체에 목적이 드러나야 함.
2. **Frontmatter 6-key 엄수**: `name`, `description`, `license`, `compatibility`, `metadata`, `allowed-tools` 외 비표준 키(`context: fork`, `hooks`, `!cmd`, `${CLAUDE_SKILL_DIR}`) 전면 금지.
3. **경로 설치**: `.agents/skills/`(Codex + Gemini CLI 공통)에 설치하고 `.claude/skills/`로 심볼릭 링크(Claude Code 공식 지원).
4. **LLM 독립 실행**: 모든 무거운 연산은 `scripts/*.py`가 JSON/PNG를 입출력하는 CLI로 동작하므로 **Claude Code(Opus/Sonnet), Gemini Neon, GPT/Codex 어느 모델이든 동일한 도구 호출로 완벽히 작동**.

---

## 3. Claude Code · Gemini · GPT 모두에서 동작하는 "다중 검증 루프"

사용자의 핵심 지적: *"박자나 음정이 맞는지를 볼 수 있도록 여러 번의 검증 과정이 있어야 하고, Claude Code가 영상 보거나 이런 걸 잘하기도 하니깐..."*

### 3.1 실측 멀티모달 역량 차이 (2026-12 기준)
| 모델 패밀리 | 네이티브 비디오+오디오 입력 | 정지 이미지(프레임/차트) | 60초 검수 비용 |
|---|---|---|---|
| **Anthropic Claude (Opus/Sonnet 5.5~5.6)** | ❌ 미지원 (정지 이미지만) | ✅ 최상급 추론·시각 패치 | 프레임 시트 2장 ~$0.004–$0.01 |
| **Google Gemini (`3.5-flash-lite` / `helium` / `4-neon`)** | ✅ 네이티브 영상+오디오 | ✅ 지원 | **$0.0034 ~ $0.0276** |
| **OpenAI (`gpt-6.2-sol` / `gpt-6.3-astra`)** | `gpt-6.3-astra`만 지원 (`video_read`) | ✅ 지원 | ~$0.23 (`astra` 기준, 고가) |

### 3.2 해법: 2-Stage Hybrid Verification Loop (최대 3회 자동 반복)

**왜 2단계인가?**
- LLM(Gemini 포함)만으로는 **25ms 박자 밀림이나 30센트 음정 이탈**을 수치적으로 정확히 잡지 못한다.
- 반대로 DSP 수치만으로는 **"이게 진짜 웃긴지, 자막/표정 타이밍이 뮤직비디오처럼 찰진지, 가사가 또렷하게 들리는지"**를 못 잡는다.

#### Stage 1: Deterministic DSP Gate (`scripts/verify.py`, 비용 $0, <2초)
렌더링 직후 아래 5개 지표를 자동 계산하고 실패 구간(timestamp + clip_id + exact delta)을 JSON으로 반환:
1. **Beat Alignment Error (박자 정확도)**: `librosa` 온셋 검출 vs. 타깃 비트 그리드 → 중앙값 오차 **≤ 35 ms**, p90 **≤ 60 ms**.
2. **Pitch Accuracy (음정 정확도)**: 합성된 리드 보컬/악기 트랙에 `RMVPE` F0 재추출 vs. 목표 MIDI 노트 → 유성음 중앙값 오차 **≤ 40 cents** (반음의 40% 이내).
3. **Audio Dynamics & Integrity**: Integrated loudness `-14 ± 2 LUFS`, True Peak `< -0.5 dBTP` (클리핑 0건), 의도치 않은 무음 갭(`> 250ms`) 0건.
4. **A/V Sync & Frame Integrity**: 검은 프레임/정지 프레임/오디오-비디오 길이 불일치(`> 40ms`) 0건.
5. **Visual Diagnostic Pack 자동 생성 (Claude Code & GPT의 "눈과 귀")**:
   - `diag_audio.png`: 상단 파형 + 타깃 비트 수직선(초록) vs. 실제 어택(빨강/노랑 오차 표시) + 하단 목표 MIDI 피아노롤 vs. 실제 `RMVPE` F0 곡선(빨간 이탈 구간 하이라이트).
   - `diag_storyboard.png`: 4×4 또는 4×6 타임스탬프+마디 번호(`Bar 1.1`, `Bar 1.3`, ...)가 찍힌 **고밀도 키프레임 컨택트 시트** (Claude Code가 이미지 2장만 읽고도 컷 리듬·표정 변화·좌우반전·자막 가독성을 한눈에 평가!).

#### Stage 2: Multimodal Director Critique (연출·코미디 검수)
- **Claude Code / Codex 실행 시**: 에이전트가 Stage 1 JSON + `diag_audio.png` + `diag_storyboard.png`를 직접 보고 *"Bar 3의 '얼음!' 어택이 48ms 늦고, Bar 4 컷이 표정 없는 프레임에서 잘렸다 → `source_start_ms`를 +60ms 당기고 `pitch_shift_st`를 -0.3 보정"* 식으로 EDL JSON을 직접 패치 후 재렌더. (환경변수에 `GEMINI_API_KEY`가 있으면 `--critic gemini`로 실제 오디오+비디오 청취 평가도 병행!)
- **웹 앱(프로덕션) 실행 시**: Stage 1 DSP 통과 후 **`gemini-3.5-flash-lite`($0.0034) 또는 `gemini-helium`($0.0138)**에 렌더링된 MP4를 직접 전달해 **음성 명료도·박자 체감·유머 타이밍·시각 컷 리듬**을 1~10점 채점 + JSON 패치 지시 생성 → 8점 미만이면 최대 2회 자동 리패치.

---

## 4. 핵심 데이터 계약: Canonical EDL JSON 스키마 (v1 초안)

스킬, 서버 렌더러, 브라우저 웹 에디터 3곳이 **단 하나의 JSON 포맷**을 읽고 쓴다.

```json
{
  "version": "1.0",
  "mode": "melodic_instrument",
  "bpm": 130.0,
  "key": "C minor",
  "aspect_ratio": "9:16",
  "duration_ms": 30000,
  "sources": [
    { "id": "src_friend_a", "path": "friend_a.mp4", "fps": 30, "cached_bank": "bank_a.json" }
  ],
  "backing_track": {
    "type": "preset_or_user",
    "path": "presets/funk_130_cc0.wav",
    "gain_db": -3.0,
    "beat_offset_ms": 0
  },
  "tracks": [
    {
      "id": "lead_1",
      "role": "melody",
      "panel": { "x": 0, "y": 0, "w": 1.0, "h": 0.5 },
      "events": [
        {
          "id": "ev_001",
          "source_id": "src_friend_a",
          "clip_start_ms": 4120,
          "clip_end_ms": 4480,
          "timeline_start_ms": 0,
          "timeline_end_ms": 461,
          "text": "얼음!",
          "source_f0_hz": 233.1,
          "target_midi": 60,
          "pitch_mode": "flatten_and_shift",
          "pitch_shift_st": 2.0,
          "gain_db": 0.0,
          "visual_fx": { "flip_h": false, "reverse": false, "zoom_punch": 1.08 }
        }
      ]
    }
  ],
  "captions": [
    { "start_ms": 0, "end_ms": 923, "text": "얼음!!", "style": "impact_pop" }
  ]
}
```

---

## 5. 음질·편집 품질을 결정짓는 DSP 핵심 디테일 (경쟁작 실패 요인 극복)

1. **음절 경계 "모음 코어(Vowel Core)" 트리밍**: WhisperX 타임스탬프에는 앞뒤 숨소리/무음이 섞인다 (`madgen` 교훈). 에너지 포락선(RMS) + 유성음(VUV) 마스크로 **어택 시작점을 5ms 단위로 스냅**해야 박자가 칼같이 맞는다.
2. **피치 처리 이원화**:
   - **Mode A (대사·뮤지컬)** / **Mode C (랩)**: 과도한 피치 평탄화는 로봇처럼 들린다 → 원본 억양을 살리되 평균 F0만 목표 스케일로 부드럽게 보정 (`preserve_contour: 0.7`).
   - **Mode B (음MAD 악기화)**: `pyworld`로 F0를 목표 MIDI 주파수에 **완전 평탄화(flatten)**하고, 음표가 클립보다 길면 모음 중간 구간을 크로스페이드 루핑(sustain)해 악기처럼 길게 뽑는다.
3. **고역/저역 믹스 정리 (Tweenslop·DAW 표준)**: 사람 클립에 200Hz 하이패스 필터(저음 웅웅거림 제거) + 킥 어택 시 가벼운 덕킹 + 마스터 리미터(`-0.5 dBTP`) 적용.
4. **클릭 잡음 방지**: 모든 컷 경계에 `5~10ms` 오디오 페이드인/아웃 적용(브라우저 WebAudio 버퍼 이음매 클릭 방지 포함).

---

## 6. 클라우드 및 웹 인프라 스택

| 계층 | 선택 기술 | 선택 근거 |
|---|---|---|
| **프론트엔드 + 웹 에디터** | Next.js / Vite (React + TypeScript) + Tailwind + **WebAudio + `@soundtouchjs/audio-worklet`** + **WebCodecs + `Mediabunny` (MPL-2.0)** | 서버 재렌더 없이 즉시 음정/박자 수정 프리뷰($0), 모바일 OOM 회피, `ffmpeg.wasm` 대비 압도적 속도 |
| **API / 인증 / 코인 원장** | **Cloudflare Workers** ($5/월) + **Cloudflare D1** (SQLite) | 글로벌 엣지 저지연, 고정비 최소 |
| **미디어 스토리지** | **Cloudflare R2** ($0.0185/GB-월, **Egress $0**) | 바이럴 영상 다운로드·프리뷰 트래픽 비용 $0, 7~30일 자동 TTL로 MadLipz형 스토리지 폭증 방지 |
| **GPU / CPU 워커** | **Modal Serverless** (L4 24GB GPU $0.000206/s + 4-core CPU $0.000070/s) | Scale-to-zero(유휴비 $0), $30/월 무료 크레딧, Demucs+WhisperX+RMVPE를 24GB VRAM에 동시 적재해 콜드스타트 최소화 |
| **글로벌 결제 (Phase 3)** | **Creem.io** (1순위, 3.9% + $0.40 MoR) / **Paddle** (2순위) / **Stripe** (법인 설립 시) | 상세 비교는 `docs/05-monetization-and-unit-economics.md` 참조 |
