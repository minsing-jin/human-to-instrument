# 06. Implementation Roadmap & Verification Gates

> 전략: **"결제부터 붙이지 말고, 진짜 웃기고 박자·음정이 맞는 결과물이 자동으로 나오는지 먼저 증명한다."**
> Phase 1(오픈소스 스킬 + 검증 엔진)로 품질 게이트를 통과한 뒤, Phase 2(웹 뽑기 + 타임라인 에디터), Phase 3(글로벌 결제 + 오픈소스/바이럴 런칭) 순으로 진행한다.

---

## Phase 1: Cross-LLM Open-Source Skill & Quality Proof (Week 1–3)

**목표**: 내 로컬(Claude Code / Codex / Gemini Neon)에 친구 영상이나 밈 영상을 던졌을 때, **박자 오차 ≤35ms · 음정 오차 ≤40 cents**로 Mode A·B·C 결과물을 자동 생성·자가검증·재수정해내는 오픈소스 스킬 완성.

### 작업 패키지
1. **1-A. `h2i-core` 소스 분해기 (`scripts/analyze.py`)**
   - 입력 영상(1~N개) 및 선택 음악 파일 분석.
   - `Demucs`(보컬/MR 분리) + `WhisperX`(단어/음절 타임스탬프) + `RMVPE`(F0 음정 곡선) + `librosa`(온셋/BPM/에너지) + `basic-pitch`(타깃 곡 MIDI).
   - 결과물을 캐시 가능한 `clip_bank.json` + 개별 모음/대사/드럼 후보 인덱스로 저장.
   - 모음 코어 트리밍(앞뒤 무음/숨소리 5ms 단위 제거) 및 클립별 대표 표정 썸네일 추출.
2. **1-B. 3대 모드 EDL 생성기 (`scripts/auto_edl.py`) + 내장 CC0 프리셋**
   - CC0/오리지널 비트 & MIDI 프리셋 5종(브라질 펑크 130 BPM, 뮤지컬/드라마틱 110 BPM, YTPMV 업템포 150 BPM, 힙합 붐뱁 95 BPM, 클래식/밈 퍼블릭도메인 멜로디).
   - **Mode A (제프프 대사+비트)**: 에너지/감정 높은 대사 자동 선별 → 마디 배치 + 완만한 피치 보정 + 코믹 자막 생성.
   - **Mode B (함정카드 음MAD/YTPMV)**: 모음 클립→멜로디/베이스, 짧은 파열음→드럼 매핑 + 좌우반전/멀티패널 자동 레이아웃.
   - **Mode C (랩/플로우 매시업)**: 타깃 음악 BPM/비트/보컬 리듬에 소스 발화 단어·구절 정렬.
3. **1-C. 고품질 합성 렌더러 (`scripts/render.py`)**
   - `pyworld`(MIT) F0 평탄화/시프트 + 모음 크로스페이드 서스테인 + 200Hz HPF + 마스터 리미터(`-0.5 dBTP`).
   - FFmpeg `filter_complex`로 프레임 정밀 컷·좌우반전·줌 펀치·멀티패널 합성·자막 번인.
4. **1-D. 2-Stage 다중 검증 엔진 (`scripts/verify.py`)**
   - **Stage 1 ($0)**: 박자(ms), 음정(cents), LUFS/클리핑, A/V 싱크 정량 리포트 JSON + **`diag_audio.png` + `diag_storyboard.png`** 자동 생성.
   - **Stage 2 (선택/웹)**: `GEMINI_API_KEY` 감지 시 `gemini-3.5-flash-lite` / `gemini-helium`으로 렌더링된 MP4를 직접 시청 평가하고 JSON 수정 지시 반환.
5. **1-E. Cross-LLM Skill 패키징 (`skills/human-to-instrument-remix/`)**
   - `SKILL.md` (표준 6-key frontmatter), `agents/openai.yaml`, `references/*.md`, `install.sh` (`.agents/skills/` + `.claude/skills/` 심볼릭 링크).
   - `skills-ref validate` 검증 통과 및 Claude Code / Codex / Gemini CLI 실전 테스트.

### ✅ Phase 1 통과 게이트 (Go/No-Go Check)
- 실제 테스트 영상 3세트(대사형, 짧은 밈/리액션형, 음악+영상 매시업)에서 **자동 검증 루프 2~3회 안에 박자 중앙오차 ≤35ms, 음정 오차 ≤40 cents 달성**.
- 사람이 직접 들어봤을 때 "어? 진짜 악기/노래처럼 들리고 웃기네!" 수준의 퀄리티 확인 → 확인 후 Phase 2 진입.

---

## Phase 2: Gacha Web App & Browser Timeline Editor (Week 4–6)

**목표**: 설치 없이 웹에서 누구나 30초 만에 뽑기 재미를 느끼고, 바로 타임라인에서 음정·박자·클립을 고칠 수 있는 베타 웹 오픈.

### 작업 패키지
1. **2-A. 서버리스 미디어 백엔드 (Modal + Cloudflare Workers/R2/D1)**
   - Modal L4(추출 워커) + Modal CPU(합성/검증 워커) 배포, 소스 영상 해시 기반 R2 캐싱(재뽑기 5초).
   - Cloudflare Workers API + R2 Presigned Upload/Download + 7일/30일 TTL 수명주기 규칙.
2. **2-B. Gacha 뽑기 프론트엔드 (Tweenslop × Mixy × rip chopper 벤치마킹)**
   - 무가입 랜딩 + **즉시 체험 샘플 3종** + `Slot A(영상) + Slot B(스타일/음악)` + `Surprise Me! 🎰` 버튼.
   - 뽑기 연출 + 박자/음정 검증 배지 + 하단 **Roll History (Rewind)** 트레이.
3. **2-C. 4×4 A/V 패드 & 웹 타임라인 에디터 (Koala × MercMix 벤치마킹)**
   - `4×4 컬러 패드`: 클릭/키보드로 얼굴+소리 실시간 연주 + 클립 잠금.
   - `타임라인 에디터`: 단어/음절 클릭 → **MercMix식 플로팅 팝오버**(`Pitch ±st`, `Timing ±1/16`, `Speed`, `Flip`, `클립 교체`) + 피치 노트 드래그.
   - **WebAudio + `@soundtouchjs/audio-worklet`**(실시간 음정 미리듣기) + **WebCodecs + `Mediabunny`**(브라우저 직접 MP4 내보내기).
4. **2-D. 웹 ↔ 스킬 양방향 EDL 호환**
   - 웹에서 만든 결과를 `.h2i.json`으로 내보내 Claude Code 스킬로 이어서 편집하거나, 스킬에서 만든 EDL을 웹 에디터로 열어 미세 수정 가능.

### ✅ Phase 2 통과 게이트
- 베타 테스터(지인/커뮤니티) 20명 대상 테스트에서 **재뽑기율 ≥40%**, **웹 에디터 진입률 ≥30%**, 모바일/데스크톱 크래시 0건, 60초 실측 COGS ≤$0.09 확인.

---

## Phase 3: Global Payments (15% Net Margin) & OSS/Viral Launch (Week 7–8)

**목표**: 글로벌 결제 연동 및 오픈소스 + 웹 동시 런칭.

### 작업 패키지
1. **3-A. Creem.io (MoR) 글로벌 코인팩 결제 연동**
   - Starter `$2.99 (20 Pulls)` / Party `$4.99 (38 Pulls)` / Creator `$9.99 (80 Pulls)` + D1 크레딧 원장 + 웹훅 멱등성 처리 + 셀프 환불 플로우(차지백 방지).
   - 무료 15초 맛보기(Lite 티어, Cloudflare Turnstile 봇 방지 + 세션/IP 레이트리밋).
2. **3-B. 오픈소스 & 글로벌 바이럴 배포**
   - `github.com/minsing-jin/human-to-instrument` 오픈소스 공개 (MIT 라이선스, 데모 GIF/영상, `install.sh` 1줄 설치).
   - 배포 채널: **Show HN**, **Product Hunt**, **Reddit (`r/YTPMV`, `r/sampling`, `r/ClaudeAI`)**, **디시 `합영갤`**, **X/TikTok/Shorts/Reels** 9:16 비교 영상(원본 친구 영상 → 30초 만에 악기화).
   - 관측 지표 대시보드: Run별 실제 Modal/Gemini 원가 vs. 코인 매출 실시간 마진 모니터링(15% 하회 경보).
