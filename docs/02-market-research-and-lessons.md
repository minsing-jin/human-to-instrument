# 02. Global Market Research, Open-Source Audit & Failure Lessons

> 실측 검증일: 2026-12-28 · 조사 범위: 7개 권역(현지어 검색) + GitHub/GitLab/npm/PyPI 전수조사 + 주요 채널(PH/App Store/HN/Reddit/IH/YC/Disquiet/Qiita/Zenn/36kr/V2EX) + 실패·종료·법적 사례 10건

---

## 1. 핵심 시장 발견: "Audio–Video Split"의 거대한 공백

전 세계 어디에도 **오디오(음절 자르기·음정 튜닝·박자 정렬)와 비디오(컷·반전·패널·립싱크)를 결합해 원샷 생성 + 웹 수정 + 크로스-LLM 스킬로 제공하는 제품이 없다.**

- **오디오 샘플러 계열**(`Koala Sampler`, `PadLoop`, `OpenUtau`, `HiFiShifter`, `SlowSampler2`): 영상에서 소리를 잘라 음계로 연주할 수 있지만 **영상을 버린다(Audio-only)**.
- **비트싱크 영상 편집기 계열**(`CapCut AutoCut`, `Beatleap`, `Vidbeat`, `SoundXtract`, `Vyra MCP`, `otomadmaker`): 음악 박자에 맞춰 영상을 자르지만 **원본 클립의 소리를 끈다(Muted visual montage)**.
- **진짜 YTPMV/비디오 샘플러 계열**(`EboSuite` €129+Ableton, `OtomadHelper`+Windows VEGAS Pro, `madgen` CLI, `rip chopper` macOS 베타): 데스크톱/유료 DAW/CLI에 갇혀 있어 일반 유저와 AI 에이전트가 접근하지 못한다.

---

## 2. 권역별 경쟁 지형 전수조사

### 2.1 북미 · 영어권
| 서비스/도구 | URL | 지표·가격 | 강점 | 치명적 한계 |
|---|---|---|---|---|
| **rip chopper** | https://ripchopper.com/ | macOS 프라이빗 베타 | 40패드 A/V 라이브 샘플러 + 4스템 분리 + 90초 소급 녹음(Rewind) | macOS 전용, 라이브 패드 연주 숙련 필요, 자동 편곡/음정 튜닝/웹 없음 |
| **BeatCut - Sampler for Video** | https://apps.apple.com/us/app/beatcut-sampler-for-video/id6756845786 | iOS $4.99 (7리뷰 5.0★) | 16패드 A/V 샘플러 + AUv3/MIDI | iOS 전용, 속도 변경만 가능(독립 피치시프트 불가), 원샷 자동화 없음 |
| **Mixy (YC F25)** | https://www.ycombinator.com/companies/mixy | 3개월 **150만 유저**, 1,800만 매시업, **$20K MRR**, $5/주 | 비생성 리믹스 폭발 수요 증명 | 기존 곡 2개 오디오 매시업(사람 영상 악기화 아님), 저작권으로 소셜 피드 중단, 주간 구독 반발 |
| **Vyra (Beat-Sync MCP)** | https://www.usevyra.com/tools/beat-sync-video-editor | MCP $24/월, AI $54/월 | **크로스-LLM MCP 영상 편집** 상용 선례 | 클립 음성 끄고 배경곡 박자에 맞춰 자르는 몽타주 전용 |
| **MercMix** | https://mercmix.com/ | 무료 웹 | 브라우저 Sentence Mixing + Rubber Band WASM + 단어별 피치/속도 팝오버 | Team Fortress 2 캐릭터 하드코딩(내 영상 업로드 불가), 음악 박자 없음 |
| **YouTube Sequencer** | https://youtubesequencer.com/ | 무료 웹, **HN 143점** | 브라우저 32스텝 유튜브 드럼 시퀀서 | 유튜브 임베드 버퍼링, 로컬 업로드·피치·MP4 내보내기 없음 |

### 2.2 유럽
| 서비스/도구 | 국가·URL | 지표·가격 | 한계 |
|---|---|---|---|
| **EboSuite** | 네덜란드 · https://www.ebosuite.com/ebosuite/ | **€129 단건** (Mac/Win) | 상용 중 가장 근접(MIDI 비디오 피치/슬라이스)하나 유료 **Ableton Live Suite 필수** |
| **PadLoop** | 스페인 · https://padloop.net/sample-sound-from-video/ | **€9.99 단건** (5K+ DL) | 폰 영상 음절을 음계 키보드로 연주 가능하나 **영상 폐기(오디오 전용)** |
| **Koala Sampler** | 영국 · https://apps.apple.com/us/app/koala-sampler-beat-maker/id1449584007 | **$4.99** (#4 US Music, 4.8★, 100K+ Android) | 모바일 샘플러 UI/UX 교과서이나 **오디오 전용** |
| **Resolume / Mixvibes / Zwobot** | NL / FR / DE | €299–€799 / $79–$149 / $39 | 공연장 VJ 루프 트리거 도구(대사·멜로디 편집 불가) |
| **Beatleap (Lightricks)** | 이스라엘/EMEA | 47K 리뷰 4.8★ ($5.99–$9.99/월) | 셔플 재미 UX는 우수하나 무음 몽타주 전용, 수동 수정 불가 및 구독 불만 다수 |

### 2.3 한국 · 일본 · 중국 (동아시아 음MAD · 音MAD · 鬼畜 생태계)
- **공통 사실**: **Disquiet(한국), Qiita/Zenn(일본), 36kr/V2EX(중국) 어디에도 벤처 투자받은 상용 사람→악기 편집 스타트업이 단 한 곳도 없다.**
- **한국**: 제프프(1.67억 조회) 등 메가 히트 수요에도 창작자는 REAPER+VocalShifter+FL+Vegas/AE 4~5개 툴을 수동 연결. 최근 개인 OSS `Source_extractor`(0★, 2026-11), `Speech-Extractor`(0★, 2026-11)가 나왔으나 오디오 슬라이스 추출만 수행.
- **일본**: 니코니코 음MAD 10선 투표 창작자 매년 성장(2025년 465명). `madgen`(29★, 2026-09)이 가장 근접한 자동 CLI이나 일본어 USTX/MIDI 필수·4GB GPU·웹 UI 전무. `otomadmaker`(¥500/¥150월)는 무음 영상 전용. `oto-eum`(0★, 2026-11)은 초기 브라우저 프로토타입.
- **중국**: Bilibili 鬼畜 튜토리얼 단일 81만 조회. `OpenUtau`(4,810★)·`HiFiShifter`(111★)는 오디오 전용(음원 자르기 3일 소요 — 창작자 최대 고통). `OtomadHelper`(112★)는 유료 Windows Vegas 전용. `OttoSmasher`(21★, 2026-12)는 에이전트 네이티브 에셋 관리자이나 합성/렌더 미지원. `otomad-setup`(1★, 2026-12, npm)은 MCP 골격만 있고 핵심 DSP 도구 미구현 스텁.

### 2.4 신흥국 (인도 · 동남아 · 남미 · 중동 · 아프리카)
- **인도**: Yashraj Mukhate의 볼리우드/드라마 대사 리믹스(2026-12 "No Cap Bro" 랩/가르바 등)가 주류 문화. **CapCut이 2020년부터 현재까지 앱스토어 차단 상태**여서 VN(인도 iOS 월 ~$140K 매출)·Alight Motion으로 파편화 → **무설치 웹앱 진입의 초대형 블루오션**.
- **동남아(인니·베트남·태국)**: *Jedag Jedug*(인니, CapCut 전체 매출 #3), *Nhạc Chế / Jet Jet*(베트남) 등 비트 밈 편집 문화 거대하나 전용 대사→악기 앱 부재.
- **브라질/중남미**: 수만 영상의 **YTPBR** 전통 + 2025–2026 **MTG 브라질 펑크 대사 초핑** 대유행. 브라우저 마이크로 앱 **[Tweenslop](https://tweenslop.com/how-to-make-tweenslop/music)**(2026-11)이 무가입·로컬 WebAudio로 3초 대사를 4마디 펑크로 자르는 UX의 폭발적 반응 입증.
- **중동·아프리카**: 이집트 마흐라가나트·아랍/나이지리아 CapCut 밈 템플릿 활발, 전용 앱 없음.

---

## 3. 오픈소스 생태계 전수조사 (31개 직접 프로젝트 + 핵심 빌딩블록)

### 3.1 2026년 OSS 최신 동향
2026년 하반기 들어 에이전트/브라우저 기반 음MAD 도구(`madgen`, `OttoSmasher`, `Eiki-YTPMV-Maker`, `oto-eum`, `otomad-setup`, `ToboSampler`)가 동시다발로 등장해 **수요 변곡점**을 증명했지만, 모두 **단일 조각(에셋만 / 모션만 / 오디오만 / CLI만)**에 머물러 있다.

### 3.2 핵심 파이프라인 빌딩블록 & 라이선스 경계선 (필독)

| 단계 | 선택 후보 (상용 안전 Permissive) | 스타·라이선스 | 주의할 Copyleft (코어 분리 필요) |
|---|---|---|---|
| **스템 분리** | **[adefossez/demucs](https://github.com/adefossez/demucs)** | 3,772★ (+10K archived) · **MIT** | — |
| **음절/단어 강제정렬** | **[m-bain/whisperX](https://github.com/m-bain/whisperX)** | 27,228★ · **BSD-2** | MFA (MIT이나 Conda/Kaldi 무거움) |
| **음정(F0) 추정** | **[Dream-High/RMVPE](https://github.com/Dream-High/RMVPE)** (`rmvpe-onnx`) | 337★ · **Apache-2.0** | `crepe` (MIT, 구형 TF 느림) |
| **오디오→MIDI** | **[spotify/basic-pitch](https://github.com/spotify/basic-pitch)** | 6,306★ · **Apache-2.0** | — |
| **피치 평탄화·시프트** | **[pyworld](https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder)** + **`librosa`** | 799★ **MIT** / 10.5K★ **ISC** | **`rubberband` (GPL-2.0)**, **`pedalboard` (GPL-3.0)**, **`Parselmouth` (GPL-3.0)** |
| **서버 영상 합성** | **FFmpeg (LGPL 빌드)** | 70.8K★ · **LGPL-2.1** | GPL 코덱 빌드(libx264) 시 프로세스 격리 주의 (`libopenh264`/격리 워커) |
| **브라우저 편집·렌더** | **[Vanilagy/mediabunny](https://github.com/Vanilagy/mediabunny)** + **WebCodecs** + **[SoundTouchJS](https://github.com/cutterbl/SoundTouchJS)** | 7,709★ **MPL-2.0** / **LGPL-2.1** | `ffmpeg.wasm` (32MB 무거움 + COOP/COEP + GPL), `Remotion` (4인 이상 상용 시트 과금) |

> **배울 점**: `pyworld`(MIT)는 `madgen`과 `truman-panopticon-otomad`에서 이미 검증된 **짧은 사람 모음의 음정 평탄화·지속(Sustain) 최강 엔진**이며 CPU에서도 초고속이다. 브라우저에서는 `Mediabunny`(MPL-2.0, `Eiki-YTPMV-Maker`와 Remotion 공식 파트너 검증) + `SoundTouchJS` 조합이 `ffmpeg.wasm`의 모바일 OOM/속도 문제를 완벽히 대체한다.

---

## 4. 실패·종료·법적 사례 10선에서 뽑은 "절대 규칙 7계명"

| # | 사례 | 사망/타격 원인 | 우리가 적용할 절대 규칙 |
|---|---|---|---|
| 1 | **Ditty.it** ($45.4M → 2019 종료) | 상용 음원 라이선스 + 무료 바이럴 서버 렌더 적자 | **규칙 1**: 내장 곡은 100% CC0/퍼블릭도메인/오리지널. 무료 체험은 15초·저원가 티어로 상한 잠금. |
| 2 | **Songify** (900만 유저 → 방치/삭제) | 오디오 원샷 신기함 후 리텐션 붕괴 | **규칙 2**: "뽑기(획득)" 직후 **웹 타임라인 에디터(창작·수정)**로 자연스럽게 이어지는 2단 UX. |
| 3 | **MadLipz** (6,000만 유저 → 2023 종료) | 영상 호스팅 트래픽 비용 폭증, 수익화 실패 | **규칙 3**: 소셜 피드 절대 금지. 제작→공유(TikTok/Shorts/Reels) 파이프라인 + R2 단기 TTL($0 egress). |
| 4 | **Dubsmash / Vine / Lasso** | TikTok 대비 독립 소셜 피드 승산 제로 | **규칙 4**: 플랫폼이 아니라 **최강의 숏폼 무기(Tool + Skill)**로 포지셔닝. |
| 5 | **Triller** (2025-12 상장폐지) | 메이저 음반사 라이선스 소송($4.5M+) | **규칙 5**: 상용 음원 호스팅/검색 카탈로그 금지. |
| 6 | **한국 심영물(SBS)·2025 음성권 가처분 / Bilibili 소송 / Maestro Ziikos** | 드라마·셀럽 무단 사용 + 팝송 작곡권 스트라이크 | **규칙 6**: 셀럽/드라마 소스팩 내장 금지. **"내 친구·내 영상·반려동물 악기화"** 메인 메시지 + 중립 편집기 구조 + Content-ID-Free 내장 멜로디. |
| 7 | **방치된 OSS (`CLI_sentence_mixing`·`ytpmv-generator`)** | 설치 지옥, 2시간 렌더, 자동 피치 감지 실패 | **규칙 7**: `uv`/단일 스크립트 원커맨드 설치, 초단위 렌더, **자동 F0 추정 + 2-Stage 정량/멀티모달 검증 루프** 필수. |
