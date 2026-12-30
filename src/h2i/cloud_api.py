"""Commercial API Gateway for Human-to-Instrument Editing Agent (ZERO local ML models!).

Replaces heavy/low-accuracy local ML models (faster-whisper base, local Demucs/PyTorch) with
production commercial APIs + tiny deterministic FFmpeg/DSP editing primitives:
  1. Cloud Transcription & Exact Phrase Timestamps (`transcribe_audio_cloud`):
       - Auto-routes to Groq Whisper-large-v3-turbo (`GROQ_API_KEY`), Deepgram Nova-3 (`DEEPGRAM_API_KEY`),
         OpenAI Whisper/Transcribe (`OPENAI_API_KEY`), or Gemini 4 Neon Native Audio (`OPENROUTER_API_KEY` / `GEMINI_API_KEY`).
  2. Cloud Stem Separation (`separate_stems_cloud`):
       - Auto-routes to LALAL.AI v1 (`LALAL_API_KEY`), Mureka Audio-Separation-3 (`MUREKA_API_KEY`),
         or Serverless Modal BS-RoFormer / Meta Stem Fission v1-Small (`H2I_STEM_API_URL`, ~$0.004-$0.009/song).
       - Zero-key deterministic fallback: FFmpeg stereo center-cancel / Mid-Side extraction (0 local ML!).
  3. SOTA Multimodal Editing Director (`call_sota_director`) & Native Audio Critic (`call_sota_audio_critic`):
       - `google/gemini-4-neon` (native audio+video ears/eyes) + `anthropic/claude-opus-5.6` (comedy/lyric editing brain).
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    if not path.exists():
        return {}
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def resolve_llm_route(role: str = "director") -> dict[str, str] | None:
    """Resolve an OpenAI-compatible endpoint for `role` from the user's omp config.

    role "director" -> modelRoles.default, "vision" -> modelRoles.vision (both e.g. `myproxy/devin/claude-opus-5-5:high`).
    The provider prefix is looked up in ~/.omp/agent/models.yml (baseUrl + apiKey; apiKey may name an env var).
    `H2I_DIRECTOR_MODEL` / `H2I_VISION_MODEL` override the role spec with the same `provider/model` syntax.
    """
    omp_dir = Path.home() / ".omp" / "agent"
    env_key = {"director": "H2I_DIRECTOR_MODEL", "vision": "H2I_VISION_MODEL"}[role]
    spec = os.environ.get(env_key)
    if not spec:
        roles = _load_yaml(omp_dir / "config.yml").get("modelRoles") or {}
        spec = roles.get("default" if role == "director" else "vision")
    if not spec:
        return None
    spec = str(spec).split(":", 1)[0]
    provider, _, model = spec.partition("/")
    prov = (_load_yaml(omp_dir / "models.yml").get("providers") or {}).get(provider)
    if not prov or not model:
        return None
    key = str(prov.get("apiKey", ""))
    key = os.environ.get(key, key)
    return {"url": str(prov["baseUrl"]).rstrip("/") + "/chat/completions", "key": key, "model": model}


def call_llm_json(content: Any, role: str = "director", max_tokens: int = 2000, timeout: int = 120) -> dict[str, Any] | None:
    """Send one user message (text or OpenAI content parts) to the omp-routed model and parse the first JSON object."""
    route = resolve_llm_route(role)
    if route is None:
        return None
    try:
        r = requests.post(
            route["url"],
            headers={"Authorization": f"Bearer {route['key']}", "Content-Type": "application/json"},
            json={"model": route["model"], "messages": [{"role": "user", "content": content}], "temperature": 0.3, "max_tokens": max_tokens},
            timeout=timeout,
        )
        if r.status_code != 200:
            return None
        raw = r.json()["choices"][0]["message"].get("content") or ""
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        return json.loads(m.group(0)) if m else None
    except Exception:
        return None


def locate_speaker_crop(
    video_path: str | Path, t_ms: int, src_w: int, src_h: int, panel_aspect: float = 9 / 16,
) -> tuple[float, float, float, float] | None:
    """Find the talking person's face in one frame (omp vision role) and return a panel-shaped crop around it.

    Returns normalized (x, y, w, h) for VisualFX.crop, sized ~3.2x the face height (head + shoulders), or None
    when no face is visible or the face already fills the frame.
    """
    import tempfile

    with tempfile.TemporaryDirectory(prefix="h2i_face_") as td:
        jpg = Path(td) / "f.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{t_ms / 1000:.3f}", "-i", str(video_path), "-vframes", "1", "-vf", "scale=640:-2", "-q:v", "4", str(jpg)],
            capture_output=True,
        )
        if not jpg.exists():
            return None
        b64 = base64.b64encode(jpg.read_bytes()).decode("ascii")
    js = call_llm_json([
        {"type": "text", "text": (
            "Locate the face of the main real person (the speaker, e.g. a streamer facecam or interviewee) in this video frame. "
            "Ignore game characters, crowds, logos and text. Return ONLY JSON "
            '{"face": [x, y, w, h]} with values normalized 0..1 of the full frame, or {"face": null} if no real face is visible.'
        )},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ], role="vision", max_tokens=200, timeout=60)
    face = (js or {}).get("face")
    if not (isinstance(face, list) and len(face) == 4):
        return None
    try:
        fx, fy, fw, fh = (float(v) for v in face)
    except (TypeError, ValueError):
        return None
    if fw <= 0 or fh <= 0 or fh >= 0.45:
        return None  # no face, or already a close-up
    # Work in pixels so the crop has the panel's aspect ratio
    ch_px = min(src_h, fh * src_h * 3.2)
    cw_px = min(src_w, ch_px * panel_aspect)
    ch_px = cw_px / panel_aspect
    cx_px = (fx + fw / 2) * src_w - cw_px / 2
    cy_px = (fy + fh / 2) * src_h - ch_px * 0.42  # face slightly above centre
    cx_px = min(max(0.0, cx_px), src_w - cw_px)
    cy_px = min(max(0.0, cy_px), src_h - ch_px)
    return (round(cx_px / src_w, 4), round(cy_px / src_h, 4), round(cw_px / src_w, 4), round(ch_px / src_h, 4))


def _encode_audio_mp3_b64(audio_path: Path, max_seconds: float | None = 35.0) -> str:
    """Convert any WAV/MP4/M4A cleanly into a compact 96kbps MP3 base64 string for native-audio cloud APIs."""
    tmp_mp3 = audio_path.with_suffix(".cloud.mp3")
    cmd = ["ffmpeg", "-threads", "2", "-y", "-i", str(audio_path), "-vn"]
    if max_seconds is not None:
        cmd.extend(["-t", f"{max_seconds:.2f}"])
    cmd.extend(["-ac", "1", "-ar", "24000", "-b:a", "96k", str(tmp_mp3)])
    subprocess.run(cmd, check=True, capture_output=True)
    try:
        return base64.b64encode(tmp_mp3.read_bytes()).decode("ascii")
    finally:
        tmp_mp3.unlink(missing_ok=True)


def available_cloud_providers() -> dict[str, list[str]]:
    """Report which commercial API keys are active in the current environment."""
    stt: list[str] = []
    if os.environ.get("GROQ_API_KEY"):
        stt.append("groq:whisper-large-v3-turbo")
    if os.environ.get("DEEPGRAM_API_KEY"):
        stt.append("deepgram:nova-3")
    if os.environ.get("OPENAI_API_KEY"):
        stt.append("openai:whisper-1")
    if os.environ.get("OPENROUTER_API_KEY"):
        stt.append("openrouter:google/gemini-4-neon")
    elif os.environ.get("GEMINI_API_KEY"):
        stt.append("google:gemini-native-audio")

    stems: list[str] = []
    if os.environ.get("H2I_STEM_API_URL"):
        stems.append("modal:stem-fission-v1-small/bs-roformer-1297")
    if os.environ.get("LALAL_API_KEY"):
        stems.append("lalal.ai:v1")
    if os.environ.get("MUREKA_API_KEY"):
        stems.append("mureka:audio-separation-3")
    if not stems:
        stems.append("ffmpeg:stereo-mid-side-fallback")

    llms: list[str] = []
    if os.environ.get("OPENROUTER_API_KEY"):
        llms.extend(["openrouter:google/gemini-4-neon", "openrouter:anthropic/claude-opus-5.6", "openrouter:openai/gpt-6.3-astra"])
    return {"stt": stt, "stems": stems, "director_llms": llms}


# ==============================================================================
# 1. CLOUD SPEECH & SUNG-LYRIC TIMESTAMP EXTRACTION (ZERO LOCAL WHISPER!)
# ==============================================================================
def _transcribe_groq(audio_path: Path, language: str | None) -> list[dict] | None:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return None
    tmp_mp3 = audio_path.with_suffix(".groq.mp3")
    subprocess.run(["ffmpeg", "-threads", "2", "-y", "-i", str(audio_path), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", str(tmp_mp3)], check=True, capture_output=True)
    try:
        with tmp_mp3.open("rb") as f:
            data = {"model": "whisper-large-v3-turbo", "response_format": "verbose_json", "timestamp_granularities[]": "word"}
            if language and language != "auto":
                data["language"] = language
            r = requests.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {key}"},
                files={"file": (tmp_mp3.name, f, "audio/mpeg")},
                data=data,
                timeout=45,
            )
        if r.status_code != 200:
            return None
        js = r.json()
        words = [{"w": w["word"].strip(), "s": int(round(w["start"] * 1000)), "e": int(round(w["end"] * 1000))} for w in js.get("words", []) if w.get("word", "").strip()]
        if words:
            return [{"s": words[0]["s"], "e": words[-1]["e"], "text": js.get("text", "").strip(), "words": words}]
        return [{"s": int(round(s["start"] * 1000)), "e": int(round(s["end"] * 1000)), "text": s["text"].strip(), "words": []} for s in js.get("segments", []) if s.get("text", "").strip()]
    except Exception:
        return None
    finally:
        tmp_mp3.unlink(missing_ok=True)


def _transcribe_deepgram(audio_path: Path, language: str | None) -> list[dict] | None:
    key = os.environ.get("DEEPGRAM_API_KEY")
    if not key:
        return None
    tmp_mp3 = audio_path.with_suffix(".dg.mp3")
    subprocess.run(["ffmpeg", "-threads", "2", "-y", "-i", str(audio_path), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", str(tmp_mp3)], check=True, capture_output=True)
    try:
        params = {"model": "nova-3", "smart_format": "true", "utterances": "true"}
        if language and language != "auto":
            params["language"] = language
        r = requests.post(
            "https://api.deepgram.com/v1/listen",
            headers={"Authorization": f"Token {key}", "Content-Type": "audio/mpeg"},
            params=params,
            data=tmp_mp3.read_bytes(),
            timeout=45,
        )
        if r.status_code != 200:
            return None
        js = r.json()
        utts = js.get("results", {}).get("utterances", [])
        out = []
        for u in utts:
            words = [{"w": w.get("punctuated_word") or w["word"], "s": int(round(w["start"] * 1000)), "e": int(round(w["end"] * 1000))} for w in u.get("words", [])]
            out.append({"s": int(round(u["start"] * 1000)), "e": int(round(u["end"] * 1000)), "text": u.get("transcript", "").strip(), "words": words})
        return out or None
    except Exception:
        return None
    finally:
        tmp_mp3.unlink(missing_ok=True)


def _transcribe_gemini_native(
    audio_path: Path,
    language: str | None = "ko",
    mode: str = "speech",
    model: str = "google/gemini-4-neon",
) -> list[dict] | None:
    """SOTA Native-Audio phrase & lyric transcription via Gemini 4 Neon (understands Korean memes & K-pop singing!)."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        return None
    b64 = _encode_audio_mp3_b64(audio_path, max_seconds=35.0)
    kind_desc = (
        "a sung song excerpt (extract EVERY distinct sung lyric phrase/hook with exact start_ms and end_ms; do NOT hallucinate)"
        if mode == "song"
        else "a short human speech / meme video clip (extract EVERY spoken catchphrase/sentence verbatim with exact start_ms and end_ms)"
    )
    prompt = (
        f"Listen carefully to this audio ({kind_desc}, primary language hint: {language or 'Korean/English'}).\n"
        "Return ONLY a JSON array of phrase objects in chronological order:\n"
        "[{\"s\": <start_ms int>, \"e\": <end_ms int>, \"text\": \"<exact verbatim phrase>\", \"delivery\": \"sung|shout|speech|whisper\"}]\n"
        "CRITICAL RULES:\n"
        "- Measure exact milliseconds carefully from 0ms.\n"
        "- Keep each iconic catchphrase or sung chorus hook as ONE complete phrase (do not split a 1-second hook in half, and do not merge separate lines separated by pauses >= 250ms).\n"
        "- Transcribe Korean slang/memes accurately (e.g. '줴줴이야', 'L을 가져가', '아뇨아뇨아뇨', 'T1', '체포하겠어', '엄').\n"
        "- Return ONLY the raw JSON array, no markdown commentary."
    )
    try:
        r = requests.post(
            OPENROUTER_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "input_audio", "input_audio": {"data": b64, "format": "mp3"}},
                    ],
                }],
                "reasoning": {"effort": "low"},
                "temperature": 0.1,
                "max_tokens": 1800,
            },
            timeout=60,
        )
        if r.status_code != 200:
            return None
        raw = r.json()["choices"][0]["message"].get("content") or ""
        m = re.search(r"\[.*\]", raw, re.DOTALL)
        if not m:
            return None
        arr = json.loads(m.group(0))
        out = []
        for item in arr:
            if not isinstance(item, dict):
                continue
            s_ms = max(0, int(item.get("s", 0)))
            e_ms = max(s_ms + 120, int(item.get("e", s_ms + 400)))
            txt = str(item.get("text", "")).strip()
            if txt:
                out.append({"s": s_ms, "e": e_ms, "text": txt, "delivery": item.get("delivery", "speech"), "words": []})
        return out or None
    except Exception:
        return None


def transcribe_audio_cloud(
    audio_path: Path,
    language: str | None = "ko",
    mode: str = "speech",
) -> list[dict]:
    """Commercial-API-only transcription (ZERO local Whisper!)."""
    if mode == "song":
        # Gemini 4 Neon native audio excels at sung K-pop/pop lyrics over music
        res = _transcribe_gemini_native(audio_path, language=language, mode="song")
        if res:
            return res
    for fn in (_transcribe_groq, _transcribe_deepgram):
        res = fn(audio_path, language)
        if res:
            return res
    res = _transcribe_gemini_native(audio_path, language=language, mode=mode)
    return res or []


# ==============================================================================
# 2. COMMERCIAL STEM SEPARATION API (ZERO LOCAL DEMUCS / PYTORCH!)
# ==============================================================================
def _separate_via_modal_endpoint(sliced_wav: Path, vocals_out: Path, backing_out: Path) -> bool:
    """Call user-configured Serverless Modal endpoint (Meta Stem Fission v1-Small / BS-RoFormer-1297, ~$0.004/song)."""
    url = os.environ.get("H2I_STEM_API_URL")
    if not url:
        return False
    headers = {}
    if os.environ.get("H2I_STEM_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['H2I_STEM_API_KEY']}"
    try:
        with sliced_wav.open("rb") as f:
            r = requests.post(url, headers=headers, files={"audio": (sliced_wav.name, f, "audio/wav")}, timeout=120)
        if r.status_code != 200:
            return False
        js = r.json()
        for key, dst in (("vocals_b64", vocals_out), ("instrumental_b64", backing_out)):
            if key in js:
                dst.write_bytes(base64.b64decode(js[key]))
            elif key.replace("_b64", "_url") in js:
                dst.write_bytes(requests.get(js[key.replace("_b64", "_url")], timeout=60).content)
        return vocals_out.exists() and backing_out.exists()
    except Exception:
        return False


def _separate_via_lalal_api(sliced_wav: Path, vocals_out: Path, backing_out: Path) -> bool:
    """Commercial LALAL.AI Public API v1 stem splitter (`LALAL_API_KEY`)."""
    key = os.environ.get("LALAL_API_KEY")
    if not key:
        return False
    try:
        up = requests.post(
            "https://www.lalal.ai/api/upload/",
            headers={"Authorization": f"license {key}", "Content-Disposition": f'attachment; filename="{sliced_wav.name}"'},
            data=sliced_wav.read_bytes(),
            timeout=60,
        )
        if up.status_code != 200 or up.json().get("status") != "success":
            return False
        file_id = up.json()["id"]
        sp = requests.post(
            "https://www.lalal.ai/api/split/",
            headers={"Authorization": f"license {key}"},
            data={"params": json.dumps([{"id": file_id, "stem": "vocals"}])},
            timeout=30,
        )
        if sp.status_code != 200:
            return False
        for _ in range(45):
            time.sleep(2.0)
            chk = requests.post(
                "https://www.lalal.ai/api/check/",
                headers={"Authorization": f"license {key}"},
                data={"id": file_id},
                timeout=20,
            ).json()
            entry = chk.get("result", {}).get(file_id, {})
            if entry.get("status") == "success" and entry.get("split"):
                voc_url = entry["split"]["stem_track"]
                bk_url = entry["split"]["back_track"]
                vocals_out.write_bytes(requests.get(voc_url, timeout=60).content)
                backing_out.write_bytes(requests.get(bk_url, timeout=60).content)
                return True
            if entry.get("status") == "error":
                return False
        return False
    except Exception:
        return False


def _separate_via_ffmpeg_mid_side(sliced_wav: Path, vocals_out: Path, backing_out: Path) -> tuple[Path, Path]:
    """Zero-ML deterministic stereo Mid-Side fallback when no commercial stem API key is set.

    Extracts center vocal band (Mid: L+R bandpass 180Hz-5.5kHz) for `vocals_out` and
    stereo-cancelled instrumental (Side: L-R + preserved sub-bass <180Hz) for `backing_out`.
    """
    # Center-vocal approximation (Mid channel focused on vocal band)
    subprocess.run([
        "ffmpeg", "-threads", "2", "-y", "-i", str(sliced_wav),
        "-af", "pan=mono|c0=0.5*c0+0.5*c1,highpass=f=180,lowpass=f=5500",
        "-ar", "44100", "-ac", "2", str(vocals_out),
    ], check=True, capture_output=True)
    # Vocal-reduced backing approximation (Side channel + preserved center sub-bass <170Hz!)
    subprocess.run([
        "ffmpeg", "-threads", "2", "-y", "-i", str(sliced_wav),
        "-filter_complex",
        "[0:a]asplit=2[a1][a2];"
        "[a1]pan=stereo|c0=0.85*c0-0.85*c1|c1=0.85*c1-0.85*c0,highpass=f=170[side];"
        "[a2]lowpass=f=170[sub];"
        "[side][sub]amix=inputs=2:normalize=0,alimiter=limit=0.95[out]",
        "-map", "[out]", "-ar", "44100", "-ac", "2", str(backing_out),
    ], check=True, capture_output=True)
    return vocals_out, backing_out


def separate_stems_cloud(
    song_path: Path,
    out_dir: Path,
    start_s: float = 0.0,
    duration_s: float | None = None,
) -> tuple[Path, Path, str]:
    """Commercial-API-first stem separation (ZERO local Demucs/PyTorch!). Returns (vocals_wav, backing_wav, provider)."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    vocals_out = out_dir / "guide_vocals.wav"
    backing_out = out_dir / "guide_backing.wav"
    if vocals_out.exists() and backing_out.exists():
        return vocals_out, backing_out, "cached"

    sliced = out_dir / "_song_slice.wav"
    cmd = ["ffmpeg", "-threads", "2", "-y"]
    if start_s > 0:
        cmd.extend(["-ss", f"{start_s:.3f}"])
    cmd.extend(["-i", str(song_path.resolve())])
    if duration_s is not None:
        cmd.extend(["-t", f"{duration_s:.3f}"])
    cmd.extend(["-ar", "44100", "-ac", "2", str(sliced)])
    subprocess.run(cmd, check=True, capture_output=True)

    try:
        if _separate_via_modal_endpoint(sliced, vocals_out, backing_out):
            return vocals_out, backing_out, "modal:bs-roformer/stem-fission"
        if _separate_via_lalal_api(sliced, vocals_out, backing_out):
            return vocals_out, backing_out, "lalal.ai:v1"
        _separate_via_ffmpeg_mid_side(sliced, vocals_out, backing_out)
        return vocals_out, backing_out, "ffmpeg:stereo-mid-side"
    finally:
        sliced.unlink(missing_ok=True)


# ==============================================================================
# 3. CREATIVE EDITING DIRECTOR (omp-routed, e.g. myproxy/devin/claude-opus-5-5)
# ==============================================================================
def call_sota_director_json(prompt: str, max_tokens: int = 2000) -> dict[str, Any] | None:
    """Text-only creative director call on the user's omp default model."""
    return call_llm_json(prompt, role="director", max_tokens=max_tokens)

def refine_edl_with_opus(
    edl_events: list[dict[str, Any]],
    backing_gain_db: float,
    bpm: float,
    key_label: str,
    dsp_summary: dict[str, Any],
    critic_verdict: str,
    timestamped_issues: list[str],
) -> list[dict[str, Any]]:
    """Claude Opus 5.6 Closed-Loop Surgical Refiner: converts Gemini 4 Neon audio critique + DSP into exact EDL patches."""
    prompt = (
        "You are an elite viral music-video remix audio engineer (JFF / 제프프 caliber).\n"
        "Our native-audio listener (Gemini 4 Neon) just audited the latest render. Produce SURGICAL EDL patches to fix EVERY issue.\n"
        f"Track: BPM={bpm}, Key={key_label}, current backing_gain_db={backing_gain_db}\n"
        f"DSP Telemetry: {json.dumps(dsp_summary, ensure_ascii=False)}\n"
        f"Audio Critic Verdict: {critic_verdict}\n"
        f"Timestamped Issues:\n{json.dumps(timestamped_issues, ensure_ascii=False)}\n"
        f"Current Lead EDL Events:\n{json.dumps(edl_events[:24], ensure_ascii=False)}\n"
        "SURGICAL ENGINEERING RULES:\n"
        "- If a clip sounds unnatural/metallic/over-shifted -> set pitch_mode='none' or clamp pitch_shift_st within [-2.0, +2.0] and pitch_mode='preserve_contour'.\n"
        "- If a clip is too quiet or buried -> raise gain_db (+1.5 to +3.5 dB, max 4.5 dB) or lower backing_gain_db.\n"
        "- If a clip is ahead/behind the beat -> shift timeline_start_ms & timeline_end_ms together by +/-30..140ms (keep duration >= clip_end_ms - clip_start_ms so ZERO words are truncated!).\n"
        "- If a clip cuts off abruptly -> extend timeline_end_ms (without overlapping the next event's timeline_start_ms).\n"
        "- Return ONLY valid JSON: {\"patches\": [{\"op\": \"update_event\", \"event_id\": \"...\", \"fields\": {...}}, {\"op\": \"set_backing\", \"gain_db\": -2.0}]}"
    )
    js = call_sota_director_json(prompt, max_tokens=1800)
    if not js or not isinstance(js.get("patches"), list):
        return []
    return [p for p in js["patches"] if isinstance(p, dict)]


def align_clean_instrumental_with_song(
    original_song_wav: Path,
    instrumental_path: Path,
    out_aligned_mr: Path,
    search_start_s: float = 0.0,
    search_radius_s: float = 4.0,
    sr: int = 44100,
) -> tuple[Path, float]:
    """Zero-ML studio MR sync: locate `original_song_wav` (a slice starting at `search_start_s`) inside a clean instrumental.

    Uses low-passed bass waveform cross-correlation (bass is identical in the original master and its MR) within
    ±`search_radius_s` of `search_start_s`. A wide window or onset envelopes lock onto a repeated bar instead.
    Returns (aligned_mr_wav_path, detected_offset_seconds).
    """
    import numpy as np
    import soundfile as sf
    from scipy.signal import butter, correlate, sosfilt

    tmp_inst = out_aligned_mr.with_suffix(".full_inst.wav")
    subprocess.run(
        ["ffmpeg", "-threads", "2", "-y", "-i", str(instrumental_path.resolve()), "-ar", str(sr), "-ac", "2", str(tmp_inst)],
        check=True, capture_output=True,
    )
    try:
        y_o, _ = sf.read(str(original_song_wav), dtype="float32", always_2d=True)
        y_i, _ = sf.read(str(tmp_inst), dtype="float32", always_2d=True)
        sos_lp = butter(4, 200.0, btype="lowpass", fs=sr, output="sos")
        dec = 4
        bo = sosfilt(sos_lp, y_o.mean(axis=1))[::dec]
        w0 = max(0, int((search_start_s - search_radius_s) * sr))
        w1 = min(len(y_i), int((search_start_s + search_radius_s) * sr) + len(y_o))
        bi = sosfilt(sos_lp, y_i[w0:w1].mean(axis=1))[::dec]
        if len(bi) >= len(bo):
            coarse = w0 + int(np.argmax(correlate(bi, bo, mode="valid", method="fft"))) * dec
            # Refine to the exact sample within ±dec on the full-rate bass
            bo_full = sosfilt(sos_lp, y_o.mean(axis=1))
            f0_ = max(0, coarse - dec)
            bi_full = sosfilt(sos_lp, y_i[f0_ : coarse + dec + len(y_o)].mean(axis=1))
            fine_s = f0_ + int(np.argmax(correlate(bi_full, bo_full, mode="valid", method="fft"))) if len(bi_full) >= len(bo_full) else coarse
        else:
            fine_s = int(search_start_s * sr)

        aligned = np.zeros_like(y_o)
        avail = min(len(y_o), max(0, len(y_i) - fine_s))
        if avail > 0:
            aligned[:avail] = y_i[fine_s : fine_s + avail]
        sf.write(str(out_aligned_mr), aligned, sr, subtype="PCM_16")
        return out_aligned_mr, round(fine_s / float(sr), 3)
    finally:
        tmp_inst.unlink(missing_ok=True)


def estimate_vocals_from_instrumental(original_song_wav: Path, aligned_mr_wav: Path, out_vocals_wav: Path) -> Path:
    """Zero-ML vocal estimate: spectral mask removing the sample-aligned MR from the original mix.

    Not release-quality isolation, but sufficient for melody F0 per lyric slot (the full mix's F0 is dominated by
    bass/synths). Per-frequency MR gain is matched by median magnitude to absorb mastering differences.
    """
    import librosa
    import numpy as np
    import soundfile as sf

    y_o, sr = sf.read(str(original_song_wav), dtype="float32", always_2d=True)
    y_m, _ = sf.read(str(aligned_mr_wav), dtype="float32", always_2d=True)
    n = min(len(y_o), len(y_m))
    mix = y_o[:n].mean(axis=1)
    X = librosa.stft(mix, n_fft=2048, hop_length=512)
    A = np.abs(X)
    B = np.abs(librosa.stft(y_m[:n].mean(axis=1), n_fft=2048, hop_length=512))
    g = np.clip(np.median(A, axis=1, keepdims=True) / (np.median(B, axis=1, keepdims=True) + 1e-9), 0.3, 3.0)
    mask = np.clip((A - g * B) / (A + 1e-9), 0.0, 1.0)
    vocals = librosa.istft(X * mask, hop_length=512, length=n)
    sf.write(str(out_vocals_wav), vocals.astype(np.float32), sr, subtype="PCM_16")
    return out_vocals_wav
