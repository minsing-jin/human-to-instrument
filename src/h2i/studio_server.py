"""Lightweight (<40 MB RAM) Web Alignment Studio server wired directly to the real h2i engine.

Features:
  - Auto-discovers existing rendered h2i projects (e.g. tmp/gokseong_hybrid, tmp/dec2026_final/ronaldo_jenny)
  - Video Embed (YouTube/Shorts URL or local file upload) + Optional Music Embed -> Auto-Align & Build
  - Live EDL timeline inspection + surgical event patching (drag timing, pitch shift, gain, flip, delete)
  - Strictly serialized (single-lock, low-priority) re-render & DSP verification so RAM never spikes
  - HTTP Byte-Range video streaming for smooth <video> scrubbing
"""

from __future__ import annotations

import gc
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from h2i.arrange import apply_edl_patches, save_edl
from h2i.schema import EDL
from h2i.verify import render_and_verify_loop

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDIO_HTML = REPO_ROOT / "studio" / "index.html"

# Strict single-render lock: prevents concurrent FFmpeg/audio jobs and protects host RAM
_RENDER_LOCK = threading.Lock()
_JOB_STATE: dict[str, dict] = {}


def _safe_id(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]", "_", raw)[:48] or f"proj_{int(time.time())}"


def _discover_projects(workspace: Path) -> dict[str, dict]:
    """Find all h2i projects across workspace and showcase directories under tmp/."""
    found: dict[str, dict] = {}
    search_roots = [REPO_ROOT / "tmp", workspace]
    seen_dirs: set[Path] = set()
    for sr in search_roots:
        if not sr.exists():
            continue
        for edl_file in sorted(sr.rglob("*.h2i.json")):
            pdir = edl_file.parent.resolve()
            if pdir in seen_dirs or "_passes" in pdir.parts or "_p1" in pdir.parts or "passes" in pdir.parts:
                continue
            seen_dirs.add(pdir)
            mp4s = sorted(pdir.glob("*.mp4"))
            if not mp4s:
                continue
            pid = _safe_id(pdir.name)
            # Disambiguate if duplicate folder name
            if pid in found:
                pid = _safe_id(f"{pdir.parent.name}_{pdir.name}")
            found[pid] = {
                "id": pid,
                "name": pdir.name.replace("_", " "),
                "dir": pdir,
                "edl_path": edl_file.resolve(),
                "mp4_path": mp4s[0].resolve(),
                "storyboard_path": (pdir / "diag_storyboard.png").resolve() if (pdir / "diag_storyboard.png").exists() else None,
                "audio_diag_path": (pdir / "diag_audio.png").resolve() if (pdir / "diag_audio.png").exists() else None,
            }
    return found


def _rel_media_url(path: Path | None) -> str | None:
    if path is None or not path.exists():
        return None
    try:
        rel = path.resolve().relative_to(REPO_ROOT.resolve())
        return f"/media/{rel.as_posix()}?t={int(path.stat().st_mtime)}"
    except ValueError:
        return None


def _project_payload(meta: dict) -> dict:
    edl = EDL.model_validate_json(meta["edl_path"].read_text(encoding="utf-8"))
    return {
        "id": meta["id"],
        "name": meta["name"],
        "video_url": _rel_media_url(meta["mp4_path"]),
        "storyboard_url": _rel_media_url(meta["storyboard_path"]),
        "audio_diag_url": _rel_media_url(meta["audio_diag_path"]),
        "edl": json.loads(edl.model_dump_json()),
        "job": _JOB_STATE.get(meta["id"]),
    }


def _download_url_low_prio(url: str, out_path: Path, audio_only: bool = False) -> Path:
    yt_dlp = Path(sys.executable).parent / "yt-dlp"
    bin_cmd = str(yt_dlp) if yt_dlp.exists() else (shutil.which("yt-dlp") or "yt-dlp")
    if audio_only:
        cmd = [
            "nice", "-n", "19", bin_cmd,
            "-f", "bestaudio[ext=m4a]/bestaudio",
            "-o", str(out_path.with_suffix(".%(ext)s")),
            url,
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        matches = sorted(out_path.parent.glob(f"{out_path.stem}.*"))
        if not matches:
            raise FileNotFoundError(f"yt-dlp produced no audio file for {url}")
        wav = out_path.with_suffix(".wav")
        subprocess.run(
            ["nice", "-n", "19", "ffmpeg", "-threads", "1", "-y", "-i", str(matches[0]), "-t", "20", "-ar", "44100", "-ac", "2", str(wav)],
            check=True, capture_output=True,
        )
        return wav
    cmd = [
        "nice", "-n", "19", bin_cmd,
        "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best",
        "--merge-output-format", "mp4",
        "-o", str(out_path),
        url,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_path


def _make_handler(workspace: Path):
    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            pass  # Keep server output clean

        def _send_json(self, obj: dict, status: int = 200) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _serve_file_range(self, file_path: Path) -> None:
            if not file_path.exists() or not file_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            size = file_path.stat().st_size
            ctype, _ = mimetypes.guess_type(str(file_path))
            ctype = ctype or "application/octet-stream"
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                spec = rng.replace("bytes=", "").split(",")[0]
                parts = spec.split("-")
                start = int(parts[0]) if parts[0] else 0
                end = int(parts[1]) if len(parts) > 1 and parts[1] else size - 1
                start = max(0, min(start, size - 1))
                end = max(start, min(end, size - 1))
                length = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(length))
                self.end_headers()
                with file_path.open("rb") as f:
                    f.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = f.read(min(65536, rem))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        rem -= len(chunk)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with file_path.open("rb") as f:
                shutil.copyfileobj(f, self.wfile)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path in ("/", "/index.html"):
                if not STUDIO_HTML.exists():
                    self.send_error(HTTPStatus.NOT_FOUND, "studio/index.html missing")
                    return
                data = STUDIO_HTML.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/health":
                self._send_json({"ok": True, "busy": _RENDER_LOCK.locked()})
                return

            if path == "/api/projects":
                projs = _discover_projects(workspace)
                items = []
                for pid, meta in projs.items():
                    try:
                        edl = EDL.model_validate_json(meta["edl_path"].read_text(encoding="utf-8"))
                        items.append({
                            "id": pid,
                            "name": meta["name"],
                            "bpm": edl.bpm,
                            "key": edl.key,
                            "duration_ms": edl.duration_ms,
                            "tracks": len(edl.tracks),
                            "events": sum(len(t.events) for t in edl.tracks),
                            "video_url": _rel_media_url(meta["mp4_path"]),
                        })
                    except Exception:
                        continue
                self._send_json({"projects": items, "busy": _RENDER_LOCK.locked()})
                return

            if path.startswith("/api/project/"):
                pid = path.split("/api/project/", 1)[1].strip("/")
                projs = _discover_projects(workspace)
                if pid not in projs:
                    self._send_json({"error": f"Unknown project: {pid}"}, status=404)
                    return
                self._send_json(_project_payload(projs[pid]))
                return

            if path.startswith("/media/"):
                rel = path.split("/media/", 1)[1]
                target = (REPO_ROOT / rel).resolve()
                try:
                    target.relative_to(REPO_ROOT.resolve())
                except ValueError:
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                self._serve_file_range(target)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path.startswith("/api/project/") and path.endswith("/patch"):
                pid = path[len("/api/project/") : -len("/patch")].strip("/")
                projs = _discover_projects(workspace)
                if pid not in projs:
                    self._send_json({"error": f"Unknown project: {pid}"}, status=404)
                    return
                body = self._read_json_body()
                patches = body.get("patches", [])
                if not isinstance(patches, list):
                    self._send_json({"error": "patches must be a list"}, status=400)
                    return
                meta = projs[pid]
                edl = EDL.model_validate_json(meta["edl_path"].read_text(encoding="utf-8"))
                updated = apply_edl_patches(edl, patches)
                save_edl(updated, meta["edl_path"])
                self._send_json({"ok": True, "applied": len(patches), "project": _project_payload(meta)})
                return

            if path.startswith("/api/project/") and path.endswith("/render"):
                pid = path[len("/api/project/") : -len("/render")].strip("/")
                projs = _discover_projects(workspace)
                if pid not in projs:
                    self._send_json({"error": f"Unknown project: {pid}"}, status=404)
                    return
                if not _RENDER_LOCK.acquire(blocking=False):
                    self._send_json({"error": "Another serial render is already running (low-RAM protection). Wait a few seconds."}, status=409)
                    return
                try:
                    meta = projs[pid]
                    _JOB_STATE[pid] = {"status": "rendering", "started_at": time.time()}
                    edl = EDL.model_validate_json(meta["edl_path"].read_text(encoding="utf-8"))
                    work_dir = meta["dir"] / "_studio_pass"
                    final_edl, rep, _ = render_and_verify_loop(
                        edl, meta["mp4_path"], work_dir=work_dir, max_passes=1, enable_audio_critic=False,
                    )
                    save_edl(final_edl, meta["edl_path"])
                    if rep.diag_storyboard_path and Path(rep.diag_storyboard_path).exists():
                        shutil.copy(rep.diag_storyboard_path, meta["dir"] / "diag_storyboard.png")
                        meta["storyboard_path"] = meta["dir"] / "diag_storyboard.png"
                    if rep.diag_audio_path and Path(rep.diag_audio_path).exists():
                        shutil.copy(rep.diag_audio_path, meta["dir"] / "diag_audio.png")
                        meta["audio_diag_path"] = meta["dir"] / "diag_audio.png"
                    shutil.rmtree(work_dir, ignore_errors=True)
                    gc.collect()
                    _JOB_STATE[pid] = {
                        "status": "done",
                        "beat_ms": rep.beat_median_err_ms,
                        "backing_beat_ms": rep.backing_beat_median_err_ms,
                        "pitch_cents": rep.pitch_median_err_cents,
                        "snr_db": rep.vocal_to_backing_snr_db,
                        "truncated_phrase_count": rep.truncated_phrase_count,
                        "passed": rep.passed,
                    }
                    self._send_json({"ok": True, "verification": _JOB_STATE[pid], "project": _project_payload(meta)})
                except Exception as exc:
                    _JOB_STATE[pid] = {"status": "error", "error": str(exc)}
                    self._send_json({"error": str(exc)}, status=500)
                finally:
                    _RENDER_LOCK.release()
                return

            if path == "/api/embed/build":
                if not _RENDER_LOCK.acquire(blocking=False):
                    self._send_json({"error": "Another serial build/render is running (low-RAM protection)."}, status=409)
                    return
                try:
                    from h2i.instrument import build_human_instrument_pipeline
                    body = self._read_json_body()
                    name = _safe_id(body.get("name") or f"remix_{int(time.time())}")
                    video_inputs = [v.strip() for v in body.get("video_inputs", []) if str(v).strip()]
                    music_input = (body.get("music_input") or "").strip() or None
                    style = body.get("style") or "gokseong_hybrid"
                    bpm = float(body.get("bpm") or 112.0)
                    keywords = [k.strip() for k in body.get("keywords", []) if str(k).strip()]
                    if not video_inputs:
                        self._send_json({"error": "Provide at least 1 video URL or local path"}, status=400)
                        return
                    pdir = (workspace / name).resolve()
                    src_dir = pdir / "inputs"
                    src_dir.mkdir(parents=True, exist_ok=True)

                    local_videos: list[Path] = []
                    for i, v in enumerate(video_inputs, start=1):
                        if v.startswith(("http://", "https://")):
                            local_videos.append(_download_url_low_prio(v, src_dir / f"vid_{i:02d}.mp4", audio_only=False))
                        else:
                            vp = Path(v).expanduser().resolve()
                            if not vp.exists():
                                raise FileNotFoundError(f"Video file not found: {v}")
                            local_videos.append(vp)

                    local_music: Path | None = None
                    if music_input:
                        if music_input.startswith(("http://", "https://")):
                            local_music = _download_url_low_prio(music_input, src_dir / "music", audio_only=True)
                        else:
                            mp = Path(music_input).expanduser().resolve()
                            if not mp.exists():
                                raise FileNotFoundError(f"Music file not found: {music_input}")
                            local_music = mp

                    _, _, edl = build_human_instrument_pipeline(
                        local_videos, local_music, pdir,
                        priority_keywords=keywords or None,
                        style=style, acappella_bpm=bpm,
                        isolate_vocals=False, enable_stt=False,  # Low-RAM fast build in Studio
                    )
                    mp4_path = pdir / f"{name}.mp4"
                    final_edl, rep, _ = render_and_verify_loop(
                        edl, mp4_path, work_dir=pdir / "_studio_pass", max_passes=1, enable_audio_critic=False,
                    )
                    edl_path = save_edl(final_edl, pdir / f"{name}.h2i.json")
                    if rep.diag_storyboard_path and Path(rep.diag_storyboard_path).exists():
                        shutil.copy(rep.diag_storyboard_path, pdir / "diag_storyboard.png")
                    if rep.diag_audio_path and Path(rep.diag_audio_path).exists():
                        shutil.copy(rep.diag_audio_path, pdir / "diag_audio.png")
                    shutil.rmtree(pdir / "_studio_pass", ignore_errors=True)
                    gc.collect()
                    meta = _discover_projects(workspace).get(name)
                    self._send_json({
                        "ok": True,
                        "project_id": name,
                        "project": _project_payload(meta) if meta else None,
                        "verification": {
                            "beat_ms": rep.beat_median_err_ms,
                            "pitch_cents": rep.pitch_median_err_cents,
                            "truncated_phrase_count": rep.truncated_phrase_count,
                            "passed": rep.passed,
                        },
                    })
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                finally:
                    _RENDER_LOCK.release()
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return StudioHandler


def serve_studio(host: str = "127.0.0.1", port: int = 8765, workspace: Path = Path("tmp/studio_work")) -> None:
    workspace = (REPO_ROOT / workspace).resolve() if not workspace.is_absolute() else workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((host, port), _make_handler(workspace))
    print(f"H2I Web Alignment Studio ready at http://{host}:{port} (workspace={workspace})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
