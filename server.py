#!/usr/bin/env python3
"""AI Music Studio - Multi-Engine Local Backend.

Extensible plugin registry (`engines/<id>/`) + zero-orphan process supervisor
for Apple Silicon Macs. Standard library only; listens on 127.0.0.1.

Main endpoints:
  GET  /                         -> Studio SPA
  GET  /api/health               -> Hardware telemetry, active engine, power & deps
  GET  /api/engines              -> Discovered AI engines, ON/OFF states, capabilities & UI schemas
  POST /api/engines/<id>/toggle  -> Power ON/OFF an engine (mutual exclusion on 24 GB RAM)
  POST /api/engines/register     -> Register a new custom CLI/HTTP engine plugin
  POST /api/generate             -> Queue a song on the active engine
  POST /api/cover                -> Queue a cover (if supported by active engine)
  POST /api/transcribe           -> Queue a transcription (audio -> ABC)
  POST /api/upload?name=x        -> Upload audio into inputs/
  GET  /api/jobs, /api/jobs/<id>, POST /api/jobs/<id>/cancel
  GET  /api/library              -> Unified library across all engines
  POST /api/library/<id>/mp3|wav|mp4|metadata|tweak|stems|reveal
  GET  /files/<relpath>          -> Serve audio/text from outputs/ and inputs/ (Range)
"""
from __future__ import annotations

import atexit
import json
import mimetypes
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from engines import EngineRegistry, EngineSupervisor, kill_process_group

HOME = Path.home()
STUDIO_DIR = Path(__file__).resolve().parent
CONFIG_PATH = STUDIO_DIR / "config.json"
FFMPEG_FULL = Path("/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg")

DEFAULTS = {
    "project": str(HOME / "Projects" / "mlx-Yue"),
    "port": 8787,
    "active_engine": "yue2",
    "max_active_engines": 1,
    "auto_start_service": False,
    "ace_flash_bits": 4,
    "ace_flash_models": str(HOME / "local-ai" / "models" / "acemusic"),
    "vae_core_frames": 128,
    "precision": "8bit",
    "memory_budget_gib": 16,
    "transcription_model": "models/transcription/sheetsage2",
    "transcription_base_model": "models/transcription/mert2-fullsong",
    "console_visible": True,
}

STATE_LOCK = threading.Lock()
JOBS: dict = {}
JOB_ORDER: list = []
JOB_QUEUE: "queue.Queue[str]" = queue.Queue()
CURRENT_JOB = None


# ---------------------------------------------------------------- config

def load_config() -> dict:
    cfg = dict(DEFAULTS)
    if CONFIG_PATH.is_file():
        try:
            cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        except Exception:
            pass
    return cfg


def save_config(cfg: dict) -> dict:
    merged = dict(DEFAULTS)
    merged.update({k: v for k, v in cfg.items() if k in DEFAULTS})
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    return merged


# ---------------------------------------------------------------- helpers

def project_dir(cfg: dict) -> Path:
    return Path(cfg["project"]).expanduser().resolve()


def venv_bin(project: Path, name: str) -> Path:
    return project / ".venv" / "bin" / name


def slug(text: str, fallback: str = "song") -> str:
    base = re.sub(r"[^a-zA-Z0-9\-]+", "-", (text or "").strip().lower()).strip("-")
    base = re.sub(r"-{2,}", "-", base)[:42].strip("-")
    return base or fallback


def unique_id(project: Path, base: str) -> str:
    candidate, n = base, 2
    while (project / "outputs" / candidate).exists() or (project / "requests" / f"{candidate}.json").exists():
        candidate = f"{base}-{n}"
        n += 1
    return candidate


def inside(root: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(root.resolve())
        return True
    except Exception:
        return False


def ac_status() -> dict:
    try:
        out = subprocess.run(["pmset", "-g", "ps"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return {"ac": None, "detail": "pmset unavailable"}
    ac = "AC Power" in out
    return {"ac": ac, "detail": out.strip().splitlines()[0] if out.strip() else ""}


def guard_patch_status(project: Path) -> str:
    path = project / "src" / "lyra" / "measure.py"
    if not path.is_file():
        return "unknown"
    text = path.read_text(encoding="utf-8", errors="ignore")
    if "transient_pressure_warnings" in text:
        m = re.search(r'YUE2_MIN_AVAILABLE_GIB", "([0-9.]+)"', text)
        return f"patched-{m.group(1)}gib" if m else "patched"
    return "stock"


# A double-clicked .app inherits launchd's minimal PATH (/usr/bin:/bin:/usr/sbin:/sbin),
# so Homebrew tools are invisible to the backend and to everything it spawns. The
# transcriber decodes audio with a bare "ffmpeg" (lyra/transcription/pipeline.py), which
# raised FileNotFoundError when the app was opened from the Finder. Jobs get this merged
# PATH instead of whatever the GUI handed us.
TOOL_DIRS = ("/opt/homebrew/bin", "/opt/homebrew/opt/ffmpeg-full/bin", "/usr/local/bin",
             "/opt/homebrew/sbin", "/usr/local/sbin")


def tool_path(project=None) -> str:
    parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    extra: list = list(TOOL_DIRS)
    if project is not None:
        extra.insert(0, str(Path(project) / ".venv" / "bin"))
    for directory in extra:
        if directory not in parts and Path(directory).is_dir():
            parts.append(directory)
    return os.pathsep.join(parts)


def find_ffmpeg() -> str:
    """Absolute ffmpeg path, resolved past the minimal PATH of a GUI launch."""
    for candidate in [FFMPEG_FULL] + [Path(d) / "ffmpeg" for d in TOOL_DIRS]:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which("ffmpeg", path=tool_path()) or ""


def require_ffmpeg() -> None:
    if not find_ffmpeg():
        raise ValueError("ffmpeg not found; transcription and covers decode the audio with it "
                         "(install it with: brew install ffmpeg)")


def ffmpeg_binary() -> str:
    return find_ffmpeg() or "ffmpeg"


# ---------------------------------------------------------------- jobs

def new_job(
    kind: str,
    request: dict,
    output_name: str,
    cmd: list | None,
    project: Path,
    engine_id: str = "yue2",
    cwd: str | None = None,
    env_overrides: dict | None = None,
    runner=None,
) -> dict:
    job = {
        "id": uuid.uuid4().hex[:12],
        "kind": kind,
        "engine": engine_id,
        "engine_name": request.get("engine_name") or engine_id,
        "request": request,
        "output_name": output_name,
        "cmd": cmd,
        "cwd": cwd or str(project),
        "env_overrides": env_overrides or {},
        "runner": runner,
        "project": str(project),
        "state": "queued",
        "phase": "queued",
        "progress": 0.0,
        "log": [],
        "started": None,
        "ended": None,
        "seconds": None,
        "error": None,
        "result": None,
        "proc": None,
    }
    with STATE_LOCK:
        JOBS[job["id"]] = job
        JOB_ORDER.append(job["id"])
    JOB_QUEUE.put(job["id"])
    return job


PROGRESS_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s+steps?\s*\((\d+)%\)")


def advance(job: dict, line: str) -> None:
    adapter = REGISTRY.get(job.get("engine") or "yue2") if "REGISTRY" in globals() else None
    if adapter is not None and adapter.advance_progress(job, line):
        return
    low = line.lower()
    m = PROGRESS_RE.search(line)
    if m:
        done, total, pct = int(m.group(1)), int(m.group(2)), int(m.group(3))
        job["phase"] = "synthesizing audio"
        job["progress"] = max(job["progress"], 0.38 + 0.57 * (pct / 100.0))
        job["steps"] = [done, total]
        return
    if "planning" in low or "abc" in low and "plan" in low:
        job["phase"] = "planning the score"
        job["progress"] = max(job["progress"], 0.06)
    elif "semantic" in low:
        job["phase"] = "generating tokens (AR)"
        job["progress"] = max(job["progress"], 0.16)
    elif "synthes" in low or "acoustic" in low or "flow" in low or "nar" in low:
        job["phase"] = "synthesizing audio"
        job["progress"] = max(job["progress"], 0.38)
    elif "vae" in low or "decod" in low:
        job["phase"] = "decoding audio (VAE)"
        job["progress"] = max(job["progress"], 0.95)
    elif "transcri" in low or "sheetsage" in low:
        job["phase"] = "transcribing"
        job["progress"] = max(job["progress"], 0.3)


def _finalize_job_artifacts(project: Path, job: dict) -> None:
    pending_meta = project / "requests" / f"{job['output_name']}.meta.json"
    artifact = artifact_dir(project / "outputs" / job["output_name"])
    # Ensure request.json exists inside artifact folder so Unified Library knows engine + style + lyrics
    art_req = artifact / "request.json"
    src_req = project / "requests" / f"{job['output_name']}.json"
    if artifact.is_dir() and not art_req.is_file() and src_req.is_file():
        try:
            shutil.copy2(src_req, art_req)
        except Exception:
            pass
    elif artifact.is_dir() and art_req.is_file() and src_req.is_file():
        # Merge engine / engine_name fields into mlx-Yue's written request.json if mlx-Yue overwrote it
        try:
            cur_rq = json.loads(art_req.read_text(encoding="utf-8"))
            orig_rq = json.loads(src_req.read_text(encoding="utf-8"))
            changed = False
            for k in ("engine", "engine_name", "engine_params"):
                if k in orig_rq and k not in cur_rq:
                    cur_rq[k] = orig_rq[k]
                    changed = True
            if changed:
                art_req.write_text(json.dumps(cur_rq, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass
    if pending_meta.is_file():
        try:
            saved = save_song_meta(artifact, json.loads(pending_meta.read_text(encoding="utf-8")))
            if saved:
                apply_flac_metadata(artifact, saved)
            pending_meta.unlink()
        except Exception:
            pass
    job["result"] = read_result(project, job["output_name"])
    if job["result"].get("audio"):
        job["result"]["mp3_url"] = ensure_mp3(project, job["output_name"])


def run_job(job: dict) -> None:
    global CURRENT_JOB
    project = Path(job["project"])
    job["state"] = "running"
    job["started"] = time.time()
    CURRENT_JOB = job["id"]
    try:
        custom_runner = job.get("runner")
        if callable(custom_runner):
            custom_runner(job)
            job["seconds"] = round(time.time() - job["started"], 1)
            if job["state"] != "cancelled":
                job["state"] = "done"
                job["phase"] = "done"
                job["progress"] = 1.0
                _finalize_job_artifacts(project, job)
            return

        env = dict(os.environ)
        env["PATH"] = tool_path(project)
        env["PYTHONUNBUFFERED"] = "1"
        for k, v in (job.get("env_overrides") or {}).items():
            env[str(k)] = str(v)

        proc = subprocess.Popen(
            job["cmd"],
            cwd=str(job.get("cwd") or project),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
            start_new_session=True,
        )
        job["proc"] = proc
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\n")
            if not line:
                continue
            job["log"].append(line)
            if len(job["log"]) > 600:
                del job["log"][:200]
            advance(job, line)
        code = proc.wait()
        job["seconds"] = round(time.time() - job["started"], 1)
        if job["state"] == "cancelled":
            job["phase"] = "cancelled"
        elif code == 0:
            job["state"] = "done"
            job["phase"] = "done"
            job["progress"] = 1.0
            _finalize_job_artifacts(project, job)
        else:
            job["state"] = "failed"
            job["error"] = f"process exited with code {code}"
            tail = [l for l in job["log"] if "Error" in l or "error" in l][-3:]
            if tail:
                job["error"] += ": " + " | ".join(t.strip()[:200] for t in tail)
    except Exception as exc:  # pragma: no cover
        if job["state"] != "cancelled":
            job["state"] = "failed"
            job["error"] = f"{type(exc).__name__}: {exc}"
        job["seconds"] = round(time.time() - (job["started"] or time.time()), 1)
    finally:
        job["proc"] = None
        job["ended"] = time.time()
        CURRENT_JOB = None
        if job["state"] == "cancelled":
            job["phase"] = "cancelled"


def artifact_dir(folder: Path) -> Path:
    """Covers keep the song in <output>/song/; direct generations in <output>/."""
    if (folder / "audio.flac").is_file():
        return folder
    nested = folder / "song"
    if (nested / "audio.flac").is_file():
        return nested
    return folder


def read_result(project: Path, name: str) -> dict:
    out = project / "outputs" / name
    artifact = artifact_dir(out)
    result = {"name": name}
    rj = artifact / "result.json"
    if rj.is_file():
        try:
            data = json.loads(rj.read_text(encoding="utf-8"))
            result["status"] = data.get("status")
            result["audio_seconds"] = data.get("audio_seconds")
            result["truncated"] = data.get("truncated")
        except Exception:
            pass
    audio = artifact / "audio.flac"
    if audio.is_file():
        rel = audio.relative_to(project).as_posix()
        result["audio"] = str(audio)
        result["audio_url"] = "/files/" + rel
        result["bytes"] = audio.stat().st_size
    abc = artifact / "score.abc"
    if abc.is_file():
        result["abc"] = str(abc)
        result["abc_url"] = "/files/" + abc.relative_to(project).as_posix()
    return result


META_KEYS = ("title", "artist", "lyricist", "composer", "album", "genre", "year", "notes")


def load_song_meta(artifact: Path) -> dict:
    meta_file = artifact / "metadata.json"
    if not meta_file.is_file():
        return {}
    try:
        raw = json.loads(meta_file.read_text(encoding="utf-8"))
        return {k: str(raw.get(k) or "").strip() for k in META_KEYS if str(raw.get(k) or "").strip()}
    except Exception:
        return {}


def load_song_rating(artifact: Path) -> int:
    meta_file = artifact / "metadata.json"
    if not meta_file.is_file():
        return 0
    try:
        raw = json.loads(meta_file.read_text(encoding="utf-8"))
        if "rating" in raw:
            return max(0, min(5, int(raw["rating"])))
        return 1 if raw.get("starred") else 0
    except Exception:
        return 0


def set_song_rating(artifact: Path, value=None) -> int:
    meta_file = artifact / "metadata.json"
    raw = {}
    if meta_file.is_file():
        try:
            raw = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            raw = {}
    cur = load_song_rating(artifact)
    if value is None:
        new_val = 0 if cur > 0 else 1
    else:
        v = max(0, min(5, int(value)))
        new_val = 0 if v == cur else v
    if new_val > 0:
        raw["rating"] = new_val
        raw["starred"] = True
    else:
        raw.pop("rating", None)
        raw.pop("starred", None)
    meta_file.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return new_val


def save_song_meta(artifact: Path, payload: dict) -> dict:
    clean = {}
    for k in META_KEYS:
        limit = 2000 if k == "notes" else 200
        v = str(payload.get(k) or "").strip()[:limit]
        if v:
            clean[k] = v
    rating = load_song_rating(artifact)
    if rating > 0:
        clean["rating"] = rating
        clean["starred"] = True
    meta_file = artifact / "metadata.json"
    meta_file.write_text(json.dumps(clean, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {k: v for k, v in clean.items() if k in META_KEYS}


def ffmpeg_metadata_args(meta: dict) -> list:
    mapping = (("title", "title"), ("artist", "artist"), ("lyricist", "lyricist"),
               ("composer", "composer"), ("album", "album"), ("genre", "genre"), ("year", "date"))
    args = []
    for key, tag in mapping:
        val = (meta.get(key) or "").strip()
        if val:
            args += ["-metadata", f"{tag}={val}"]
    return args


def needs_rebuild(source: Path, target: Path, artifact: Path) -> bool:
    if not target.is_file() or target.stat().st_mtime < source.stat().st_mtime:
        return True
    meta_file = artifact / "metadata.json"
    return meta_file.is_file() and target.stat().st_mtime < meta_file.stat().st_mtime


def apply_flac_metadata(artifact: Path, meta: dict) -> bool:
    source = artifact / "audio.flac"
    if not source.is_file():
        return False
    tmp = artifact / "audio.tagged.flac"
    cmd = [ffmpeg_binary(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(source),
           "-map", "0:a", "-map_metadata", "-1", *ffmpeg_metadata_args(meta), "-c:a", "copy", str(tmp)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0 or not tmp.is_file():
        if tmp.is_file():
            tmp.unlink()
        return False
    tmp.replace(source)
    return True


def safe_filename(title: str, fallback: str) -> str:
    """Clean a song title for use as a macOS filename (preserves spaces & capitalization)."""
    clean = re.sub(r'[\\/:*?"<>|\r\n\t]+', " ", (title or "").strip())
    clean = re.sub(r"\s+", " ", clean).strip(" .")[:120]
    return clean or fallback


def export_stem(artifact: Path, name: str) -> str:
    meta = load_song_meta(artifact)
    return safe_filename(meta.get("title") or "", name)


def ensure_mp3(project: Path, name: str) -> str:
    """Export the 320k MP3 next to the artifact; returns its /files/ URL or "".

    Covers keep the song in <output>/song/, so the source and the target both come from
    artifact_dir() — never from the top of the output folder.
    """
    artifact = artifact_dir(project / "outputs" / name)
    source = artifact / "audio.flac"
    if not source.is_file():
        return ""
    stem = export_stem(artifact, name)
    target = artifact / f"{stem}.mp3"
    if needs_rebuild(source, target, artifact):
        meta = load_song_meta(artifact)
        cmd = [ffmpeg_binary(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(source),
               "-map_metadata", "-1", *ffmpeg_metadata_args(meta),
               "-c:a", "libmp3lame", "-b:a", "320k", "-id3v2_version", "3", str(target)]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0 or not target.is_file():
            return ""
    return "/files/" + urllib.parse.quote(target.relative_to(project).as_posix(), safe="/")


def ensure_wav(project: Path, name: str) -> str:
    """Export 48 kHz 16-bit PCM WAV next to the artifact; returns its /files/ URL or ""."""
    artifact = artifact_dir(project / "outputs" / name)
    source = artifact / "audio.flac"
    if not source.is_file():
        return ""
    stem = export_stem(artifact, name)
    target = artifact / f"{stem}.wav"
    if needs_rebuild(source, target, artifact):
        meta = load_song_meta(artifact)
        cmd = [ffmpeg_binary(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(source),
               "-map_metadata", "-1", *ffmpeg_metadata_args(meta),
               "-c:a", "pcm_s16le", str(target)]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0 or not target.is_file():
            return ""
    return "/files/" + urllib.parse.quote(target.relative_to(project).as_posix(), safe="/")


def ensure_mp4(project: Path, name: str) -> str:
    """Export 1280x720 H.264 + AAC 320k MP4 with audio waveform next to the artifact."""
    artifact = artifact_dir(project / "outputs" / name)
    source = artifact / "audio.flac"
    if not source.is_file():
        return ""
    stem = export_stem(artifact, name)
    target = artifact / f"{stem}.mp4"
    if needs_rebuild(source, target, artifact):
        meta = load_song_meta(artifact)
        cmd = [
            ffmpeg_binary(), "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source),
            "-f", "lavfi", "-i", "color=c=#0a0a0c:s=1280x720:r=24",
            "-filter_complex",
            "[0:a]showwaves=s=1280x360:mode=cline:rate=24:colors=#d8a15c[sw];"
            "[1:v][sw]overlay=0:(H-h)/2:shortest=1[v]",
            "-map", "[v]", "-map", "0:a",
            "-map_metadata", "-1", *ffmpeg_metadata_args(meta),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart",
            str(target),
        ]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0 or not target.is_file():
            return ""
    return "/files/" + urllib.parse.quote(target.relative_to(project).as_posix(), safe="/")


def probe_audio_info(path: Path) -> tuple:
    """Return (sample_rate, duration_seconds) via ffprobe, or (48000, None)."""
    ffprobe = str(Path(ffmpeg_binary()).with_name("ffprobe"))
    if not Path(ffprobe).is_file():
        ffprobe = shutil.which("ffprobe") or "ffprobe"
    try:
        out = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=sample_rate:format=duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0:
            data = json.loads(out.stdout)
            sr = int((data.get("streams") or [{}])[0].get("sample_rate") or 48000)
            dur = data.get("format", {}).get("duration")
            return sr, (float(dur) if dur is not None else None)
    except Exception:
        pass
    return 48000, None


def parse_tweak_params(params: dict) -> dict:
    trim_end = params.get("trim_end")
    try:
        trim_end = float(trim_end) if trim_end not in (None, "") else None
    except (TypeError, ValueError):
        trim_end = None
    return {
        "pitch": max(-6.0, min(6.0, float(params.get("pitch", 0.0)))),
        "tempo": max(0.75, min(1.35, float(params.get("tempo", 1.0)))),
        "eq_low": max(-12.0, min(12.0, float(params.get("eq_low", 0.0)))),
        "eq_mid": max(-12.0, min(12.0, float(params.get("eq_mid", 0.0)))),
        "eq_high": max(-12.0, min(12.0, float(params.get("eq_high", 0.0)))),
        "stereo": max(0.5, min(2.0, float(params.get("stereo", 1.0)))),
        "reverb": max(0.0, min(0.5, float(params.get("reverb", 0.0)))),
        "loudnorm": bool(params.get("loudnorm", False)),
        "trim_start": max(0.0, float(params.get("trim_start", 0.0))),
        "trim_end": trim_end,
        "fade_in": max(0.0, min(15.0, float(params.get("fade_in", 0.0)))),
        "fade_out": max(0.0, min(15.0, float(params.get("fade_out", 0.0)))),
    }


def build_tweak_filter(sr: int, p: dict, clip_duration: float = None, apply_fades: bool = True) -> str:
    filters = []
    if abs(p["pitch"]) > 1e-4:
        ratio = 2.0 ** (p["pitch"] / 12.0)
        filters.append(f"asetrate={sr * ratio:.4f}")
        filters.append("aresample=48000")
    if abs(p["tempo"] - 1.0) > 1e-4:
        filters.append(f"atempo={p['tempo']:.4f}")
    if p["reverb"] > 0.005:
        filters.append(f"aecho=0.8:0.88:28:{p['reverb']:.3f}")
    if abs(p["eq_low"]) > 1e-4:
        filters.append(f"equalizer=f=120:t=q:w=1.2:g={p['eq_low']:.2f}")
    if abs(p["eq_mid"]) > 1e-4:
        filters.append(f"equalizer=f=3200:t=q:w=1.5:g={p['eq_mid']:.2f}")
    if abs(p["eq_high"]) > 1e-4:
        filters.append(f"equalizer=f=10000:t=q:w=1.0:g={p['eq_high']:.2f}")
    if abs(p["stereo"] - 1.0) > 1e-4:
        filters.append(f"extrastereo=m={p['stereo']:.3f}")
    if apply_fades:
        if p["fade_in"] > 0.05:
            filters.append(f"afade=t=in:st=0:d={p['fade_in']:.2f}")
        if p["fade_out"] > 0.05 and clip_duration:
            speed = (2.0 ** (p["pitch"] / 12.0)) * p["tempo"]
            out_dur = clip_duration / max(0.25, speed)
            st = max(0.0, out_dur - p["fade_out"])
            filters.append(f"afade=t=out:st={st:.2f}:d={p['fade_out']:.2f}")
    if p["loudnorm"]:
        filters.append("loudnorm=I=-14:TP=-1.0:LRA=11")
    filters.append("aresample=48000")
    return ",".join(filters)


def compute_waveform_peaks(project: Path, name: str, buckets: int = 240) -> dict:
    """Fast waveform amplitude peaks via ffmpeg mono 800Hz f32le decode."""
    import struct
    src_folder = project / "outputs" / name
    if not inside(project / "outputs", src_folder) or not src_folder.is_dir():
        raise ValueError("invalid song")
    source = artifact_dir(src_folder) / "audio.flac"
    if not source.is_file():
        raise ValueError("no audio.flac found")
    require_ffmpeg()
    _, dur = probe_audio_info(source)
    cmd = [
        ffmpeg_binary(), "-v", "error", "-i", str(source),
        "-ac", "1", "-ar", "800", "-f", "f32le", "pipe:1",
    ]
    done = subprocess.run(cmd, capture_output=True)
    if done.returncode != 0 or not done.stdout:
        raise RuntimeError("failed to decode waveform")
    raw = done.stdout
    count = len(raw) // 4
    if count == 0:
        return {"peaks": [0.0] * buckets, "duration": dur or 0.0}
    samples = struct.unpack(f"<{count}f", raw[:count * 4])
    step = max(1, count // buckets)
    peaks = []
    max_val = 1e-6
    for i in range(0, count, step):
        chunk = samples[i:i + step]
        pk = max((abs(x) for x in chunk), default=0.0)
        peaks.append(pk)
        if pk > max_val:
            max_val = pk
    peaks = [round(min(1.0, v / max_val), 3) for v in peaks[:buckets]]
    return {"peaks": peaks, "duration": round(dur or 0.0, 3)}


def restore_original_audio(project: Path, name: str) -> dict:
    """Restore audio.original.flac back to audio.flac and remove tweak.json."""
    src_folder = project / "outputs" / name
    if not inside(project / "outputs", src_folder) or not src_folder.is_dir():
        raise ValueError("invalid song")
    art = artifact_dir(src_folder)
    backup = art / "audio.original.flac"
    if not backup.is_file():
        raise ValueError("no original backup found")
    target = art / "audio.flac"
    shutil.copy2(backup, target)
    backup.unlink()
    tj = art / "tweak.json"
    if tj.is_file():
        tj.unlink()
    _, dur = probe_audio_info(target)
    rj = art / "result.json"
    if rj.is_file() and dur is not None:
        try:
            rdata = json.loads(rj.read_text(encoding="utf-8"))
            rdata["audio_seconds"] = round(dur, 3)
            rj.write_text(json.dumps(rdata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass
    ensure_mp3(project, name)
    ensure_wav(project, name)
    return {"ok": True, "name": name, "audio_seconds": dur}


def render_tweak_preview(project: Path, name: str, params: dict) -> bytes:
    """Render a fast 25s MP3 preview with the exact tweak filter chain (no files written)."""
    src_folder = project / "outputs" / name
    if not inside(project / "outputs", src_folder) or not src_folder.is_dir():
        raise ValueError("invalid song")
    src_artifact = artifact_dir(src_folder)
    orig = src_artifact / "audio.original.flac"
    source = orig if orig.is_file() else (src_artifact / "audio.flac")
    if not source.is_file():
        raise ValueError("no audio.flac found in source song")
    require_ffmpeg()

    p = parse_tweak_params(params)
    sr, total_dur = probe_audio_info(source)
    start = max(0.0, float(params.get("start", 30.0)))
    duration = max(5.0, min(60.0, float(params.get("duration", 25.0))))
    if total_dur and start >= max(0.0, total_dur - 5.0):
        start = 0.0

    af = build_tweak_filter(sr, p, apply_fades=False)
    cmd = [
        ffmpeg_binary(), "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.2f}", "-t", f"{duration:.2f}",
        "-i", str(source),
        "-af", af, "-ar", "48000",
        "-c:a", "libmp3lame", "-b:a", "192k", "-f", "mp3", "pipe:1",
    ]
    done = subprocess.run(cmd, capture_output=True)
    if done.returncode != 0 or not done.stdout:
        err = done.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg preview failed: {err}")
    return done.stdout


def save_edited_audio(project: Path, name: str, raw_wav: bytes, mode: str, suffix: str, loudnorm: bool) -> dict:
    """Save a rendered WAV mixdown from the Web Audio DAW as mirror or overwrite."""
    src_folder = project / "outputs" / name
    if not inside(project / "outputs", src_folder) or not src_folder.is_dir():
        raise ValueError("invalid song")
    if not raw_wav:
        raise ValueError("empty audio body")
    require_ffmpeg()

    src_artifact = artifact_dir(src_folder)
    src_meta = load_song_meta(src_artifact)
    mode = "overwrite" if mode == "overwrite" else "mirror"

    if mode == "overwrite":
        target_name = name
        dst_artifact = src_artifact
        orig = src_artifact / "audio.flac"
        backup = src_artifact / "audio.original.flac"
        if orig.is_file() and not backup.is_file():
            shutil.copy2(orig, backup)
    else:
        mirror_base = slug(src_meta.get("title") or name, name)
        target_name = unique_id(project, f"{mirror_base}-{slug(suffix or 'edit', 'edit')[:24]}")
        dst_artifact = project / "outputs" / target_name
        dst_artifact.mkdir(parents=True, exist_ok=True)
        for fname in ("metadata.json", "request.json", "result.json", "score.abc"):
            src_f = src_artifact / fname
            if src_f.is_file():
                shutil.copy2(src_f, dst_artifact / fname)

    tmp_wav = dst_artifact / "audio.daw.tmp.wav"
    out_flac = dst_artifact / ("audio.tweaked.flac" if mode == "overwrite" else "audio.flac")
    tmp_wav.write_bytes(raw_wav)
    try:
        meta = load_song_meta(dst_artifact)
        af = "loudnorm=I=-14:TP=-1.0:LRA=11,aresample=48000" if loudnorm else "aresample=48000"
        cmd = [
            ffmpeg_binary(), "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(tmp_wav),
            "-af", af, "-ar", "48000",
            "-map_metadata", "-1", *ffmpeg_metadata_args(meta),
            "-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24",
            str(out_flac),
        ]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0 or not out_flac.is_file():
            if mode != "overwrite":
                shutil.rmtree(dst_artifact, ignore_errors=True)
            raise RuntimeError(f"ffmpeg save-edit failed: {done.stderr.strip()}")
    finally:
        if tmp_wav.is_file():
            tmp_wav.unlink()

    final_flac = dst_artifact / "audio.flac"
    if mode == "overwrite":
        out_flac.replace(final_flac)

    _, new_dur = probe_audio_info(final_flac)
    rj = dst_artifact / "result.json"
    if rj.is_file() and new_dur is not None:
        try:
            rdata = json.loads(rj.read_text(encoding="utf-8"))
            rdata["audio_seconds"] = round(new_dur, 3)
            rj.write_text(json.dumps(rdata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass

    mp3_url = ensure_mp3(project, target_name)
    wav_url = ensure_wav(project, target_name)
    return {
        "ok": True,
        "mode": mode,
        "name": target_name,
        "audio": "/files/" + final_flac.relative_to(project).as_posix(),
        "mp3": mp3_url,
        "wav": wav_url,
        "audio_seconds": new_dur,
    }


def render_tweak_mirror(project: Path, name: str, params: dict) -> dict:
    """Apply audio tweak either to a new mirror folder (mode='mirror') or in-place (mode='overwrite')."""
    src_folder = project / "outputs" / name
    if not inside(project / "outputs", src_folder) or not src_folder.is_dir():
        raise ValueError("invalid song")
    src_artifact = artifact_dir(src_folder)
    source = src_artifact / "audio.flac"
    if not source.is_file():
        raise ValueError("no audio.flac found in source song")
    require_ffmpeg()

    mode = str(params.get("mode") or "mirror").strip().lower()
    if mode not in ("mirror", "overwrite"):
        mode = "mirror"

    p = parse_tweak_params(params)
    suffix = slug(str(params.get("suffix") or "mirror"), "mirror")[:24]
    src_meta = load_song_meta(src_artifact)

    if mode == "overwrite":
        target_name = name
        dst_artifact = src_artifact
        backup = src_artifact / "audio.original.flac"
        if not backup.is_file():
            shutil.copy2(source, backup)
        source = backup
        out_flac = src_artifact / "audio.tweaked.flac"
    else:
        mirror_base = slug(src_meta.get("title") or name, name)
        target_name = unique_id(project, f"{mirror_base}-{suffix}")
        dst_artifact = project / "outputs" / target_name
        dst_artifact.mkdir(parents=True, exist_ok=True)
        for fname in ("metadata.json", "request.json", "result.json", "score.abc"):
            src_f = src_artifact / fname
            if src_f.is_file():
                shutil.copy2(src_f, dst_artifact / fname)
        out_flac = dst_artifact / "audio.flac"

    sr, src_dur = probe_audio_info(source)
    trim_start = p["trim_start"]
    trim_end = p["trim_end"]
    if trim_end is not None and src_dur is not None:
        trim_end = min(src_dur, trim_end)
    if trim_end is not None and trim_end <= trim_start + 1.0:
        trim_end = None
    clip_dur = (trim_end - trim_start) if trim_end is not None else ((src_dur - trim_start) if src_dur else None)
    af = build_tweak_filter(sr, p, clip_duration=clip_dur, apply_fades=True)

    meta = load_song_meta(dst_artifact)
    cmd = [ffmpeg_binary(), "-y", "-hide_banner", "-loglevel", "error"]
    if trim_start > 0.05:
        cmd += ["-ss", f"{trim_start:.3f}"]
    if trim_end is not None:
        cmd += ["-to", f"{trim_end:.3f}"]
    cmd += [
        "-i", str(source),
        "-af", af,
        "-ar", "48000",
        "-map_metadata", "-1", *ffmpeg_metadata_args(meta),
        "-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24",
        str(out_flac),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0 or not out_flac.is_file():
        if mode == "overwrite":
            if out_flac.is_file():
                out_flac.unlink()
        else:
            shutil.rmtree(dst_artifact, ignore_errors=True)
        raise RuntimeError(f"ffmpeg tweak failed: {done.stderr.strip()}")

    final_flac = dst_artifact / "audio.flac"
    if mode == "overwrite":
        out_flac.replace(final_flac)

    _, new_dur = probe_audio_info(final_flac)
    rj = dst_artifact / "result.json"
    if rj.is_file() and new_dur is not None:
        try:
            rdata = json.loads(rj.read_text(encoding="utf-8"))
            rdata["audio_seconds"] = round(new_dur, 3)
            rj.write_text(json.dumps(rdata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass

    tweak_info = {
        "mode": mode,
        "source": name,
        **p,
    }
    (dst_artifact / "tweak.json").write_text(json.dumps(tweak_info, indent=2) + "\n", encoding="utf-8")

    mp3_url = ensure_mp3(project, target_name)
    wav_url = ensure_wav(project, target_name)
    return {
        "ok": True,
        "mode": mode,
        "name": target_name,
        "audio": "/files/" + final_flac.relative_to(project).as_posix(),
        "mp3": mp3_url,
        "wav": wav_url,
        "audio_seconds": new_dur,
        "tweak": tweak_info,
    }


def worker() -> None:
    while True:
        job_id = JOB_QUEUE.get()
        job = JOBS.get(job_id)
        if job is None:
            continue
        if job.get("state") == "cancelled":
            continue
        run_job(job)
        JOB_QUEUE.task_done()


def cancel_job(job: dict) -> bool:
    proc = job.get("proc")
    if job["state"] in ("queued", "running"):
        job["state"] = "cancelled"
        if proc is not None:
            kill_process_group(proc, grace_seconds=2.5)
        return True
    return False


def cancel_all_active_jobs() -> None:
    with STATE_LOCK:
        active = [j for j in JOBS.values() if j.get("state") in ("queued", "running")]
    for job in active:
        cancel_job(job)


def busy_job_id() -> str | None:
    with STATE_LOCK:
        for jid in reversed(JOB_ORDER):
            j = JOBS.get(jid)
            if j and j.get("state") in ("queued", "running"):
                return jid
    return None


# ---------------------------------------------------------------- library

def extract_timeline_markers(abc_path: Path, total_duration: float) -> dict:
    """Parse score.abc into timed section markers and chord labels scaled to total_duration."""
    if not abc_path.is_file():
        return {"bpm": None, "key": "", "sections": []}
    try:
        text = abc_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return {"bpm": None, "key": "", "sections": []}

    bpm = None
    key = ""
    sections = []
    cur_sec = None
    in_vocal = False
    total_bars = 0

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("K:"):
            key = line[2:].strip()
        elif line.startswith("Q:"):
            m = re.search(r"=(\d+)", line)
            if m:
                bpm = int(m.group(1))
        elif line.startswith("%"):
            label = line.lstrip("% ").strip() or "section"
            cur_sec = {"label": label, "start_bar": total_bars, "bars": 0, "chords": []}
            sections.append(cur_sec)
        elif line.startswith("V:"):
            in_vocal = "vocal" in line.lower()
        elif in_vocal and not line.startswith(("X:", "T:", "M:", "L:")):
            bars = line.count("|")
            if bars > 0:
                if cur_sec is None:
                    cur_sec = {"label": "main", "start_bar": 0, "bars": 0, "chords": []}
                    sections.append(cur_sec)
                cur_sec["bars"] += bars
                total_bars += bars
                for ch in re.findall(r'"([^"]+)"', line):
                    if ch not in ("Vocal Melody", "Ins Melody", "Vocal", "Inst."):
                        if not cur_sec["chords"] or cur_sec["chords"][-1] != ch:
                            cur_sec["chords"].append(ch)

    if not sections or total_bars <= 0 or not total_duration:
        return {"bpm": bpm, "key": key, "sections": []}

    out = []
    for sec in sections:
        if sec["bars"] <= 0:
            continue
        st = (sec["start_bar"] / total_bars) * total_duration
        en = ((sec["start_bar"] + sec["bars"]) / total_bars) * total_duration
        out.append({
            "label": sec["label"],
            "start": round(st, 2),
            "end": round(en, 2),
            "chords": sec["chords"][:8],
        })
    return {"bpm": bpm, "key": key, "sections": out}


def stems_python() -> Path:
    return STUDIO_DIR / ".stems-venv" / "bin" / "python"


STEM_MODELS = {
    "htdemucs_6s": {
        "dir": "stems_6s",
        "stems": [
            ("vocals", "Vocals"),
            ("drums", "Drums"),
            ("bass", "Bass"),
            ("guitar", "Guitar"),
            ("piano", "Piano"),
            ("other", "Other"),
        ],
    },
    "htdemucs": {
        "dir": "stems",
        "stems": [
            ("vocals", "Vocals"),
            ("drums", "Drums"),
            ("bass", "Bass"),
            ("other", "Instruments"),
        ],
    },
}


def get_existing_stems(project: Path, name: str, model: str = "htdemucs") -> list:
    folder = project / "outputs" / name
    if not inside(project / "outputs", folder) or not folder.is_dir():
        return []
    spec = STEM_MODELS.get(model) or STEM_MODELS["htdemucs"]
    stems_dir = artifact_dir(folder) / spec["dir"]
    if not stems_dir.is_dir():
        return []
    found = []
    for sid, label in spec["stems"]:
        f = stems_dir / f"{sid}.wav"
        if f.is_file():
            found.append({
                "id": sid,
                "name": label,
                "url": "/files/" + urllib.parse.quote(f.relative_to(project).as_posix(), safe="/"),
                "bytes": f.stat().st_size,
            })
    return found


def separate_stems(project: Path, name: str, model: str = "htdemucs_6s", force: bool = False) -> dict:
    """Split outputs/<name>/audio.flac into 6 stems (htdemucs_6s) or 4 stems (htdemucs)."""
    if model not in STEM_MODELS:
        model = "htdemucs_6s"
    spec = STEM_MODELS[model]
    expected_count = len(spec["stems"])

    folder = project / "outputs" / name
    if not inside(project / "outputs", folder) or not folder.is_dir():
        raise ValueError("invalid song")
    art = artifact_dir(folder)
    source = art / "audio.flac"
    if not source.is_file():
        raise ValueError("no audio.flac found")

    if not force:
        existing = get_existing_stems(project, name, model)
        if len(existing) == expected_count:
            return {"ok": True, "cached": True, "model": model, "stems": existing}

    py = stems_python()
    if not py.is_file():
        raise RuntimeError("Demucs environment (.stems-venv) belum selesai di-install")

    stems_dir = art / spec["dir"]
    tmp_out = art / ".demucs_tmp"
    if tmp_out.exists():
        shutil.rmtree(tmp_out, ignore_errors=True)
    tmp_out.mkdir(parents=True, exist_ok=True)
    stems_dir.mkdir(parents=True, exist_ok=True)

    tmp_in = tmp_out / "input.wav"
    require_ffmpeg()
    subprocess.run(
        [ffmpeg_binary(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(source),
         "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(tmp_in)],
        check=True, capture_output=True, text=True,
    )

    env = os.environ.copy()
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    last_err = ""
    for device in ("mps", "cpu"):
        cmd = [str(py), "-m", "demucs", "-n", model, "-d", device, "-o", str(tmp_out), str(tmp_in)]
        done = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if done.returncode == 0:
            break
        last_err = (done.stderr or done.stdout or "").strip()[-400:]
    else:
        shutil.rmtree(tmp_out, ignore_errors=True)
        raise RuntimeError(f"Demucs failed: {last_err}")

    produced = tmp_out / model / "input"
    for sid, _ in spec["stems"]:
        src_s = produced / f"{sid}.wav"
        if src_s.is_file():
            shutil.move(str(src_s), str(stems_dir / f"{sid}.wav"))
    shutil.rmtree(tmp_out, ignore_errors=True)
    return {"ok": True, "cached": False, "model": model, "stems": get_existing_stems(project, name, model)}


def extract_chords_summary(abc_path: Path) -> dict:
    """Parse Key, Tempo, Meter, and section chord progressions from an ABC score."""
    try:
        text = abc_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return {}
    key = ""
    tempo = ""
    meter = ""
    sections = []
    cur_sec = "main"
    cur_chords = []
    unique_chords = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("K:"):
            key = line[2:].strip()
        elif line.startswith("M:"):
            meter = line[2:].strip()
        elif line.startswith("Q:"):
            m = re.search(r"=(\d+)", line)
            tempo = (m.group(1) + " BPM") if m else line[2:].strip()
        elif line.startswith("%"):
            if cur_chords:
                sections.append({"section": cur_sec, "chords": cur_chords})
                cur_chords = []
            cur_sec = line.lstrip("% ").strip() or "section"
        elif not line.startswith(("X:", "T:", "L:", "V:")):
            for ch in re.findall(r'"([^"]+)"', line):
                if ch in ("Vocal Melody", "Ins Melody", "Vocal", "Inst."):
                    continue
                if not cur_chords or cur_chords[-1] != ch:
                    cur_chords.append(ch)
                if ch not in unique_chords:
                    unique_chords.append(ch)
    if cur_chords:
        sections.append({"section": cur_sec, "chords": cur_chords})
    if not (key or tempo or unique_chords):
        return {}
    return {
        "key": key,
        "tempo": tempo,
        "meter": meter,
        "unique": unique_chords,
        "sections": sections,
    }


def library(project: Path) -> list:
    out = project / "outputs"
    items = []
    if not out.is_dir():
        return items
    for entry in sorted(out.iterdir(), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        item = {
            "name": entry.name,
            "dir": str(entry),
            "mtime": entry.stat().st_mtime,
            "engine": "yue2",
            "engine_name": "YuE2",
        }
        artifact = artifact_dir(entry)
        rj = artifact / "result.json"
        if rj.is_file():
            try:
                data = json.loads(rj.read_text(encoding="utf-8"))
                item["status"] = data.get("status")
                item["audio_seconds"] = data.get("audio_seconds")
                item["truncated"] = data.get("truncated")
                item["elapsed_seconds"] = data.get("elapsed_seconds")
                if data.get("engine"):
                    item["engine"] = data["engine"]
            except Exception:
                pass
        rq = artifact / "request.json"
        if not rq.is_file():
            alt_rq = project / "requests" / f"{entry.name}.json"
            if alt_rq.is_file():
                rq = alt_rq
        if rq.is_file():
            try:
                req = json.loads(rq.read_text(encoding="utf-8"))
                item["style"] = req.get("style") or req.get("caption")
                item["mode"] = req.get("cot")
                item["seed"] = req.get("seed")
                item["steps"] = (req.get("generation_config") or {}).get("ode_steps")
                item["source_audio"] = req.get("source_audio")
                item["lyrics"] = (req.get("lyrics") or "")[:4000]
                if req.get("engine"):
                    item["engine"] = req["engine"]
                if req.get("engine_name"):
                    item["engine_name"] = req["engine_name"]
                elif req.get("engine") and "REGISTRY" in globals():
                    ad = REGISTRY.get(str(req["engine"]))
                    if ad:
                        item["engine_name"] = ad.short_name
                if isinstance(req.get("engine_params"), dict):
                    item["engine_params"] = req["engine_params"]
            except Exception:
                pass
        audio = artifact / "audio.flac"
        if audio.is_file():
            item["audio"] = "/files/" + audio.relative_to(project).as_posix()
            item["bytes"] = audio.stat().st_size
        mp3 = artifact / "audio.mp3"
        if mp3.is_file():
            item["mp3"] = "/files/" + mp3.relative_to(project).as_posix()
        abc = artifact / "score.abc"
        if abc.is_file():
            item["abc"] = "/files/" + abc.relative_to(project).as_posix()
            chords = extract_chords_summary(abc)
            if chords:
                item["chords"] = chords
        meta = load_song_meta(artifact)
        if meta:
            item["meta"] = meta
        rating = load_song_rating(artifact)
        item["rating"] = rating
        item["starred"] = rating > 0
        tj = artifact / "tweak.json"
        if tj.is_file():
            try:
                item["tweak"] = json.loads(tj.read_text(encoding="utf-8"))
            except Exception:
                pass
        orig_audio = artifact / "audio.original.flac"
        if orig_audio.is_file():
            item["has_original"] = True
            item["original_audio"] = "/files/" + orig_audio.relative_to(project).as_posix()
        if (entry / "cover.json").is_file():
            item["kind"] = "cover"
        elif (entry / "transcription.mid").is_file() or (entry / "events.json").is_file():
            item["kind"] = "transcription"
        else:
            item["kind"] = "song"
        items.append(item)
    return items


# ---------------------------------------------------------------- request builders

def list_loras(project: Path) -> list:
    """List installed LoRA packs (folders or standalone .safetensors) in models/loras/."""
    root = project / "models" / "loras"
    if not root.is_dir():
        return []
    out = []
    for entry in sorted(root.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            files = sorted(p for p in entry.iterdir() if p.is_file() and p.suffix.lower() in (".safetensors", ".pt", ".bin"))
            if not files:
                continue
            total_bytes = sum(p.stat().st_size for p in files)
            out.append({
                "id": entry.name,
                "name": entry.name.replace("-", " ").replace("_", " ").title(),
                "path": str(entry.relative_to(project)),
                "files": [p.name for p in files],
                "bytes": total_bytes,
            })
        elif entry.is_file() and entry.suffix.lower() in (".safetensors", ".pt", ".bin"):
            out.append({
                "id": entry.name,
                "name": entry.stem.replace("-", " ").replace("_", " ").title(),
                "path": str(entry.relative_to(project)),
                "files": [entry.name],
                "bytes": entry.stat().st_size,
            })
    return out


def install_hf_lora(project: Path, repo_input: str) -> dict:
    """Download all .safetensors files from a HuggingFace repo URL or owner/repo into models/loras/<repo>."""
    raw = (repo_input or "").strip().rstrip("/")
    m = re.search(r"huggingface\.co/([^/\s]+/[^/\s]+)", raw)
    repo_id = m.group(1) if m else raw
    if not re.match(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$", repo_id):
        raise ValueError("Format repo tidak valid. Contoh: utabbatu/hipdut-yue2-lora atau URL HuggingFace")

    api_url = f"https://huggingface.co/api/models/{repo_id}/tree/main"
    req = urllib.request.Request(api_url, headers={"User-Agent": "AIMusicStudio/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        entries = json.loads(resp.read().decode("utf-8"))
    files = [e["path"] for e in entries if isinstance(e, dict) and str(e.get("path", "")).lower().endswith(".safetensors")]
    if not files:
        raise ValueError(f"Tidak ditemukan file .safetensors di {repo_id}")

    folder_name = slug(repo_id.split("/")[-1], "lora")
    dest = project / "models" / "loras" / folder_name
    dest.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for fpath in files:
        dl_url = f"https://huggingface.co/{repo_id}/resolve/main/{urllib.parse.quote(fpath)}"
        target = dest / os.path.basename(fpath)
        done = subprocess.run(["curl", "-L", "--fail", "-sS", "-o", str(target), dl_url], capture_output=True, text=True)
        if done.returncode != 0 or not target.is_file():
            raise RuntimeError(f"Gagal download {fpath}: {done.stderr.strip()}")
        downloaded.append(target.name)
    return {"ok": True, "id": folder_name, "repo": repo_id, "files": downloaded, "loras": list_loras(project)}


def build_generate_request(cfg: dict, payload: dict) -> tuple:
    project = project_dir(cfg)
    style = (payload.get("style") or "").strip()
    lyrics = (payload.get("lyrics") or "").strip()
    instrumental = bool(payload.get("instrumental"))
    if not style:
        raise ValueError("style prompt cannot be empty")
    if not instrumental and not lyrics:
        raise ValueError("lyrics cannot be empty (or enable Instrumental mode)")
    raw_meta = payload.get("meta")
    meta_title = (raw_meta.get("title") or "").strip() if isinstance(raw_meta, dict) else ""
    base = slug(payload.get("id") or meta_title or style.split(",")[0], "song")
    name = unique_id(project, base)
    steps = int(payload.get("steps") or 32)
    precision = payload.get("precision") or cfg["precision"]
    request = {
        "id": name,
        "style": style,
        "lyrics": "" if instrumental and not lyrics else lyrics,
        "cot": payload.get("mode") or "full",
        "seed": int(payload.get("seed") or 0),
        "generation_config": {"ode_steps": steps},
    }
    if instrumental:
        request["instrumental"] = True
    if payload.get("cfg_scale"):
        request["cfg_scale"] = float(payload["cfg_scale"])
    req_dir = project / "requests"
    req_dir.mkdir(parents=True, exist_ok=True)
    req_path = req_dir / f"{name}.json"
    req_path.write_text(json.dumps(request, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    raw_meta = payload.get("meta")
    if isinstance(raw_meta, dict) and any(str(raw_meta.get(k) or "").strip() for k in META_KEYS):
        clean_meta = {
            k: str(raw_meta.get(k) or "").strip()[:(2000 if k == "notes" else 200)]
            for k in META_KEYS if str(raw_meta.get(k) or "").strip()
        }
        (req_dir / f"{name}.meta.json").write_text(json.dumps(clean_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lora_rel = (payload.get("lora") or "").strip()
    lora_scale = float(payload.get("lora_scale") if payload.get("lora_scale") is not None else 1.0)
    if lora_rel:
        lora_target = (project / lora_rel).resolve()
        if not inside(project / "models" / "loras", lora_target) or not lora_target.exists():
            raise ValueError("LoRA yang dipilih tidak ditemukan di models/loras/")
        request["lora"] = lora_rel
        request["lora_scale"] = lora_scale
        # AR LoRA requires bf16 in mlx-Yue; auto-upgrade precision if user left default 8bit
        if not payload.get("precision"):
            precision = "bf16"
    mem_budget = float(cfg["memory_budget_gib"])
    if lora_rel and precision == "bf16" and mem_budget < 20.0:
        mem_budget = 20.0
    cmd = [
        str(venv_bin(project, "mlx-yue")), "generate", str(req_path.relative_to(project)),
        "--model", "models/converted", "--vae", "models/vae",
        "--precision", precision, "--offline",
        "--vae-core-frames", str(int(cfg["vae_core_frames"])),
        "--memory-budget-gib", str(mem_budget),
        "--output", f"outputs/{name}",
    ]
    if instrumental:
        cmd += ["--instrumental"]
    if lora_rel:
        cmd += ["--lora", lora_rel, "--lora-scale", f"{lora_scale:.2f}"]
    return name, request, cmd


def build_cover_request(cfg: dict, payload: dict) -> tuple:
    project = project_dir(cfg)
    audio = Path(payload.get("audio") or "")
    if not audio.is_file() or not inside(project / "inputs", audio):
        raise ValueError("pick a valid audio file from inputs/")
    require_ffmpeg()
    style = (payload.get("style") or "").strip()
    lyrics = (payload.get("lyrics") or "").strip()
    if not style or not lyrics:
        raise ValueError("style and lyrics are required for a cover")
    base = slug(f"cover-{audio.stem}", "cover")
    name = unique_id(project, base)
    steps = int(payload.get("steps") or 32)
    precision = payload.get("precision") or cfg["precision"]
    lyrics_path = project / "requests" / f"{name}.lyrics.txt"
    lyrics_path.parent.mkdir(parents=True, exist_ok=True)
    lyrics_path.write_text(lyrics, encoding="utf-8")
    task = payload.get("task") or "melody-full"
    mode = "full" if task == "full" else "melody"
    request = {
        "id": name, "style": style, "lyrics": lyrics,
        "cot": mode, "seed": int(payload.get("seed") or 0),
        "generation_config": {"ode_steps": steps},
        "source_audio": str(audio),
    }
    (project / "requests" / f"{name}.json").write_text(
        json.dumps(request, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cmd = [
        str(venv_bin(project, "mlx-yue")), "cover", "--audio", str(audio),
        "--style", style, "--lyrics-file", str(lyrics_path.relative_to(project)),
        "--task", task,
        "--mode", mode, "--seed", str(request["seed"]),
        "--transcription-model", cfg["transcription_model"],
        "--base-model", cfg["transcription_base_model"],
        "--model", "models/converted", "--vae", "models/vae",
        "--precision", precision, "--offline",
        "--vae-core-frames", str(int(cfg["vae_core_frames"])),
        "--memory-budget-gib", str(float(cfg["memory_budget_gib"])),
        "--output", f"outputs/{name}",
    ]
    return name, request, cmd


def build_transcribe_request(cfg: dict, payload: dict) -> tuple:
    project = project_dir(cfg)
    audio = Path(payload.get("audio") or "")
    if not audio.is_file() or not inside(project / "inputs", audio):
        raise ValueError("pick a valid audio file from inputs/")
    require_ffmpeg()
    name = unique_id(project, slug(f"transcription-{audio.stem}", "transcription"))
    cmd = [
        str(venv_bin(project, "mlx-yue")), "transcribe", str(audio),
        "--task", payload.get("task") or "full",
        "--model", cfg["transcription_model"],
        "--base-model", cfg["transcription_base_model"],
        "--output", f"outputs/{name}", "--offline",
        "--memory-budget-gib", str(float(cfg["memory_budget_gib"])),
    ]
    media_seconds = payload.get("max_seconds")
    if media_seconds:
        cmd += ["--max-seconds", str(int(media_seconds))]
    request = {"id": name, "audio": str(audio), "task": payload.get("task") or "full"}
    (project / "requests").mkdir(parents=True, exist_ok=True)
    (project / "requests" / f"{name}.json").write_text(
        json.dumps(request, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return name, request, cmd


# ---------------------------------------------------------------- setup manager

SETUP_JOBS: dict[str, dict] = {}
SETUP_LOCK = threading.Lock()


def lora_patch_applied(project: Path) -> bool:
    ad = project / "src" / "lyra" / "realaudio" / "adapter.py"
    if not ad.is_file():
        return False
    try:
        txt = ad.read_text(encoding="utf-8", errors="ignore")
        return "Load natively via mx.load" in txt or "lora_A.weight" in txt
    except Exception:
        return False


def setup_status(cfg: dict) -> dict:
    project = project_dir(cfg)
    venv = venv_bin(project, "mlx-yue")
    cli_ok = venv.is_file()
    models_ok = (project / "models" / "converted" / "conversion.json").is_file()
    vae_ok = (project / "models" / "vae" / "config.json").is_file()
    uv_bin = shutil.which("uv") or ("/opt/homebrew/bin/uv" if Path("/opt/homebrew/bin/uv").is_file() else "")
    brew_bin = shutil.which("brew") or ("/opt/homebrew/bin/brew" if Path("/opt/homebrew/bin/brew").is_file() else "")
    engines_status = {}
    for ad in REGISTRY.list_adapters():
        st = ad.check_installed(cfg)
        engines_status[ad.id] = {
            "id": ad.id,
            "name": ad.name,
            "short_name": ad.short_name,
            "ok": bool(st.get("installed")),
            "can_install": bool(st.get("can_install")),
            "detail": st.get("detail") or "",
            **st,
        }
    return {
        "ffmpeg": {"ok": bool(find_ffmpeg()), "path": ffmpeg_binary(), "can_install": bool(brew_bin)},
        "uv": {"ok": bool(uv_bin), "path": uv_bin},
        "yue2": {
            "ok": cli_ok and models_ok and vae_ok,
            "cli_ok": cli_ok,
            "models_ok": models_ok,
            "vae_ok": vae_ok,
            "lora_patched": lora_patch_applied(project),
            "project": str(project),
            "can_install": bool(uv_bin),
        },
        "ace_flash": engines_status.get("ace_flash") or {"ok": False, "can_install": True, "detail": "Not installed"},
        "engines": engines_status,
        "demucs": {
            "ok": stems_python().is_file(),
            "path": str(stems_python()),
            "can_install": bool(uv_bin or sys.executable),
        },
        "active_job": next((j["id"] for j in SETUP_JOBS.values() if j["state"] == "running"), None),
    }


def start_setup_job(cfg: dict, target: str) -> dict:
    adapter = REGISTRY.get(target)
    if target not in ("ffmpeg", "demucs", "yue2", "lora_patch") and (adapter is None or adapter.setup_command(cfg) is None):
        raise ValueError(f"Unknown setup target: {target}")
    with SETUP_LOCK:
        for j in SETUP_JOBS.values():
            if j["state"] == "running":
                raise ValueError(f"Setup '{j['target']}' sedang berjalan, tunggu sampai selesai.")
        job_id = uuid.uuid4().hex[:10]
        job = {"id": job_id, "target": target, "state": "running", "log": [], "error": None}
        SETUP_JOBS[job_id] = job

    project = project_dir(cfg)
    uv_bin = shutil.which("uv") or ("/opt/homebrew/bin/uv" if Path("/opt/homebrew/bin/uv").is_file() else "")
    brew_bin = shutil.which("brew") or ("/opt/homebrew/bin/brew" if Path("/opt/homebrew/bin/brew").is_file() else "")

    def _run():
        def log(msg: str):
            job["log"].append(msg)
            if len(job["log"]) > 400:
                job["log"] = job["log"][-400:]

        try:
            env = os.environ.copy()
            env["PATH"] = f"/opt/homebrew/bin:{HOME / '.local' / 'bin'}:{env.get('PATH', '')}"
            if target == "ffmpeg":
                if not brew_bin:
                    raise RuntimeError("Homebrew tidak ditemukan. Install manual: https://brew.sh lalu jalankan 'brew install ffmpeg'")
                cmd = [brew_bin, "install", "ffmpeg"]
            elif target == "demucs":
                venv = STUDIO_DIR / ".stems-venv"
                if uv_bin:
                    script = (
                        f'set -e; "{uv_bin}" venv "{venv}" --python 3.12 && '
                        f'"{uv_bin}" pip install --python "{venv}/bin/python" demucs soundfile && '
                        f'"{venv}/bin/python" -c "import torch, demucs; print(\'Demucs ready, MPS:\', torch.backends.mps.is_available())"'
                    )
                else:
                    script = (
                        f'set -e; "{sys.executable}" -m venv "{venv}" && '
                        f'"{venv}/bin/pip" install --upgrade pip && '
                        f'"{venv}/bin/pip" install demucs soundfile'
                    )
                cmd = ["/bin/bash", "-lc", script]
            elif target == "lora_patch":
                patch_file = STUDIO_DIR / "patches" / "mlx_yue_native_lora.patch"
                if not project.is_dir():
                    raise RuntimeError(f"Folder mlx-Yue tidak ditemukan di {project}")
                if not patch_file.is_file():
                    raise RuntimeError("File patches/mlx_yue_native_lora.patch tidak ditemukan")
                if lora_patch_applied(project):
                    log("Native MLX AR+NAR LoRA patch sudah terpasang.")
                    job["state"] = "done"
                    return
                cmd = ["git", "-C", str(project), "apply", str(patch_file)]
            elif adapter is not None and adapter.setup_command(cfg) is not None:
                spec_cmd, extra_env = adapter.setup_command(cfg)  # type: ignore[misc]
                cmd = spec_cmd
                for k, v in extra_env.items():
                    env[str(k)] = str(v)
            else:
                raise RuntimeError(f"Tidak ada perintah setup untuk '{target}'.")

            log(f"$ {' '.join(cmd)}")
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
                start_new_session=True,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                log(line.rstrip())
            rc = proc.wait()
            if rc != 0:
                job["state"] = "failed"
                job["error"] = f"Command exited with code {rc}"
            else:
                job["state"] = "done"
                log("Selesai!")
        except Exception as exc:
            job["state"] = "failed"
            job["error"] = str(exc)
            log(f"ERROR: {exc}")

    threading.Thread(target=_run, daemon=True).start()
    return job


# ---------------------------------------------------------------- engine registry & supervisor

LIVE_CFG: dict = load_config()


def _get_live_cfg() -> dict:
    return LIVE_CFG


def _save_live_cfg(new_cfg: dict) -> dict:
    global LIVE_CFG
    saved = save_config(new_cfg)
    LIVE_CFG = saved
    if "Handler" in globals():
        Handler.cfg = saved
    return saved


REGISTRY = EngineRegistry(STUDIO_DIR)
SUPERVISOR = EngineSupervisor(
    registry=REGISTRY,
    cfg_getter=_get_live_cfg,
    cfg_saver=_save_live_cfg,
    busy_job_checker=busy_job_id,
    cancel_all_jobs=cancel_all_active_jobs,
)
atexit.register(SUPERVISOR.shutdown_all)


def _require_active_engine(payload: dict) -> object:
    req_engine = str(payload.get("engine") or "").strip()
    active = SUPERVISOR.get_active_adapter()
    if active is None:
        raise ValueError("Semua mesin AI sedang OFF. Hidupkan salah satu engine terlebih dahulu lewat tombol Power ON.")
    if req_engine and req_engine != active.id:
        raise ValueError(f"Engine aktif saat ini adalah '{active.name}', bukan '{req_engine}'. Hidupkan '{req_engine}' terlebih dahulu.")
    return active


# ---------------------------------------------------------------- http

class Handler(BaseHTTPRequestHandler):
    server_version = "AIMusicStudio/2.0"
    cfg = LIVE_CFG

    def log_message(self, fmt, *args):  # stay quiet
        pass

    # --- helpers
    def send_json(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, body: bytes, ctype: str, code=200, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def json_body(self) -> dict:
        raw = self.read_body()
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    # --- GET
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        project = project_dir(self.cfg)
        if path in ("/", "/index.html", "/create", "/cover", "/library", "/editor", "/settings"):
            index = STUDIO_DIR / "ui" / "index.html"
            if not index.is_file():
                return self.send_json({"error": "ui/index.html is missing"}, 500)
            return self.send_bytes(index.read_bytes(), "text/html; charset=utf-8")
        if path.startswith("/ui/"):
            rel = path[len("/ui/"):]
            asset = (STUDIO_DIR / "ui" / rel).resolve()
            if not inside(STUDIO_DIR / "ui", asset) or not asset.is_file():
                return self.send_json({"error": "not found"}, 404)
            ctype = mimetypes.guess_type(str(asset))[0] or "application/javascript; charset=utf-8"
            return self.send_bytes(asset.read_bytes(), ctype, 200, {"Cache-Control": "no-store"})
        if path == "/api/health":
            return self.send_json(self.health())
        if path == "/api/engines":
            REGISTRY.reload()
            return self.send_json(SUPERVISOR.snapshot(self.cfg))
        if path == "/api/config":
            return self.send_json(self.cfg)
        if path == "/api/loras":
            return self.send_json({"loras": list_loras(project)})
        if path == "/api/setup/status":
            return self.send_json(setup_status(self.cfg))
        if path.startswith("/api/setup/jobs/"):
            jid = path.split("/")[4] if len(path.split("/")) > 4 else ""
            job = SETUP_JOBS.get(jid)
            if not job:
                return self.send_json({"error": "unknown setup job"}, 404)
            return self.send_json(job)
        if path == "/api/jobs":
            with STATE_LOCK:
                return self.send_json({"jobs": [self.public_job(JOBS[j]) for j in JOB_ORDER[-40:]]})
        if path.startswith("/api/jobs/"):
            job = JOBS.get(path.split("/")[3])
            if not job:
                return self.send_json({"error": "unknown job"}, 404)
            return self.send_json(self.public_job(job))
        if path == "/api/library":
            return self.send_json({"songs": library(project), "inputs": self.inputs(project)})
        if path.startswith("/api/library/") and path.endswith("/peaks"):
            parts = path.split("/")
            if len(parts) == 5:
                name = urllib.parse.unquote(parts[3])
                try:
                    return self.send_json(compute_waveform_peaks(project, name))
                except Exception as exc:
                    return self.send_json({"error": str(exc)}, 400)
        if path.startswith("/api/library/") and path.endswith("/markers"):
            parts = path.split("/")
            if len(parts) == 5:
                name = urllib.parse.unquote(parts[3])
                folder = project / "outputs" / name
                if not inside(project / "outputs", folder) or not folder.is_dir():
                    return self.send_json({"error": "invalid song"}, 404)
                art = artifact_dir(folder)
                _, dur = probe_audio_info(art / "audio.flac")
                return self.send_json(extract_timeline_markers(art / "score.abc", dur or 0.0))
        if path.startswith("/api/library/") and path.endswith("/stems"):
            parts = path.split("/")
            if len(parts) == 5:
                name = urllib.parse.unquote(parts[3])
                return self.send_json({
                    "ready": stems_python().is_file(),
                    "models": {
                        "htdemucs_6s": get_existing_stems(project, name, "htdemucs_6s"),
                        "htdemucs": get_existing_stems(project, name, "htdemucs"),
                    },
                })
        if path.startswith("/api/library/") and path.endswith("/project"):
            parts = path.split("/")
            if len(parts) == 5:
                name = urllib.parse.unquote(parts[3])
                folder = project / "outputs" / name
                if not inside(project / "outputs", folder) or not folder.is_dir():
                    return self.send_json({"error": "invalid song"}, 404)
                pf = artifact_dir(folder) / "daw_project.json"
                if not pf.is_file():
                    return self.send_json({"exists": False, "project": None})
                return self.send_json({"exists": True, "project": json.loads(pf.read_text(encoding="utf-8"))})
        if path == "/api/abc":
            query = urllib.parse.parse_qs(parsed.query)
            rel = (query.get("path") or [""])[0]
            target = (project / rel).resolve()
            if not inside(project, target) or not target.is_file():
                return self.send_json({"error": "invalid file"}, 400)
            return self.send_bytes(target.read_bytes(), "text/plain; charset=utf-8")
        if path.startswith("/files/"):
            return self.serve_file(project, path[len("/files/"):])
        return self.send_json({"error": "not found"}, 404)

    # --- POST
    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            if path == "/api/engines/register":
                body = self.json_body()
                snap = SUPERVISOR.register_custom_engine(body)
                return self.send_json(snap, 201)
            if path == "/api/engines/select":
                body = self.json_body()
                eid = str(body.get("id") or "").strip()
                snap = SUPERVISOR.select_active_engine(eid)
                return self.send_json(snap)
            if path.startswith("/api/engines/") and path.endswith("/toggle"):
                parts = path.split("/")
                if len(parts) == 5:
                    engine_id = urllib.parse.unquote(parts[3])
                    body = self.json_body()
                    turn_on = bool(body.get("on", True))
                    force = bool(body.get("force", False))
                    snap = SUPERVISOR.toggle_engine(engine_id, turn_on, force=force)
                    return self.send_json(snap)
            if path == "/api/generate":
                body = self.json_body()
                adapter = _require_active_engine(body)
                spec = adapter.prepare_generate(self.cfg, body)
                job = new_job(
                    "generate",
                    spec["request"],
                    spec["output_name"],
                    spec.get("cmd"),
                    project_dir(self.cfg),
                    engine_id=adapter.id,
                    cwd=spec.get("cwd"),
                    env_overrides=spec.get("env"),
                    runner=spec.get("runner"),
                )
                return self.send_json({"job": self.public_job(job)}, 202)
            if path == "/api/cover":
                body = self.json_body()
                adapter = _require_active_engine(body)
                require_ffmpeg()
                spec = adapter.prepare_cover(self.cfg, body)
                job = new_job(
                    "cover",
                    spec["request"],
                    spec["output_name"],
                    spec.get("cmd"),
                    project_dir(self.cfg),
                    engine_id=adapter.id,
                    cwd=spec.get("cwd"),
                    env_overrides=spec.get("env"),
                    runner=spec.get("runner"),
                )
                return self.send_json({"job": self.public_job(job)}, 202)
            if path == "/api/transcribe":
                body = self.json_body()
                adapter = _require_active_engine(body)
                require_ffmpeg()
                spec = adapter.prepare_transcribe(self.cfg, body)
                job = new_job(
                    "transcribe",
                    spec["request"],
                    spec["output_name"],
                    spec.get("cmd"),
                    project_dir(self.cfg),
                    engine_id=adapter.id,
                    cwd=spec.get("cwd"),
                    env_overrides=spec.get("env"),
                    runner=spec.get("runner"),
                )
                return self.send_json({"job": self.public_job(job)}, 202)
            if path == "/api/upload":
                query = urllib.parse.parse_qs(parsed.query)
                raw_name = os.path.basename((query.get("name") or ["audio.wav"])[0])
                suffix = Path(raw_name).suffix.lower() or ".wav"
                if suffix not in {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".aiff", ".aif"}:
                    suffix = ".wav"
                stem = slug(Path(raw_name).stem, "audio")[:60]
                inputs = project_dir(self.cfg) / "inputs"
                inputs.mkdir(parents=True, exist_ok=True)
                target = inputs / f"{stem}{suffix}"
                data = self.read_body()
                if not data:
                    return self.send_json({"error": "empty body"}, 400)
                target.write_bytes(data)
                return self.send_json({"path": str(target), "name": target.name, "bytes": len(data)})
            if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                job = JOBS.get(path.split("/")[3])
                if not job:
                    return self.send_json({"error": "unknown job"}, 404)
                return self.send_json({"cancelled": cancel_job(job)})
            if path.startswith("/api/library/"):
                parts = path.split("/")
                name = urllib.parse.unquote(parts[3])
                if len(parts) == 5 and parts[4] == "mp3":
                    return self.export_mp3(name)
                if len(parts) == 5 and parts[4] == "wav":
                    return self.export_wav(name)
                if len(parts) == 5 and parts[4] == "mp4":
                    return self.export_mp4(name)
                if len(parts) == 5 and parts[4] == "metadata":
                    return self.save_metadata(name)
                if len(parts) == 5 and parts[4] == "star":
                    proj = project_dir(self.cfg)
                    folder = proj / "outputs" / name
                    if not inside(proj / "outputs", folder) or not folder.is_dir():
                        return self.send_json({"error": "invalid song"}, 400)
                    body = self.json_body()
                    val = body.get("rating") if "rating" in body else (1 if body.get("starred") else (0 if "starred" in body else None))
                    rating = set_song_rating(artifact_dir(folder), val)
                    return self.send_json({"ok": True, "name": name, "rating": rating, "starred": rating > 0})
                if len(parts) == 5 and parts[4] == "tweak":
                    return self.tweak_song(name)
                if len(parts) == 5 and parts[4] == "tweak-preview":
                    return self.tweak_preview(name)
                if len(parts) == 5 and parts[4] == "restore":
                    return self.restore_song(name)
                if len(parts) == 5 and parts[4] == "save-edit":
                    q = urllib.parse.parse_qs(parsed.query)
                    mode = (q.get("mode") or ["mirror"])[0]
                    suffix = (q.get("suffix") or ["edit"])[0]
                    loudnorm = (q.get("loudnorm") or ["1"])[0] not in ("0", "false", "no")
                    return self.send_json(save_edited_audio(project_dir(self.cfg), name, self.read_body(), mode, suffix, loudnorm))
                if len(parts) == 5 and parts[4] == "stems":
                    body = self.json_body()
                    return self.send_json(separate_stems(
                        project_dir(self.cfg), name,
                        model=str(body.get("model") or "htdemucs_6s"),
                        force=bool(body.get("force")),
                    ))
                if len(parts) == 5 and parts[4] == "project":
                    proj = project_dir(self.cfg)
                    folder = proj / "outputs" / name
                    if not inside(proj / "outputs", folder) or not folder.is_dir():
                        return self.send_json({"error": "invalid song"}, 400)
                    pf = artifact_dir(folder) / "daw_project.json"
                    pf.write_text(json.dumps(self.json_body(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    return self.send_json({"ok": True})
                if len(parts) == 5 and parts[4] == "track-audio":
                    proj = project_dir(self.cfg)
                    folder = proj / "outputs" / name
                    if not inside(proj / "outputs", folder) or not folder.is_dir():
                        return self.send_json({"error": "invalid song"}, 400)
                    q = urllib.parse.parse_qs(parsed.query)
                    fname = slug((q.get("name") or ["track"])[0], "track")[:48] + ".wav"
                    td = artifact_dir(folder) / "daw_tracks"
                    td.mkdir(parents=True, exist_ok=True)
                    target = td / fname
                    data = self.read_body()
                    if not data:
                        return self.send_json({"error": "empty audio"}, 400)
                    target.write_bytes(data)
                    return self.send_json({"ok": True, "url": "/files/" + urllib.parse.quote(target.relative_to(proj).as_posix(), safe="/")})
                if len(parts) == 5 and parts[4] == "reveal":
                    target = project_dir(self.cfg) / "outputs" / name
                    if not inside(project_dir(self.cfg) / "outputs", target):
                        return self.send_json({"error": "invalid path"}, 400)
                    subprocess.Popen(["open", "-R", str(target)])
                    return self.send_json({"ok": True})
            if path == "/api/config":
                incoming = self.json_body()
                merged = dict(self.cfg)
                merged.update(incoming)
                saved = _save_live_cfg(merged)
                self.cfg = saved
                return self.send_json(self.cfg)
            if path == "/api/loras/install":
                body = self.json_body()
                return self.send_json(install_hf_lora(project_dir(self.cfg), body.get("repo") or ""))
            if path == "/api/setup/install":
                body = self.json_body()
                job = start_setup_job(self.cfg, str(body.get("target") or "").strip())
                return self.send_json({"job": job}, 202)
            if path == "/api/reveal":
                return self.send_json({"ok": False, "error": "not supported"})
        except ValueError as exc:
            return self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            return self.send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)
        return self.send_json({"error": "not found"}, 404)

    # --- DELETE
    def do_DELETE(self):
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/api/library/"):
            name = urllib.parse.unquote(path.split("/")[3])
            project = project_dir(self.cfg)
            target = project / "outputs" / name
            if not inside(project / "outputs", target) or not target.is_dir():
                return self.send_json({"error": "invalid song"}, 400)
            shutil.rmtree(target)
            for suffix in (".resources.json", ".resources.jsonl"):
                stale = project / "outputs" / f"{name}{suffix}"
                if stale.is_file():
                    stale.unlink()
            return self.send_json({"deleted": name})
        if path.startswith("/api/loras/"):
            lora_id = urllib.parse.unquote(path.split("/")[3])
            project = project_dir(self.cfg)
            target = (project / "models" / "loras" / lora_id).resolve()
            if not inside(project / "models" / "loras", target) or not target.exists():
                return self.send_json({"error": "invalid lora"}, 400)
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
            return self.send_json({"deleted": lora_id, "loras": list_loras(project)})
        if path.startswith("/api/engines/"):
            eid = urllib.parse.unquote(path.split("/")[3])
            if eid in ("yue2", "ace_flash") or eid.startswith("_"):
                return self.send_json({"error": "Engine bawaan tidak dapat dihapus (cukup matikan toggle OFF)."}, 400)
            folder = (REGISTRY.engines_root / eid).resolve()
            if not inside(REGISTRY.engines_root, folder) or not folder.is_dir():
                return self.send_json({"error": "Engine plugin tidak ditemukan"}, 404)
            try:
                SUPERVISOR.toggle_engine(eid, False, force=True)
            except Exception:
                pass
            shutil.rmtree(folder, ignore_errors=True)
            REGISTRY.reload()
            return self.send_json(SUPERVISOR.snapshot(self.cfg))
        return self.send_json({"error": "not found"}, 404)

    # --- response helpers
    def public_job(self, job: dict) -> dict:
        data = {k: v for k, v in job.items() if k not in ("proc", "cmd", "project", "runner", "cwd", "env_overrides")}
        data["log_tail"] = job["log"][-60:]
        data["queue_position"] = self.queue_position(job["id"])
        return data

    def queue_position(self, job_id: str) -> int:
        if JOBS.get(job_id, {}).get("state") != "queued":
            return 0
        pending = [j for j in JOB_ORDER if JOBS[j]["state"] == "queued"]
        return pending.index(job_id) + 1 if job_id in pending else 0

    def inputs(self, project: Path) -> list:
        folder = project / "inputs"
        if not folder.is_dir():
            return []
        return [{"name": p.name, "path": str(p), "bytes": p.stat().st_size,
                 "url": f"/files/inputs/{urllib.parse.quote(p.name)}"}
                for p in sorted(folder.iterdir()) if p.is_file() and not p.name.startswith(".")]

    def health(self) -> dict:
        project = project_dir(self.cfg)
        venv = venv_bin(project, "mlx-yue")
        du = shutil.disk_usage(str(project)) if project.is_dir() else None
        ram_total_gb, ram_used_gb, cpu_pct, chip_name = None, None, None, "Apple Silicon"
        try:
            mem_bytes = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=2).stdout.strip())
            ram_total_gb = round(mem_bytes / (1024 ** 3), 1)
            vm_out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=2).stdout
            ps_m = re.search(r"page size of (\d+) bytes", vm_out)
            page_sz = int(ps_m.group(1)) if ps_m else 16384
            pages = {k.strip(): int(v) for k, v in re.findall(r"Pages\s+([^:]+):\s+(\d+)\.", vm_out)}
            used_pages = pages.get("active", 0) + pages.get("wired down", 0) + pages.get("occupied by compressor", 0)
            ram_used_gb = round(min(ram_total_gb, (used_pages * page_sz) / (1024 ** 3)), 1)
        except Exception:
            pass
        try:
            brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=2).stdout.strip()
            if brand:
                chip_name = brand
            ncpu = os.cpu_count() or 8
            cpu_pct = min(100, max(0, round((os.getloadavg()[0] / ncpu) * 100)))
        except Exception:
            pass
        eng_snap = SUPERVISOR.snapshot(self.cfg)
        active_ad = SUPERVISOR.get_active_adapter()
        active_info = next((e for e in eng_snap["engines"] if e["id"] == eng_snap["active_engine"]), None)
        data = {
            "studio": str(STUDIO_DIR),
            "project": str(project),
            "project_ok": project.is_dir(),
            "cli": str(venv),
            "cli_ok": venv.is_file(),
            "models_ok": (project / "models" / "converted" / "conversion.json").is_file(),
            "vae_ok": (project / "models" / "vae" / "config.json").is_file(),
            "ffmpeg": ffmpeg_binary(),
            "ffmpeg_ok": bool(find_ffmpeg()),
            "demucs_ok": stems_python().is_file(),
            "config": self.cfg,
            "guard": guard_patch_status(project),
            "power": ac_status(),
            "jobs": {"queued": sum(1 for j in JOBS.values() if j["state"] == "queued"),
                     "running": sum(1 for j in JOBS.values() if j["state"] == "running")},
            "disk_free_gb": round(du.free / (1024 ** 3), 1) if du else None,
            "disk_total_gb": round(du.total / (1024 ** 3), 1) if du else None,
            "disk_used_gb": round(du.used / (1024 ** 3), 1) if du else None,
            "ram_total_gb": ram_total_gb,
            "ram_used_gb": ram_used_gb,
            "cpu_pct": cpu_pct,
            "chip": chip_name,
            "active_engine": eng_snap["active_engine"],
            "active_engine_name": active_ad.short_name if active_ad else "OFF",
            "active_engine_ready": bool(active_info and active_info["installed"]) if active_info else False,
            "engines": [
                {
                    "id": e["id"],
                    "name": e["name"],
                    "short_name": e["short_name"],
                    "power": e["power"],
                    "active": e["active"],
                    "installed": e["installed"],
                    "ram_estimate_gb": e["ram_estimate_gb"],
                }
                for e in eng_snap["engines"]
            ],
        }
        try:
            data["version"] = subprocess.run([str(venv), "--help"], capture_output=True, text=True,
                                             timeout=10, cwd=str(project)).returncode == 0
        except Exception:
            data["version"] = False
        return data

    def tweak_song(self, name: str):
        project = project_dir(self.cfg)
        result = render_tweak_mirror(project, name, self.json_body())
        return self.send_json(result)

    def tweak_preview(self, name: str):
        project = project_dir(self.cfg)
        audio_bytes = render_tweak_preview(project, name, self.json_body())
        return self.send_bytes(audio_bytes, "audio/mpeg", 200, {"Cache-Control": "no-store"})

    def restore_song(self, name: str):
        project = project_dir(self.cfg)
        return self.send_json(restore_original_audio(project, name))

    def save_metadata(self, name: str):
        project = project_dir(self.cfg)
        folder = project / "outputs" / name
        if not inside(project / "outputs", folder) or not folder.is_dir():
            return self.send_json({"error": "invalid song"}, 400)
        artifact = artifact_dir(folder)
        meta = save_song_meta(artifact, self.json_body())
        flac_updated = apply_flac_metadata(artifact, meta)
        mp3_target = artifact / "audio.mp3"
        if mp3_target.is_file():
            ensure_mp3(project, name)
        wav_target = artifact / "audio.wav"
        if wav_target.is_file():
            ensure_wav(project, name)
        mp4_target = artifact / "audio.mp4"
        if mp4_target.is_file():
            ensure_mp4(project, name)
        return self.send_json({"ok": True, "meta": meta, "flac_updated": flac_updated})

    def export_mp3(self, name: str):
        project = project_dir(self.cfg)
        folder = project / "outputs" / name
        if not inside(project / "outputs", folder) or not folder.is_dir():
            return self.send_json({"error": "invalid song"}, 400)
        artifact = artifact_dir(folder)
        stem = export_stem(artifact, name)
        target = artifact / f"{stem}.mp3"
        url = ensure_mp3(project, name)
        if not url:
            return self.send_json({"error": "no audio.flac found, or ffmpeg failed to encode"}, 400)
        subprocess.Popen(["open", "-R", str(target)])
        return self.send_json({"mp3": url, "filename": target.name, "bytes": target.stat().st_size})

    def export_wav(self, name: str):
        project = project_dir(self.cfg)
        folder = project / "outputs" / name
        if not inside(project / "outputs", folder) or not folder.is_dir():
            return self.send_json({"error": "invalid song"}, 400)
        artifact = artifact_dir(folder)
        stem = export_stem(artifact, name)
        target = artifact / f"{stem}.wav"
        url = ensure_wav(project, name)
        if not url:
            return self.send_json({"error": "no audio.flac found, or ffmpeg failed to encode"}, 400)
        subprocess.Popen(["open", "-R", str(target)])
        return self.send_json({"wav": url, "filename": target.name, "bytes": target.stat().st_size})

    def export_mp4(self, name: str):
        project = project_dir(self.cfg)
        folder = project / "outputs" / name
        if not inside(project / "outputs", folder) or not folder.is_dir():
            return self.send_json({"error": "invalid song"}, 400)
        artifact = artifact_dir(folder)
        stem = export_stem(artifact, name)
        target = artifact / f"{stem}.mp4"
        url = ensure_mp4(project, name)
        if not url:
            return self.send_json({"error": "no audio.flac found, or ffmpeg failed to encode"}, 400)
        subprocess.Popen(["open", "-R", str(target)])
        return self.send_json({"mp4": url, "filename": target.name, "bytes": target.stat().st_size})

    def serve_file(self, project: Path, rel: str):
        rel = urllib.parse.unquote(rel)
        target = (project / rel).resolve()
        allowed = [project / "outputs", project / "inputs", project / "models"]
        if not any(inside(root, target) for root in allowed) or not target.is_file():
            return self.send_json({"error": "invalid file"}, 404)
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        size = target.stat().st_size
        start, end = 0, size - 1
        range_header = self.headers.get("Range")
        if range_header:
            m = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if m:
                if m.group(1):
                    start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), size - 1)
        length = end - start + 1
        self.send_response(206 if range_header else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if range_header:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with target.open("rb") as fh:
            fh.seek(start)
            remaining = length
            while remaining > 0:
                chunk = fh.read(min(1 << 20, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                remaining -= len(chunk)


def main() -> None:
    global LIVE_CFG
    cfg = load_config()
    LIVE_CFG = cfg
    Handler.cfg = cfg
    SUPERVISOR._init_from_config()
    port = int(os.environ.get("YUE2_STUDIO_PORT") or cfg.get("port") or 8787)
    threading.Thread(target=worker, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)

    def _handle_shutdown_signal(signum, _frame):
        # Guarantee zero orphan child AI processes when ai-music exits ("kalo ai-music mati semua mati")
        SUPERVISOR.shutdown_all()
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, _handle_shutdown_signal)
        except Exception:
            pass

    print(
        json.dumps(
            {
                "studio": str(STUDIO_DIR),
                "port": port,
                "project": cfg["project"],
                "active_engine": SUPERVISOR.active_engine_id,
                "engines": [a.id for a in REGISTRY.list_adapters()],
            }
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        SUPERVISOR.shutdown_all()
        server.server_close()


if __name__ == "__main__":
    main()
