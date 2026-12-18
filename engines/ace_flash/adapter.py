"""ACE-Music-V1-Flash Engine Plugin Adapter (stdlib only).

Integrates `ACE-Music/ACE-Music-V1-Flash` (`acemusic` Rust service + MLX Python workers)
into AI Music Studio with strict process ownership:

- Toggling ON starts the `acemusic` HTTP service on `127.0.0.1:23765` inside an isolated
  process group (`start_new_session=True`), configured with `--bits 4 --staged` by default
  on 24 GB Apple Silicon Macs so peak memory stays comfortable.
- Toggling OFF (or exiting `ai-music`) calls `POST /api/shutdown` AND terminates the
  managed process group (`kill_process_group`), ensuring zero orphan `acemusic` or Python
  worker processes remain in RAM ("kalo ai-music mati semua mati").
- Generated songs are saved directly into `outputs/<name>/audio.flac` (+ `score.abc`,
  `request.json`, `result.json`, `metadata.json`) so Unified Library, Global Audio Player,
  Demucs Stems, and Studio DAW work identically across YuE2 and ACE Flash!
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from engines.base import EngineAdapter, kill_process_group

META_KEYS = ("title", "artist", "lyricist", "composer", "album", "genre", "year", "notes")
DEFAULT_PORT = 23765


def _slug(text: str, fallback: str = "song") -> str:
    base = re.sub(r"[^a-zA-Z0-9\-]+", "-", (text or "").strip().lower()).strip("-")
    base = re.sub(r"-{2,}", "-", base)[:42].strip("-")
    return base or fallback


def _unique_id(project: Path, base: str) -> str:
    candidate, n = base, 2
    while (project / "outputs" / candidate).exists() or (project / "requests" / f"{candidate}.json").exists():
        candidate = f"{base}-{n}"
        n += 1
    return candidate


class AceFlashEngineAdapter(EngineAdapter):
    """Managed service adapter for ACE-Music-V1-Flash."""

    def __init__(self, manifest: dict[str, Any], engine_dir: Path, studio_dir: Path) -> None:
        super().__init__(manifest, engine_dir, studio_dir)
        self._port = DEFAULT_PORT
        self._active_session_id: str | None = None

    def _find_binary(self) -> str:
        home = Path.home()
        candidates = [
            home / ".local" / "bin" / "acemusic",
            home / ".acemusic" / "bin" / "acemusic",
            Path("/opt/homebrew/bin/acemusic"),
            Path("/usr/local/bin/acemusic"),
        ]
        for c in candidates:
            if c.is_file() and os.access(c, os.X_OK):
                return str(c)
        search_path = os.pathsep.join([
            str(home / ".local" / "bin"),
            str(home / ".acemusic" / "bin"),
            "/opt/homebrew/bin",
            "/usr/local/bin",
            os.environ.get("PATH", ""),
        ])
        return shutil.which("acemusic", path=search_path) or ""

    def _models_dir(self, cfg: dict[str, Any]) -> Path:
        custom = cfg.get("ace_flash_models")
        if custom:
            return Path(str(custom)).expanduser().resolve()
        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            return Path(hf_home).expanduser().resolve() / "acemusic"
        return Path.home() / "local-ai" / "models" / "acemusic"

    def _base_url(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    def _api_call(self, path: str, body: dict[str, Any] | None = None, timeout: float = 4.0) -> dict[str, Any]:
        url = self._base_url() + path
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Host": f"127.0.0.1:{self._port}"}
        if data is not None:
            headers["Content-Type"] = "application/json; charset=utf-8"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw else {}

    def _is_http_alive(self) -> bool:
        try:
            ident = self._api_call("/api/identity", timeout=1.2)
            return ident.get("service") == "acemusic"
        except Exception:
            return False

    def check_installed(self, cfg: dict[str, Any]) -> dict[str, Any]:
        binary = self._find_binary()
        models_dir = self._models_dir(cfg)
        curl_ok = bool(shutil.which("curl") or Path("/usr/bin/curl").is_file())
        if not binary:
            return {
                "installed": False,
                "cli_ok": False,
                "models_ok": False,
                "binary": "",
                "models_dir": str(models_dir),
                "can_install": curl_ok,
                "detail": "ACE-Music-V1-Flash belum terpasang. Klik Install di Studio tools (sekitar 13 GB model MLX).",
            }
        has_weights = models_dir.is_dir() and any(models_dir.iterdir())
        # Also check default ~/.local/share/acemusic or ~/.cache/acemusic if user installed via CLI
        if not has_weights:
            for alt in (
                Path.home() / ".local" / "share" / "acemusic" / "models",
                Path.home() / "Library" / "Application Support" / "acemusic" / "models",
                Path.home() / ".cache" / "acemusic",
            ):
                if alt.is_dir() and any(alt.iterdir()):
                    has_weights = True
                    models_dir = alt
                    break
        return {
            "installed": True,
            "cli_ok": True,
            "models_ok": has_weights,
            "binary": binary,
            "models_dir": str(models_dir),
            "can_install": curl_ok,
            "detail": (
                f"CLI & weights ready ({binary})"
                if has_weights
                else f"CLI installed ({binary}); weights download on first setup/run"
            ),
        }

    def is_daemon_alive(self, cfg: dict[str, Any]) -> bool:
        if self._daemon_proc is not None and self._daemon_proc.poll() is None:
            return True
        return self._is_http_alive()

    def service_info(self, cfg: dict[str, Any]) -> dict[str, Any]:
        if not self._is_http_alive():
            return {"readiness": "offline", "port": self._port}
        try:
            info = self._api_call("/api/info", timeout=1.5)
            return {
                "readiness": info.get("readiness", "unknown"),
                "busy": info.get("busy", False),
                "precision": info.get("flash_precision", "4-bit"),
                "lm_backend": info.get("lm_backend", "mlx"),
                "audio_backend": info.get("audio_backend", "mlx"),
                "port": self._port,
            }
        except Exception:
            return {"readiness": "warming", "port": self._port}

    def start_service(self, cfg: dict[str, Any]) -> dict[str, Any]:
        self._last_error = None
        binary = self._find_binary()
        if not binary:
            raise ValueError(
                "ACE-Music-V1-Flash belum terpasang di Mac ini. Buka Studio tools lalu klik 'Install ACE Flash' terlebih dahulu."
            )
        if self._is_http_alive():
            return {"ok": True, "detail": f"ACE Flash active on {self._base_url()}"}

        project = Path(cfg["project"]).expanduser().resolve()
        ace_work_out = project / "outputs" / ".ace_sessions"
        ace_work_out.mkdir(parents=True, exist_ok=True)
        models_dir = self._models_dir(cfg)

        bits = str(cfg.get("ace_flash_bits") or "4")
        # Run foreground `acemusic serve` inside our own process group so `server.py` owns 100% of its lifecycle!
        cmd = [
            binary,
            "serve",
            "--port",
            str(self._port),
            "--out",
            str(ace_work_out),
            "--bits",
            bits,
        ]
        if models_dir.is_dir() and any(models_dir.iterdir()):
            cmd += ["--models", str(models_dir)]
        # On 24 GB unified memory, `--staged` runs the LM to completion before DiT/VAE loads if needed
        if float(cfg.get("memory_budget_gib") or 20) <= 22:
            cmd.append("--staged")

        env = os.environ.copy()
        env["PATH"] = f"/opt/homebrew/bin:{Path.home() / '.local' / 'bin'}:{env.get('PATH', '')}"
        env["NO_COLOR"] = "1"

        with self._lock:
            self._daemon_proc = subprocess.Popen(
                cmd,
                cwd=str(self.studio_dir),
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )

        # Wait briefly for the Rust HTTP service socket to accept connections (models continue warming asynchronously)
        deadline = time.time() + 12.0
        while time.time() < deadline:
            if self._is_http_alive():
                return {"ok": True, "detail": f"ACE Flash service started on {self._base_url()}"}
            if self._daemon_proc and self._daemon_proc.poll() is not None:
                break
            time.sleep(0.3)

        # Fallback if `acemusic` CLI uses `service start` subcommand in this version
        kill_process_group(self._daemon_proc, grace_seconds=1.0)
        with self._lock:
            self._daemon_proc = None

        fallback_cmd = [binary, "service", "start", "--port", str(self._port), "--out", str(ace_work_out), "--bits", bits]
        if models_dir.is_dir() and any(models_dir.iterdir()):
            fallback_cmd += ["--models", str(models_dir)]
        subprocess.run(fallback_cmd, env=env, capture_output=True, text=True, timeout=20)
        if self._is_http_alive():
            return {"ok": True, "detail": f"ACE Flash service started on {self._base_url()}"}
        raise RuntimeError("Gagal menghidupkan service ACE Flash. Pastikan 'acemusic download' sudah selesai di Studio tools.")

    def stop_service(self, cfg: dict[str, Any]) -> dict[str, Any]:
        # 1. Ask ACE HTTP service to shut down cleanly and release MLX model workers
        if self._is_http_alive():
            try:
                self._api_call("/api/shutdown", body={}, timeout=2.5)
            except Exception:
                pass
        # 2. Also invoke `acemusic service stop` if binary exists and service was backgrounded
        binary = self._find_binary()
        if binary and self._is_http_alive():
            try:
                env = os.environ.copy()
                env["ACEMUSIC_HOST"] = self._base_url()
                subprocess.run([binary, "service", "stop"], env=env, capture_output=True, timeout=4)
            except Exception:
                pass
        # 3. Hard-kill our managed process group so zero orphan Python/MLX workers can survive
        with self._lock:
            proc = self._daemon_proc
            self._daemon_proc = None
        if proc is not None:
            kill_process_group(proc, grace_seconds=2.5)
        return {"ok": True}

    def prepare_generate(self, cfg: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        binary = self._find_binary()
        if not binary:
            raise ValueError("ACE-Music-V1-Flash belum terpasang. Buka Studio tools untuk instalasi 1-klik.")

        caption = (payload.get("style") or "").strip()
        lyrics = (payload.get("lyrics") or "").strip()
        instrumental = bool(payload.get("instrumental"))
        if not caption:
            raise ValueError("Description (Caption) tidak boleh kosong.")

        project = Path(cfg["project"]).expanduser().resolve()
        raw_meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
        meta_title = str(raw_meta.get("title") or "").strip()
        base = _slug(payload.get("id") or meta_title or caption.split(",")[0], "ace-song")
        name = _unique_id(project, base)

        engine_params = payload.get("engine_params") if isinstance(payload.get("engine_params"), dict) else {}
        output_target = str(engine_params.get("output_target") or "score_audio")
        duration_val = int(engine_params.get("duration") or 0)
        language = str(engine_params.get("language") or "auto").strip()
        bits = int(engine_params.get("bits") or cfg.get("ace_flash_bits") or 4)
        bpm_raw = str(engine_params.get("bpm") or "").strip()
        key_raw = str(engine_params.get("keyscale") or "").strip()
        seed = int(payload.get("seed") if payload.get("seed") is not None else 0)

        want_abc = output_target in ("score_audio", "score")
        want_music = output_target != "score"

        session_body: dict[str, Any] = {
            "caption": caption,
            "lyrics": "" if instrumental else lyrics,
            "abc": want_abc,
            "music": want_music,
            "streaming": True,
        }
        if duration_val > 0:
            session_body["duration"] = duration_val
        if seed > 0:
            session_body["seed"] = seed
        if language and language != "auto":
            session_body["language"] = language
        if bpm_raw:
            try:
                session_body["bpm"] = int(float(bpm_raw))
            except ValueError:
                pass
        if key_raw:
            session_body["keyscale"] = key_raw

        request_record: dict[str, Any] = {
            "id": name,
            "engine": self.id,
            "engine_name": self.short_name,
            "style": caption,
            "lyrics": "" if instrumental else lyrics,
            "instrumental": instrumental,
            "cot": output_target,
            "seed": seed,
            "engine_params": {
                "output_target": output_target,
                "duration": duration_val,
                "language": language,
                "bits": bits,
                "bpm": bpm_raw,
                "keyscale": key_raw,
            },
        }

        out_dir = project / "outputs" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "request.json").write_text(
            json.dumps(request_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        req_dir = project / "requests"
        req_dir.mkdir(parents=True, exist_ok=True)
        (req_dir / f"{name}.json").write_text(
            json.dumps(request_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if raw_meta and any(str(raw_meta.get(k) or "").strip() for k in META_KEYS):
            clean_meta = {
                k: str(raw_meta.get(k) or "").strip()[: (2000 if k == "notes" else 200)]
                for k in META_KEYS
                if str(raw_meta.get(k) or "").strip()
            }
            (req_dir / f"{name}.meta.json").write_text(
                json.dumps(clean_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

        def _runner(job: dict[str, Any]) -> None:
            self._execute_ace_session(cfg, job, out_dir, session_body, bits)

        return {
            "output_name": name,
            "request": request_record,
            "cmd": None,
            "runner": _runner,
        }

    def _execute_ace_session(
        self,
        cfg: dict[str, Any],
        job: dict[str, Any],
        out_dir: Path,
        session_body: dict[str, Any],
        bits: int,
    ) -> None:
        def _log(msg: str) -> None:
            job["log"].append(msg)
            if len(job["log"]) > 600:
                del job["log"][:200]

        # Ensure service is running
        if not self._is_http_alive():
            job["phase"] = "starting ACE Flash service"
            job["progress"] = 0.04
            _log("Starting ACE-Music-V1-Flash local MLX service...")
            cfg_with_bits = dict(cfg)
            cfg_with_bits["ace_flash_bits"] = bits
            self.start_service(cfg_with_bits)

        # Wait until readiness == "ready" (models finish warming up)
        job["phase"] = "warming up MLX models"
        job["progress"] = 0.08
        warm_deadline = time.time() + 300.0
        while time.time() < warm_deadline:
            if job.get("state") == "cancelled":
                return
            info = self._api_call("/api/info", timeout=3.0)
            readiness = info.get("readiness")
            if readiness == "cold":
                self._api_call("/api/model/wake", body={}, timeout=3.0)
            elif readiness == "ready":
                _log(
                    f"ACE Flash ready · LM: {info.get('lm_backend', 'mlx')} ({info.get('flash_precision', '4-bit')}) · Audio: {info.get('audio_backend', 'mlx')}"
                )
                break
            elif readiness == "failed":
                raise RuntimeError("ACE Flash gagal memuat model (cek kapasitas RAM atau jalankan acemusic download).")
            time.sleep(1.2)
        else:
            raise RuntimeError("Timeout menunggu ACE Flash memuat model ke unified memory.")

        # Start generation session
        job["phase"] = "planning song"
        job["progress"] = 0.14
        _log(f"Creating ACE Flash session: {session_body.get('caption', '')[:90]}")
        created = self._api_call("/api/sessions", body=session_body, timeout=15.0)
        sid = str(created.get("id") or "")
        if not sid:
            raise RuntimeError(f"Respons session ACE Flash tidak valid: {created}")
        self._active_session_id = sid
        resolved_opts = created.get("options") or {}
        if resolved_opts.get("seed") is not None:
            try:
                rq_file = out_dir / "request.json"
                rq_data = json.loads(rq_file.read_text(encoding="utf-8"))
                rq_data["seed"] = resolved_opts["seed"]
                rq_file.write_text(json.dumps(rq_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            except Exception:
                pass

        seen_seq = 0
        planned_sec = float(session_body.get("duration") or 150.0)
        generated_sec = 0.0
        try:
            while True:
                if job.get("state") == "cancelled":
                    try:
                        self._api_call(f"/api/sessions/{sid}/stop", body={}, timeout=3.0)
                    except Exception:
                        pass
                    return

                page = self._api_call(f"/api/sessions/{sid}/events?since={seen_seq}", timeout=8.0)
                for ev in page.get("events") or []:
                    seen_seq = max(seen_seq, int(ev.get("seq") or 0))
                    etype = ev.get("event")
                    if etype == "metadata":
                        cond = (ev.get("metadata") or {}).get("condition") or ev.get("plan") or {}
                        if cond.get("duration"):
                            planned_sec = max(10.0, float(cond["duration"]))
                        plan_bits = [
                            f"BPM {cond['bpm']}" if cond.get("bpm") else "",
                            str(cond.get("keyscale") or ""),
                            f"{cond['duration']}s" if cond.get("duration") else "",
                            f"lang={cond['language']}" if cond.get("language") else "",
                        ]
                        summary = " · ".join(x for x in plan_bits if x)
                        if summary:
                            _log(f"Plan: {summary}")
                        job["phase"] = "writing score & tokens"
                        job["progress"] = max(job["progress"], 0.24)
                    elif etype == "abc" or etype == "score":
                        job["phase"] = "writing ABC musical score"
                        job["progress"] = max(job["progress"], 0.32)
                        abc_txt = ev.get("abc") or ev.get("text")
                        if isinstance(abc_txt, str) and abc_txt.strip():
                            (out_dir / "score.abc").write_text(abc_txt, encoding="utf-8")
                    elif etype == "audio":
                        end_samples = float(ev.get("end") or 0.0)
                        generated_sec = end_samples / 48000.0
                        ratio = min(1.0, generated_sec / max(15.0, planned_sec))
                        job["phase"] = f"streaming audio ({generated_sec:.0f}s)"
                        job["progress"] = max(job["progress"], min(0.95, 0.36 + 0.58 * ratio))
                        _log(f"Rendered {generated_sec:.1f} s of 48 kHz stereo audio")
                    elif etype == "error":
                        err_msg = str(ev.get("message") or ev.get("error") or "ACE Flash generation error")
                        _log(f"ERROR: {err_msg}")

                status = str(page.get("status") or "")
                if status == "complete":
                    break
                if status in ("failed", "stopped"):
                    raise RuntimeError(f"ACE Flash session berakhir dengan status '{status}'.")
                time.sleep(1.0)

            # Download 48 kHz FLAC into outputs/<name>/audio.flac
            if session_body.get("music", True):
                job["phase"] = "saving 48 kHz FLAC"
                job["progress"] = 0.97
                flac_req = urllib.request.Request(
                    f"{self._base_url()}/api/sessions/{sid}/flac",
                    headers={"Host": f"127.0.0.1:{self._port}"},
                )
                with urllib.request.urlopen(flac_req, timeout=30.0) as resp:
                    (out_dir / "audio.flac").write_bytes(resp.read())

            # Fetch ABC score if generated and not already saved from events
            if session_body.get("abc") and not (out_dir / "score.abc").is_file():
                try:
                    sc = self._api_call(f"/api/sessions/{sid}/score", body={}, timeout=10.0)
                    if sc.get("abc"):
                        (out_dir / "score.abc").write_text(str(sc["abc"]), encoding="utf-8")
                except Exception:
                    pass

            elapsed = round(time.time() - (job.get("started") or time.time()), 2)
            result_meta = {
                "status": "complete",
                "engine": self.id,
                "session_id": sid,
                "audio_seconds": round(generated_sec, 3) if generated_sec else None,
                "elapsed_seconds": elapsed,
            }
            (out_dir / "result.json").write_text(
                json.dumps(result_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            _log(f"Saved {out_dir / 'audio.flac'}")
        finally:
            self._active_session_id = None

    def setup_command(self, cfg: dict[str, Any]) -> tuple[list[str], dict[str, str]] | None:
        models_dir = self._models_dir(cfg)
        models_dir.mkdir(parents=True, exist_ok=True)
        script = (
            'set -e; '
            'export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"; '
            'echo "== Installing ACE-Music-V1-Flash CLI & MLX runtime =="; '
            'curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.sh | sh; '
            f'if command -v acemusic >/dev/null 2>&1; then '
            f'  acemusic setup && acemusic download --models "{models_dir}" --precision int4; '
            'fi'
        )
        return (["/bin/bash", "-lc", script], {"HF_HOME": str(Path.home() / "local-ai" / "models")})


def create_adapter(manifest: dict[str, Any], folder: Path, studio_dir: Path) -> EngineAdapter:
    return AceFlashEngineAdapter(manifest, folder, studio_dir)
