"""Core Engine Plugin Architecture & Process Supervisor (stdlib only).

Every folder under `engines/<engine_id>/` (except folders starting with `_` or `.`)
with a `manifest.json` is automatically discovered at runtime.

An engine folder can either:
1. Provide a custom `adapter.py` exporting `create_adapter(manifest, studio_dir)` or
   a subclass of `EngineAdapter`, OR
2. Omit `adapter.py` and declare `"driver": "generic_cli"` or `"generic_http"` in
   `manifest.json`, allowing users to add new local AI audio models purely via JSON!

Zero-Orphan Lifecycle Guarantee ("kalo ai-music mati semua mati"):
- All background engine daemons and job subprocesses run in isolated POSIX process
  groups (`start_new_session=True`).
- `EngineSupervisor` enforces `max_active_engines` (default 1 on 24 GB unified memory):
  turning ON Engine B cleanly powers OFF Engine A first so RAM is freed immediately.
- `shutdown_all()` terminates all active engine daemons and active job process groups
  on `SIGINT`, `SIGTERM`, `SIGHUP`, and `atexit`.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable


def kill_process_group(proc: subprocess.Popen | None, grace_seconds: float = 3.0) -> None:
    """Terminate an entire POSIX process group spawned with start_new_session=True."""
    if proc is None:
        return
    pid = proc.pid
    if not pid:
        return
    try:
        if proc.poll() is not None:
            return
    except Exception:
        return

    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return
    except Exception:
        pgid = None

    # 1. Graceful SIGTERM to the entire process group
    try:
        if pgid and pgid > 1 and pgid != os.getpgid(0):
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except ProcessLookupError:
        return
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass

    deadline = time.time() + max(0.2, grace_seconds)
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        time.sleep(0.12)

    # 2. Force SIGKILL any surviving children in the group
    try:
        if pgid and pgid > 1 and pgid != os.getpgid(0):
            os.killpg(pgid, signal.SIGKILL)
        elif proc.poll() is None:
            proc.kill()
    except ProcessLookupError:
        pass
    except Exception:
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception:
            pass


class EngineAdapter:
    """Base interface for all AI Music / Audio Engine plugins."""

    def __init__(self, manifest: dict[str, Any], engine_dir: Path, studio_dir: Path) -> None:
        self.manifest = manifest
        self.engine_dir = engine_dir
        self.studio_dir = studio_dir
        self.id: str = str(manifest["id"])
        self.name: str = str(manifest.get("name") or self.id)
        self.short_name: str = str(manifest.get("short_name") or self.name)
        self.execution_mode: str = str(manifest.get("execution_mode") or "oneshot")
        self._daemon_proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._last_error: str | None = None
        self._service_url: str | None = None

    # --- Inspection & status ---
    def check_installed(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """Return {"installed": bool, "detail": str, "can_install": bool, ...}."""
        return {"installed": False, "detail": "Not configured", "can_install": False}

    def is_daemon_alive(self, cfg: dict[str, Any]) -> bool:
        """For 'service' engines, check whether the managed daemon is currently alive."""
        if self._daemon_proc is not None and self._daemon_proc.poll() is None:
            return True
        return False

    def service_info(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """Optional live runtime info when engine is ON (precision, readiness, port)."""
        return {}

    # --- Power ON / OFF lifecycle ---
    def start_service(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """Called when user toggles engine ON. Subclasses spawn daemon if execution_mode == 'service'."""
        self._last_error = None
        st = self.check_installed(cfg)
        return {
            "ok": True,
            "installed": bool(st.get("installed")),
            "detail": st.get("detail") or f"{self.name} armed",
        }

    def stop_service(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """Called when user toggles engine OFF or when ai-music shuts down."""
        with self._lock:
            proc = self._daemon_proc
            self._daemon_proc = None
        if proc is not None:
            kill_process_group(proc, grace_seconds=3.0)
        return {"ok": True}

    # --- Job building & execution ---
    def prepare_generate(self, cfg: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        """Validate payload, write request.json, and return job descriptor:
        {
          "output_name": str,
          "request": dict,
          "cmd": list[str] | None,   # if subprocess CLI job
          "cwd": str | None,
          "env": dict[str, str] | None,
          "runner": Callable[[dict], None] | None,  # if custom Python runner (e.g. HTTP streaming)
        }
        """
        raise NotImplementedError(f"Engine '{self.id}' does not support generate")

    def prepare_cover(self, cfg: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        raise ValueError(f"Engine '{self.name}' tidak mendukung mode Cover.")

    def prepare_transcribe(self, cfg: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        raise ValueError(f"Engine '{self.name}' tidak mendukung Transcribe.")

    def advance_progress(self, job: dict[str, Any], line: str) -> bool:
        """Optional custom stdout progress parser. Return True if handled."""
        return False

    # --- 1-Click Setup ---
    def setup_command(self, cfg: dict[str, Any]) -> tuple[list[str], dict[str, str]] | None:
        """Optional (cmd, env_overrides) for `/api/setup/install` with target == self.id."""
        setup_cfg = self.manifest.get("setup") or {}
        script = (setup_cfg.get("install_command") or "").strip()
        if not script:
            return None
        return (["/bin/bash", "-lc", script], {})

    # --- Serialization for UI ---
    def to_public_dict(self, cfg: dict[str, Any], power_state: str, is_active: bool) -> dict[str, Any]:
        install_info = self.check_installed(cfg)
        runtime_info = self.service_info(cfg) if power_state in ("on", "starting") else {}
        return {
            "id": self.id,
            "name": self.name,
            "short_name": self.short_name,
            "vendor": self.manifest.get("vendor") or "Local",
            "tagline": self.manifest.get("tagline") or "",
            "description": self.manifest.get("description") or "",
            "category": self.manifest.get("category") or "music",
            "execution_mode": self.execution_mode,
            "ram_estimate_gb": self.manifest.get("ram_estimate_gb"),
            "idle_ram_gb": self.manifest.get("idle_ram_gb", 0),
            "power": power_state,
            "active": is_active,
            "installed": bool(install_info.get("installed")),
            "install_detail": install_info.get("detail") or "",
            "can_install": bool(install_info.get("can_install")),
            "install_status": install_info,
            "runtime": runtime_info,
            "last_error": self._last_error,
            "capabilities": self.manifest.get("capabilities") or [],
            "ui_schema": self.manifest.get("ui_schema") or {},
            "presets": self.manifest.get("presets") or [],
            "license": self.manifest.get("license") or {},
            "order": int(self.manifest.get("order", 50)),
        }


class GenericCliEngineAdapter(EngineAdapter):
    """Manifest-only CLI adapter so new engines can be dropped into `engines/<id>/manifest.json`
    without writing Python code.

    Manifest `cli` config example:
    {
      "driver": "generic_cli",
      "cli": {
        "binary": "audiocpp-cli",
        "command_template": ["{binary}", "--prompt", "{style}", "--lyrics", "{lyrics}", "-o", "{output_flac}"]
      }
    }
    """

    def _resolve_binary(self) -> str:
        cli_cfg = self.manifest.get("cli") or {}
        binary = str(cli_cfg.get("binary") or "").strip()
        if not binary:
            return ""
        expanded = Path(binary).expanduser()
        if expanded.is_file() and os.access(expanded, os.X_OK):
            return str(expanded)
        search_path = os.pathsep.join([
            "/opt/homebrew/bin",
            str(Path.home() / ".local" / "bin"),
            "/usr/local/bin",
            os.environ.get("PATH", ""),
        ])
        return shutil.which(binary, path=search_path) or ""

    def check_installed(self, cfg: dict[str, Any]) -> dict[str, Any]:
        resolved = self._resolve_binary()
        cli_cfg = self.manifest.get("cli") or {}
        bin_name = cli_cfg.get("binary") or self.id
        setup_cfg = self.manifest.get("setup") or {}
        if resolved:
            return {
                "installed": True,
                "binary": resolved,
                "detail": f"CLI ready at {resolved}",
                "can_install": bool(setup_cfg.get("install_command")),
            }
        return {
            "installed": False,
            "binary": "",
            "detail": setup_cfg.get("missing_hint") or f"Binary '{bin_name}' belum ditemukan di PATH.",
            "can_install": bool(setup_cfg.get("install_command")),
        }

    def prepare_generate(self, cfg: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        binary = self._resolve_binary()
        if not binary:
            raise ValueError(f"Engine '{self.name}' belum terpasang. Buka Studio tools untuk instalasi.")
        style = str(payload.get("style") or "").strip()
        lyrics = str(payload.get("lyrics") or "").strip()
        instrumental = bool(payload.get("instrumental"))
        if not style:
            raise ValueError("Prompt deskripsi / style tidak boleh kosong.")

        project = Path(cfg["project"]).expanduser().resolve()
        raw_meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
        base_raw = str(payload.get("id") or raw_meta.get("title") or style.split(",")[0] or "track")
        base = re.sub(r"[^a-zA-Z0-9\-]+", "-", base_raw.lower()).strip("-")[:42] or "track"
        name, idx = base, 2
        while (project / "outputs" / name).exists() or (project / "requests" / f"{name}.json").exists():
            name = f"{base}-{idx}"
            idx += 1

        out_dir = project / "outputs" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_flac = out_dir / "audio.flac"
        lyrics_file = out_dir / "lyrics.txt"
        lyrics_file.write_text("" if instrumental else lyrics, encoding="utf-8")

        engine_params = payload.get("engine_params") if isinstance(payload.get("engine_params"), dict) else {}
        seed = int(payload.get("seed") or engine_params.get("seed") or 0)
        duration = int(engine_params.get("duration") or payload.get("duration") or 120)

        request_data = {
            "id": name,
            "engine": self.id,
            "engine_name": self.short_name,
            "style": style,
            "lyrics": "" if instrumental else lyrics,
            "instrumental": instrumental,
            "seed": seed,
            "engine_params": engine_params,
        }
        (out_dir / "request.json").write_text(
            json.dumps(request_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (project / "requests").mkdir(parents=True, exist_ok=True)
        (project / "requests" / f"{name}.json").write_text(
            json.dumps(request_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if raw_meta:
            (project / "requests" / f"{name}.meta.json").write_text(
                json.dumps(raw_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

        tokens = {
            "binary": binary,
            "style": style,
            "lyrics": "" if instrumental else lyrics,
            "lyrics_file": str(lyrics_file),
            "output_dir": str(out_dir),
            "output_flac": str(out_flac),
            "seed": str(seed),
            "duration": str(duration),
        }
        for k, v in engine_params.items():
            tokens[f"param_{k}"] = str(v)

        tmpl = (self.manifest.get("cli") or {}).get("command_template") or [
            "{binary}", "--prompt", "{style}", "-o", "{output_flac}"
        ]
        cmd = [str(part).format_map(_SafeFormatDict(tokens)) for part in tmpl]
        return {
            "output_name": name,
            "request": request_data,
            "cmd": cmd,
            "cwd": str(out_dir),
        }


class GenericHttpEngineAdapter(EngineAdapter):
    """Manifest-only HTTP adapter for custom local audio servers."""

    def _base_url(self) -> str:
        http_cfg = self.manifest.get("http") or {}
        return str(http_cfg.get("base_url") or "http://127.0.0.1:9880").rstrip("/")

    def check_installed(self, cfg: dict[str, Any]) -> dict[str, Any]:
        http_cfg = self.manifest.get("http") or {}
        start_cmd = str(http_cfg.get("start_command") or "").strip()
        health_path = str(http_cfg.get("health_path") or "/health")
        reachable = self._ping(health_path)
        return {
            "installed": bool(reachable or start_cmd),
            "reachable": reachable,
            "base_url": self._base_url(),
            "detail": f"HTTP endpoint {self._base_url()} ({'online' if reachable else 'offline'})",
            "can_install": bool((self.manifest.get("setup") or {}).get("install_command")),
        }

    def _ping(self, path: str = "/health") -> bool:
        try:
            req = urllib.request.Request(self._base_url() + path, headers={"User-Agent": "AIMusicStudio/2.0"})
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                return 200 <= resp.status < 500
        except Exception:
            return False

    def is_daemon_alive(self, cfg: dict[str, Any]) -> bool:
        http_cfg = self.manifest.get("http") or {}
        return super().is_daemon_alive(cfg) or self._ping(str(http_cfg.get("health_path") or "/health"))

    def start_service(self, cfg: dict[str, Any]) -> dict[str, Any]:
        http_cfg = self.manifest.get("http") or {}
        health_path = str(http_cfg.get("health_path") or "/health")
        if self._ping(health_path):
            return {"ok": True, "detail": f"Connected to {self._base_url()}"}
        start_cmd = str(http_cfg.get("start_command") or "").strip()
        if not start_cmd:
            raise ValueError(f"Service '{self.name}' belum berjalan di {self._base_url()}.")
        with self._lock:
            self._daemon_proc = subprocess.Popen(
                ["/bin/bash", "-lc", start_cmd],
                cwd=str(self.studio_dir),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        deadline = time.time() + float(http_cfg.get("startup_timeout_sec") or 30.0)
        while time.time() < deadline:
            if self._ping(health_path):
                return {"ok": True, "detail": f"Started {self.name} at {self._base_url()}"}
            if self._daemon_proc and self._daemon_proc.poll() is not None:
                break
            time.sleep(0.4)
        self.stop_service(cfg)
        raise RuntimeError(f"Gagal menghidupkan service {self.name} di {self._base_url()}.")


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return ""


class EngineRegistry:
    """Discovers and loads engine plugins from `engines/<id>/manifest.json`."""

    def __init__(self, studio_dir: Path) -> None:
        self.studio_dir = studio_dir
        self.engines_root = studio_dir / "engines"
        self._adapters: dict[str, EngineAdapter] = {}
        self._lock = threading.Lock()
        self.reload()

    def reload(self) -> list[EngineAdapter]:
        discovered: dict[str, EngineAdapter] = {}
        if self.engines_root.is_dir():
            for folder in sorted(self.engines_root.iterdir()):
                if not folder.is_dir() or folder.name.startswith(("_", ".")):
                    continue
                manifest_path = folder / "manifest.json"
                if not manifest_path.is_file():
                    continue
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    engine_id = str(manifest.get("id") or folder.name).strip()
                    manifest["id"] = engine_id
                    adapter = self._load_adapter(manifest, folder)
                    discovered[engine_id] = adapter
                except Exception as exc:
                    print(f"[EngineRegistry] Failed to load {folder.name}: {exc}", flush=True)

        with self._lock:
            # Preserve existing live adapter instances (so running daemon procs are not lost on reload!)
            merged: dict[str, EngineAdapter] = {}
            for eid, new_adapter in discovered.items():
                old = self._adapters.get(eid)
                if old is not None and type(old).__name__ == type(new_adapter).__name__:
                    old.manifest = new_adapter.manifest
                    old.name = new_adapter.name
                    old.short_name = new_adapter.short_name
                    merged[eid] = old
                else:
                    merged[eid] = new_adapter
            self._adapters = merged
        return self.list_adapters()

    def _load_adapter(self, manifest: dict[str, Any], folder: Path) -> EngineAdapter:
        adapter_py = folder / "adapter.py"
        if adapter_py.is_file():
            mod_name = f"ams_engine_{manifest['id']}"
            spec = importlib.util.spec_from_file_location(mod_name, str(adapter_py))
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                if hasattr(module, "create_adapter"):
                    return module.create_adapter(manifest, folder, self.studio_dir)
                for attr in vars(module).values():
                    if isinstance(attr, type) and issubclass(attr, EngineAdapter) and attr is not EngineAdapter:
                        return attr(manifest, folder, self.studio_dir)

        driver = str(manifest.get("driver") or "generic_cli").strip().lower()
        if driver == "generic_http":
            return GenericHttpEngineAdapter(manifest, folder, self.studio_dir)
        return GenericCliEngineAdapter(manifest, folder, self.studio_dir)

    def get(self, engine_id: str) -> EngineAdapter | None:
        with self._lock:
            return self._adapters.get(engine_id)

    def list_adapters(self) -> list[EngineAdapter]:
        with self._lock:
            items = list(self._adapters.values())
        return sorted(items, key=lambda a: (int(a.manifest.get("order", 50)), a.name.lower()))


class EngineSupervisor:
    """Owns engine ON/OFF state, mutual exclusion on 24 GB RAM, and zero-orphan cleanup."""

    def __init__(
        self,
        registry: EngineRegistry,
        cfg_getter: Callable[[], dict[str, Any]],
        cfg_saver: Callable[[dict[str, Any]], dict[str, Any]],
        busy_job_checker: Callable[[], str | None],
        cancel_all_jobs: Callable[[], None],
    ) -> None:
        self.registry = registry
        self._get_cfg = cfg_getter
        self._save_cfg = cfg_saver
        self._busy_job_checker = busy_job_checker
        self._cancel_all_jobs = cancel_all_jobs
        self._lock = threading.RLock()
        self._power_states: dict[str, str] = {}
        self._active_engine_id: str | None = None
        self._shutting_down = False
        self._init_from_config()

    def _init_from_config(self) -> None:
        cfg = self._get_cfg()
        preferred = cfg.get("active_engine")
        adapters = self.registry.list_adapters()
        for ad in adapters:
            self._power_states[ad.id] = "off"

        # If preferred is explicitly "" or None (user left all engines OFF), stay OFF (0 GB idle).
        if preferred == "" or preferred is None and "active_engine" in cfg:
            self._active_engine_id = None
            return

        target_id = str(preferred or "yue2")
        target = self.registry.get(target_id)
        if target is None and adapters:
            target = adapters[0]

        if target is not None:
            # For oneshot engines (e.g. yue2), arming ON at startup uses 0 GB idle RAM and keeps UX ready.
            # For service daemons (e.g. ace_flash), only auto-start if auto_start_service is enabled,
            # otherwise keep state "off" until user toggles ON so launching ai-music never hogs 17 GB RAM unexpectedly!
            if target.execution_mode == "oneshot" or cfg.get("auto_start_service", False):
                self._power_states[target.id] = "on"
                self._active_engine_id = target.id
            else:
                self._active_engine_id = None

    @property
    def active_engine_id(self) -> str | None:
        with self._lock:
            return self._active_engine_id

    def get_active_adapter(self) -> EngineAdapter | None:
        with self._lock:
            if not self._active_engine_id:
                return None
            ad = self.registry.get(self._active_engine_id)
            if ad is None or self._power_states.get(ad.id) != "on":
                return None
            return ad

    def power_state(self, engine_id: str, cfg: dict[str, Any] | None = None) -> str:
        with self._lock:
            state = self._power_states.get(engine_id, "off")
        ad = self.registry.get(engine_id)
        if ad and state == "on" and ad.execution_mode == "service":
            if not ad.is_daemon_alive(cfg or self._get_cfg()):
                with self._lock:
                    self._power_states[engine_id] = "off"
                    if self._active_engine_id == engine_id:
                        self._active_engine_id = None
                return "off"
        return state

    def snapshot(self, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
        cur_cfg = cfg or self._get_cfg()
        adapters = self.registry.list_adapters()
        engines_out = []
        for ad in adapters:
            pstate = self.power_state(ad.id, cur_cfg)
            is_act = (self.active_engine_id == ad.id) and (pstate == "on")
            engines_out.append(ad.to_public_dict(cur_cfg, pstate, is_act))
        return {
            "active_engine": self.active_engine_id,
            "max_active_engines": int(cur_cfg.get("max_active_engines") or 1),
            "engines": engines_out,
        }

    def toggle_engine(self, engine_id: str, turn_on: bool, force: bool = False) -> dict[str, Any]:
        ad = self.registry.get(engine_id)
        if ad is None:
            raise ValueError(f"Engine '{engine_id}' tidak ditemukan di registry.")

        busy_job = self._busy_job_checker()
        if busy_job and not force:
            raise ValueError("Ada proses generate yang sedang berjalan. Batalkan atau tunggu selesai sebelum mematikan/mengganti engine.")

        cfg = self._get_cfg()
        max_active = max(1, int(cfg.get("max_active_engines") or 1))

        if not turn_on:
            if busy_job and force:
                self._cancel_all_jobs()
            with self._lock:
                self._power_states[engine_id] = "stopping"
            try:
                ad.stop_service(cfg)
            finally:
                with self._lock:
                    self._power_states[engine_id] = "off"
                    if self._active_engine_id == engine_id:
                        # Fall back to any other engine that is still ON, else None (0 GB idle)
                        other_on = next(
                            (k for k, v in self._power_states.items() if k != engine_id and v == "on"),
                            None,
                        )
                        self._active_engine_id = other_on
            self._persist_active_engine()
            return self.snapshot(cfg)

        # Enforce mutual exclusion ONLY among persistent `service` daemons that hold idle RAM!
        # Oneshot CLI engines (0 GB idle RAM) can be enabled simultaneously in `/settings` so the user
        # can freely select among enabled engines in Create without triggering unexpected ON/OFF toggles.
        if ad.execution_mode == "service":
            with self._lock:
                service_on = [
                    k for k, v in self._power_states.items()
                    if v in ("on", "starting") and k != engine_id
                    and (self.registry.get(k) is not None and self.registry.get(k).execution_mode == "service")
                ]
            while len(service_on) >= max_active:
                victim_id = service_on.pop(0)
                victim = self.registry.get(victim_id)
                with self._lock:
                    self._power_states[victim_id] = "stopping"
                if victim is not None:
                    try:
                        victim.stop_service(cfg)
                    except Exception:
                        pass
                with self._lock:
                    self._power_states[victim_id] = "off"

        with self._lock:
            self._power_states[engine_id] = "starting"
        try:
            ad.start_service(cfg)
        except Exception as exc:
            ad._last_error = str(exc)
            with self._lock:
                self._power_states[engine_id] = "off"
                if self._active_engine_id == engine_id:
                    self._active_engine_id = None
            raise ValueError(str(exc)) from exc

        with self._lock:
            self._power_states[engine_id] = "on"
            self._active_engine_id = engine_id
        self._persist_active_engine()
        return self.snapshot(cfg)

    def select_active_engine(self, engine_id: str) -> dict[str, Any]:
        """Switch active workspace among engines that are ALREADY powered ON in /settings (never auto-powers ON an OFF engine)."""
        ad = self.registry.get(engine_id)
        if ad is None:
            raise ValueError(f"Engine '{engine_id}' tidak ditemukan.")
        cfg = self._get_cfg()
        if self.power_state(engine_id, cfg) != "on":
            raise ValueError(f"Engine '{ad.name}' sedang OFF. Hidupkan terlebih dahulu di halaman Studio tools (/settings).")
        with self._lock:
            self._active_engine_id = engine_id
        self._persist_active_engine()
        return self.snapshot(cfg)

    def _persist_active_engine(self) -> None:
        try:
            cfg = dict(self._get_cfg())
            cfg["active_engine"] = self._active_engine_id or ""
            self._save_cfg(cfg)
        except Exception:
            pass

    def register_custom_engine(self, manifest_payload: dict[str, Any]) -> dict[str, Any]:
        """Allow registering a new custom CLI/HTTP engine plugin directly from Studio Tools."""
        raw_id = str(manifest_payload.get("id") or manifest_payload.get("name") or "").strip().lower()
        clean_id = re.sub(r"[^a-z0-9_]+", "_", raw_id).strip("_")
        if not clean_id or clean_id in ("yue2", "ace_flash") or clean_id.startswith("_"):
            raise ValueError("Engine ID tidak valid atau bentrok dengan engine bawaan. Gunakan huruf kecil/angka, contoh: ace_step atau kokoro_tts.")
        name = str(manifest_payload.get("name") or "").strip()
        if not name:
            raise ValueError("Nama engine tidak boleh kosong.")
        driver = str(manifest_payload.get("driver") or "generic_cli").strip().lower()
        if driver not in ("generic_cli", "generic_http"):
            raise ValueError("Driver harus generic_cli atau generic_http.")

        folder = self.registry.engines_root / clean_id
        folder.mkdir(parents=True, exist_ok=True)

        manifest = {
            "id": clean_id,
            "name": name,
            "short_name": str(manifest_payload.get("short_name") or name[:18]).strip(),
            "vendor": str(manifest_payload.get("vendor") or "Custom Local").strip(),
            "tagline": str(manifest_payload.get("tagline") or f"{name} · Local Custom Engine").strip(),
            "description": str(manifest_payload.get("description") or "Custom engine plugin registered via Studio Tools.").strip(),
            "category": str(manifest_payload.get("category") or "music").strip(),
            "driver": driver,
            "execution_mode": "service" if driver == "generic_http" else "oneshot",
            "ram_estimate_gb": float(manifest_payload.get("ram_estimate_gb") or 8.0),
            "idle_ram_gb": float(manifest_payload.get("idle_ram_gb") or (4.0 if driver == "generic_http" else 0.0)),
            "order": int(manifest_payload.get("order") or 80),
            "capabilities": manifest_payload.get("capabilities") or ["lyrics", "instrumental", "custom_plugin"],
            "ui_schema": manifest_payload.get("ui_schema") or {
                "style_label": "Prompt / Description",
                "style_placeholder": "Describe the sound, instruments, mood, or voice...",
                "style_hint": "Passed to your custom engine via {style}.",
                "fields": [
                    {
                        "key": "duration",
                        "label": "Duration (sec)",
                        "type": "number",
                        "default": 60,
                        "min": 5,
                        "max": 600,
                    }
                ],
            },
            "presets": manifest_payload.get("presets") or [],
            "license": manifest_payload.get("license") or {},
        }
        if driver == "generic_cli":
            binary = str(manifest_payload.get("binary") or "").strip()
            if not binary:
                raise ValueError("Path atau nama binary CLI wajib diisi untuk generic_cli.")
            raw_args = manifest_payload.get("command_template")
            if isinstance(raw_args, list) and raw_args:
                tmpl = [str(x) for x in raw_args]
            else:
                tmpl = ["{binary}", "--prompt", "{style}", "--lyrics-file", "{lyrics_file}", "--duration", "{duration}", "--seed", "{seed}", "-o", "{output_flac}"]
            manifest["cli"] = {"binary": binary, "command_template": tmpl}
        else:
            base_url = str(manifest_payload.get("base_url") or "http://127.0.0.1:9880").strip()
            start_cmd = str(manifest_payload.get("start_command") or "").strip()
            manifest["http"] = {
                "base_url": base_url,
                "health_path": str(manifest_payload.get("health_path") or "/health").strip(),
                "start_command": start_cmd,
            }

        install_cmd = str(manifest_payload.get("install_command") or "").strip()
        if install_cmd:
            manifest["setup"] = {"install_command": install_cmd}

        (folder / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        self.registry.reload()
        with self._lock:
            self._power_states.setdefault(clean_id, "off")
        return self.snapshot()

    def shutdown_all(self) -> None:
        """Terminate EVERY running job and EVERY active engine daemon immediately."""
        with self._lock:
            if self._shutting_down:
                return
            self._shutting_down = True
        try:
            self._cancel_all_jobs()
        except Exception:
            pass
        cfg = self._get_cfg()
        for ad in self.registry.list_adapters():
            try:
                ad.stop_service(cfg)
            except Exception:
                pass
            with self._lock:
                self._power_states[ad.id] = "off"
        with self._lock:
            self._active_engine_id = None
