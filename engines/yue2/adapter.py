"""YuE2 (mlx-Yue) Engine Plugin Adapter."""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from engines.base import EngineAdapter

META_KEYS = ("title", "artist", "lyricist", "composer", "album", "genre", "year", "notes")
TOOL_DIRS = (
    "/opt/homebrew/bin",
    "/opt/homebrew/opt/ffmpeg-full/bin",
    "/usr/local/bin",
    "/opt/homebrew/sbin",
    "/usr/local/sbin",
)
PROGRESS_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s+steps?\s*\((\d+)%\)")


def _project_dir(cfg: dict[str, Any]) -> Path:
    return Path(cfg["project"]).expanduser().resolve()


def _venv_bin(project: Path, name: str) -> Path:
    return project / ".venv" / "bin" / name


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


def _inside(root: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(root.resolve())
        return True
    except Exception:
        return False


def _tool_path(project: Path | None = None) -> str:
    parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    extra: list[str] = list(TOOL_DIRS)
    if project is not None:
        extra.insert(0, str(Path(project) / ".venv" / "bin"))
    for directory in extra:
        if directory not in parts and Path(directory).is_dir():
            parts.append(directory)
    return os.pathsep.join(parts)


def _lora_patch_applied(project: Path) -> bool:
    ad = project / "src" / "lyra" / "realaudio" / "adapter.py"
    if not ad.is_file():
        return False
    try:
        txt = ad.read_text(encoding="utf-8", errors="ignore")
        return "Load natively via mx.load" in txt or "lora_A.weight" in txt
    except Exception:
        return False


class Yue2EngineAdapter(EngineAdapter):
    """Oneshot MLX adapter wrapping mlx-Yue CLI (0 GB idle RAM when armed)."""

    def check_installed(self, cfg: dict[str, Any]) -> dict[str, Any]:
        project = _project_dir(cfg)
        cli = _venv_bin(project, "mlx-yue")
        cli_ok = cli.is_file()
        models_ok = (project / "models" / "converted" / "conversion.json").is_file()
        vae_ok = (project / "models" / "vae" / "config.json").is_file()
        uv_bin = shutil.which("uv") or ("/opt/homebrew/bin/uv" if Path("/opt/homebrew/bin/uv").is_file() else "")
        installed = bool(cli_ok and models_ok and vae_ok)
        if installed:
            detail = f"Ready at {project} (0 GB idle · loads per track)"
        elif cli_ok:
            detail = f"CLI installed at {project}, model weights missing"
        else:
            detail = "mlx-Yue runtime not installed yet"
        return {
            "installed": installed,
            "cli_ok": cli_ok,
            "models_ok": models_ok,
            "vae_ok": vae_ok,
            "lora_patched": _lora_patch_applied(project),
            "project": str(project),
            "can_install": bool(uv_bin),
            "detail": detail,
        }

    def service_info(self, cfg: dict[str, Any]) -> dict[str, Any]:
        return {
            "mode": "oneshot",
            "precision": cfg.get("precision", "8bit"),
            "memory_budget_gib": cfg.get("memory_budget_gib", 20),
            "idle_ram": "0 GB (process exits after each song)",
        }

    def prepare_generate(self, cfg: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        project = _project_dir(cfg)
        st = self.check_installed(cfg)
        if not st["installed"]:
            raise ValueError("Engine YuE2 belum siap (CLI atau model weights belum terpasang). Buka Studio tools untuk Setup.")

        style = (payload.get("style") or "").strip()
        lyrics = (payload.get("lyrics") or "").strip()
        instrumental = bool(payload.get("instrumental"))
        if not style:
            raise ValueError("Style prompt tidak boleh kosong.")
        if not instrumental and not lyrics:
            raise ValueError("Lyrics tidak boleh kosong (atau aktifkan mode Instrumental).")

        engine_params = payload.get("engine_params") if isinstance(payload.get("engine_params"), dict) else {}
        mode = str(engine_params.get("mode") or payload.get("mode") or "full")
        steps = int(engine_params.get("steps") or payload.get("steps") or 32)
        seed = int(payload.get("seed") if payload.get("seed") is not None else (engine_params.get("seed") or 0))
        precision = str(payload.get("precision") or engine_params.get("precision") or cfg.get("precision") or "8bit")

        raw_meta = payload.get("meta")
        meta_title = (raw_meta.get("title") or "").strip() if isinstance(raw_meta, dict) else ""
        base = _slug(payload.get("id") or meta_title or style.split(",")[0], "song")
        name = _unique_id(project, base)

        request: dict[str, Any] = {
            "id": name,
            "engine": self.id,
            "engine_name": self.short_name,
            "style": style,
            "lyrics": "" if instrumental and not lyrics else lyrics,
            "cot": mode,
            "seed": seed,
            "generation_config": {"ode_steps": steps},
            "engine_params": {"mode": mode, "steps": steps, "precision": precision},
        }
        if instrumental:
            request["instrumental"] = True
        if payload.get("cfg_scale"):
            request["cfg_scale"] = float(payload["cfg_scale"])

        lora_rel = (payload.get("lora") or "").strip()
        lora_scale = float(payload.get("lora_scale") if payload.get("lora_scale") is not None else 1.0)
        if lora_rel:
            lora_target = (project / lora_rel).resolve()
            if not _inside(project / "models" / "loras", lora_target) or not lora_target.exists():
                raise ValueError("LoRA yang dipilih tidak ditemukan di models/loras/.")
            request["lora"] = lora_rel
            request["lora_scale"] = lora_scale
            if not payload.get("precision") and not engine_params.get("precision"):
                precision = "bf16"

        req_dir = project / "requests"
        req_dir.mkdir(parents=True, exist_ok=True)
        req_path = req_dir / f"{name}.json"
        req_path.write_text(json.dumps(request, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        if isinstance(raw_meta, dict) and any(str(raw_meta.get(k) or "").strip() for k in META_KEYS):
            clean_meta = {
                k: str(raw_meta.get(k) or "").strip()[: (2000 if k == "notes" else 200)]
                for k in META_KEYS
                if str(raw_meta.get(k) or "").strip()
            }
            (req_dir / f"{name}.meta.json").write_text(
                json.dumps(clean_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

        mem_budget = float(cfg.get("memory_budget_gib") or 20.0)
        if lora_rel and precision == "bf16" and mem_budget < 20.0:
            mem_budget = 20.0

        cmd = [
            str(_venv_bin(project, "mlx-yue")),
            "generate",
            str(req_path.relative_to(project)),
            "--model",
            "models/converted",
            "--vae",
            "models/vae",
            "--precision",
            precision,
            "--offline",
            "--vae-core-frames",
            str(int(cfg.get("vae_core_frames") or 128)),
            "--memory-budget-gib",
            str(mem_budget),
            "--output",
            f"outputs/{name}",
        ]
        if instrumental:
            cmd += ["--instrumental"]
        if lora_rel:
            cmd += ["--lora", lora_rel, "--lora-scale", f"{lora_scale:.2f}"]

        env = {
            "PATH": _tool_path(project),
            "MLX_ENABLE_TF32": "0",
            "LYRA_VAE": str(project / "models" / "vae"),
            "PYTHONUNBUFFERED": "1",
        }
        return {
            "output_name": name,
            "request": request,
            "cmd": cmd,
            "cwd": str(project),
            "env": env,
        }

    def prepare_cover(self, cfg: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        project = _project_dir(cfg)
        st = self.check_installed(cfg)
        if not st["installed"]:
            raise ValueError("Engine YuE2 belum siap. Buka Studio tools untuk Setup.")
        audio = Path(payload.get("audio") or "")
        if not audio.is_file() or not _inside(project / "inputs", audio):
            raise ValueError("Pilih file audio sumber yang valid dari inputs/.")
        style = (payload.get("style") or "").strip()
        lyrics = (payload.get("lyrics") or "").strip()
        if not style or not lyrics:
            raise ValueError("Style dan Lyrics wajib diisi untuk membuat cover.")

        base = _slug(f"cover-{audio.stem}", "cover")
        name = _unique_id(project, base)
        steps = int(payload.get("steps") or 32)
        precision = payload.get("precision") or cfg.get("precision") or "8bit"
        lyrics_path = project / "requests" / f"{name}.lyrics.txt"
        lyrics_path.parent.mkdir(parents=True, exist_ok=True)
        lyrics_path.write_text(lyrics, encoding="utf-8")
        task = payload.get("task") or "melody-full"
        mode = "full" if task == "full" else "melody"
        request = {
            "id": name,
            "engine": self.id,
            "engine_name": self.short_name,
            "style": style,
            "lyrics": lyrics,
            "cot": mode,
            "seed": int(payload.get("seed") or 0),
            "generation_config": {"ode_steps": steps},
            "source_audio": str(audio),
        }
        (project / "requests" / f"{name}.json").write_text(
            json.dumps(request, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        cmd = [
            str(_venv_bin(project, "mlx-yue")),
            "cover",
            "--audio",
            str(audio),
            "--style",
            style,
            "--lyrics-file",
            str(lyrics_path.relative_to(project)),
            "--task",
            task,
            "--mode",
            mode,
            "--seed",
            str(request["seed"]),
            "--transcription-model",
            cfg["transcription_model"],
            "--base-model",
            cfg["transcription_base_model"],
            "--model",
            "models/converted",
            "--vae",
            "models/vae",
            "--precision",
            precision,
            "--offline",
            "--vae-core-frames",
            str(int(cfg.get("vae_core_frames") or 128)),
            "--memory-budget-gib",
            str(float(cfg.get("memory_budget_gib") or 20.0)),
            "--output",
            f"outputs/{name}",
        ]
        env = {
            "PATH": _tool_path(project),
            "MLX_ENABLE_TF32": "0",
            "LYRA_VAE": str(project / "models" / "vae"),
            "PYTHONUNBUFFERED": "1",
        }
        return {"output_name": name, "request": request, "cmd": cmd, "cwd": str(project), "env": env}

    def prepare_transcribe(self, cfg: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        project = _project_dir(cfg)
        audio = Path(payload.get("audio") or "")
        if not audio.is_file() or not _inside(project / "inputs", audio):
            raise ValueError("Pilih file audio yang valid dari inputs/.")
        name = _unique_id(project, _slug(f"transcription-{audio.stem}", "transcription"))
        cmd = [
            str(_venv_bin(project, "mlx-yue")),
            "transcribe",
            str(audio),
            "--task",
            payload.get("task") or "full",
            "--model",
            cfg["transcription_model"],
            "--base-model",
            cfg["transcription_base_model"],
            "--output",
            f"outputs/{name}",
            "--offline",
            "--memory-budget-gib",
            str(float(cfg.get("memory_budget_gib") or 20.0)),
        ]
        media_seconds = payload.get("max_seconds")
        if media_seconds:
            cmd += ["--max-seconds", str(int(media_seconds))]
        request = {
            "id": name,
            "engine": self.id,
            "engine_name": self.short_name,
            "audio": str(audio),
            "task": payload.get("task") or "full",
        }
        (project / "requests").mkdir(parents=True, exist_ok=True)
        (project / "requests" / f"{name}.json").write_text(
            json.dumps(request, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        env = {
            "PATH": _tool_path(project),
            "MLX_ENABLE_TF32": "0",
            "LYRA_VAE": str(project / "models" / "vae"),
            "PYTHONUNBUFFERED": "1",
        }
        return {"output_name": name, "request": request, "cmd": cmd, "cwd": str(project), "env": env}

    def advance_progress(self, job: dict[str, Any], line: str) -> bool:
        low = line.lower()
        m = PROGRESS_RE.search(line)
        if m:
            done, total, pct = int(m.group(1)), int(m.group(2)), int(m.group(3))
            job["phase"] = "synthesizing audio"
            job["progress"] = max(job["progress"], 0.38 + 0.57 * (pct / 100.0))
            job["steps"] = [done, total]
            return True
        if "planning" in low or ("abc" in low and "plan" in low):
            job["phase"] = "planning the score"
            job["progress"] = max(job["progress"], 0.06)
            return True
        if "semantic" in low:
            job["phase"] = "generating tokens (AR)"
            job["progress"] = max(job["progress"], 0.16)
            return True
        if any(w in low for w in ("synthes", "acoustic", "flow", "nar")):
            job["phase"] = "synthesizing audio"
            job["progress"] = max(job["progress"], 0.38)
            return True
        if "vae" in low or "decod" in low:
            job["phase"] = "decoding audio (VAE)"
            job["progress"] = max(job["progress"], 0.95)
            return True
        if "transcri" in low or "sheetsage" in low:
            job["phase"] = "transcribing"
            job["progress"] = max(job["progress"], 0.30)
            return True
        return False

    def setup_command(self, cfg: dict[str, Any]) -> tuple[list[str], dict[str, str]] | None:
        project = _project_dir(cfg)
        install_sh = self.studio_dir / "install.sh"
        patch_file = self.studio_dir / "patches" / "mlx_yue_native_lora.patch"
        script = (
            f'set -e; bash "{install_sh}"; '
            f'if [ -f "{patch_file}" ]; then git -C "{project}" apply --check "{patch_file}" 2>/dev/null && '
            f'git -C "{project}" apply "{patch_file}" && echo "Applied native LoRA patch" || true; fi'
        )
        return (["/bin/bash", "-lc", script], {"YUE2_PROJECT": str(project)})


def create_adapter(manifest: dict[str, Any], folder: Path, studio_dir: Path) -> EngineAdapter:
    return Yue2EngineAdapter(manifest, folder, studio_dir)
