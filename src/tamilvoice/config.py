"""Centralized configuration for TamilVoice AI backend and inference services."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_CONFIG_PATH = PROJECT_ROOT / "configs" / "model_config.yaml"
DEFAULT_TRANSLATION_CONFIG_PATH = PROJECT_ROOT / "configs" / "translation_config.yaml"
DEFAULT_FRONTEND_DIR = PROJECT_ROOT / "frontend"

MAX_UPLOAD_MB = 25
MAX_DURATION_SEC = 300
DEFAULT_ASR_MODEL = "tamil-small"
HOST = "127.0.0.1"
PORT = 8000

VALID_ASR_MODELS = frozenset(
    {"tiny", "base", "small", "tamil-small", "tamilvoice-finetuned"}
)


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


@dataclass(frozen=True)
class Settings:
    """Application runtime settings loaded from YAML defaults and environment variables."""

    max_upload_mb: int = MAX_UPLOAD_MB
    max_duration_sec: int = MAX_DURATION_SEC
    default_asr_model: str = DEFAULT_ASR_MODEL
    host: str = HOST
    port: int = PORT
    device: str = "cpu"
    compute_type: str = "int8"
    cpu_threads: int = 4
    translation_model_id: str = "facebook/nllb-200-distilled-600M"
    preload_asr: bool = False
    preload_translation: bool = False
    max_concurrent_inferences: int = 2
    rate_limit_audio: str = "10/minute"
    rate_limit_text: str = "30/minute"
    api_key: str | None = None
    cors_origins: tuple[str, ...] = ("http://127.0.0.1:8000", "http://localhost:8000")
    model_config_path: Path = DEFAULT_MODEL_CONFIG_PATH
    translation_config_path: Path = DEFAULT_TRANSLATION_CONFIG_PATH
    frontend_dir: Path = DEFAULT_FRONTEND_DIR

    @property
    def max_upload_bytes(self) -> int:
        """Maximum allowed upload payload in bytes."""
        return self.max_upload_mb * 1024 * 1024


def load_settings(
    model_config_path: Path | None = None,
    translation_config_path: Path | None = None,
    frontend_dir: Path | None = None,
) -> Settings:
    """Load Settings from YAML configuration files and environment overrides."""
    model_path = model_config_path or Path(
        os.getenv("TAMILVOICE_MODEL_CONFIG", str(DEFAULT_MODEL_CONFIG_PATH))
    )
    trans_path = translation_config_path or Path(
        os.getenv("TAMILVOICE_TRANSLATION_CONFIG", str(DEFAULT_TRANSLATION_CONFIG_PATH))
    )
    fe_dir = frontend_dir or Path(
        os.getenv("TAMILVOICE_FRONTEND_DIR", str(DEFAULT_FRONTEND_DIR))
    )

    model_yaml = _read_yaml(model_path)
    trans_yaml = _read_yaml(trans_path)

    asr_cfg = model_yaml.get("asr", {})
    audio_cfg = model_yaml.get("audio", {})
    trans_model_cfg = trans_yaml.get("model", {})

    max_upload_mb = int(os.getenv("MAX_UPLOAD_MB", audio_cfg.get("max_upload_mb", MAX_UPLOAD_MB)))
    max_duration_sec = int(
        os.getenv("MAX_DURATION_SEC", audio_cfg.get("max_duration_sec", MAX_DURATION_SEC))
    )
    default_asr_model = str(
        os.getenv("DEFAULT_ASR_MODEL", asr_cfg.get("default_model_size", DEFAULT_ASR_MODEL))
    ).strip()
    if default_asr_model not in VALID_ASR_MODELS:
        default_asr_model = DEFAULT_ASR_MODEL

    host = os.getenv("HOST", HOST).strip() or HOST
    port = int(os.getenv("PORT", str(PORT)))
    device = str(os.getenv("ASR_DEVICE", asr_cfg.get("device", "cpu"))).strip()
    compute_type = str(os.getenv("ASR_COMPUTE_TYPE", asr_cfg.get("compute_type", "int8"))).strip()
    cpu_threads = int(os.getenv("ASR_CPU_THREADS", asr_cfg.get("cpu_threads", 4)))
    translation_model_id = str(
        os.getenv(
            "TRANSLATION_MODEL_ID",
            trans_model_cfg.get("model_id", "facebook/nllb-200-distilled-600M"),
        )
    ).strip()

    preload_asr = _parse_bool(os.getenv("PRELOAD_ASR"), False)
    preload_translation = _parse_bool(os.getenv("PRELOAD_TRANSLATION"), False)
    max_concurrent_inferences = max(1, int(os.getenv("MAX_CONCURRENT_INFERENCES", "2")))
    rate_limit_audio = os.getenv("RATE_LIMIT_AUDIO", "10/minute").strip() or "10/minute"
    rate_limit_text = os.getenv("RATE_LIMIT_TEXT", "30/minute").strip() or "30/minute"
    api_key = (os.getenv("TAMILVOICE_API_KEY") or "").strip() or None

    cors_raw = os.getenv("CORS_ORIGINS")
    if cors_raw:
        cors_origins = tuple(item.strip() for item in cors_raw.split(",") if item.strip())
    else:
        cors_origins = (
            f"http://127.0.0.1:{port}",
            f"http://localhost:{port}",
        )

    return Settings(
        max_upload_mb=max_upload_mb,
        max_duration_sec=max_duration_sec,
        default_asr_model=default_asr_model,
        host=host,
        port=port,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
        translation_model_id=translation_model_id,
        preload_asr=preload_asr,
        preload_translation=preload_translation,
        max_concurrent_inferences=max_concurrent_inferences,
        rate_limit_audio=rate_limit_audio,
        rate_limit_text=rate_limit_text,
        api_key=api_key,
        cors_origins=cors_origins,
        model_config_path=model_path,
        translation_config_path=trans_path,
        frontend_dir=fe_dir,
    )
