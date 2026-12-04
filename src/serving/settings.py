"""Development / production settings for the API (spec 3.7).

APP_ENV picks a profile file in configs/env/ (development.yaml or production.yaml).
Default is production, so a container that is not told otherwise behaves safely.
Order of precedence: environment variable > profile file. Secrets never live in the
profile files; they come from ../.env (dev), a Kubernetes Secret or AWS Secrets Manager.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

APP_ENVS = ("development", "production")
DEFAULT_APP_ENV = "production"
CONFIG_DIR = Path("configs/env")
CREDENTIAL_VARS = ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")


@dataclass(frozen=True)
class Settings:
    app_env: str
    model_alias: str
    log_level: str
    require_credentials: bool


def load_settings(env: Mapping[str, str] | None = None,
                  config_dir: Path | str = CONFIG_DIR) -> Settings:
    env = os.environ if env is None else env
    app_env = (env.get("APP_ENV") or DEFAULT_APP_ENV).strip().lower()
    if app_env not in APP_ENVS:
        raise ValueError(f"APP_ENV must be one of {', '.join(APP_ENVS)}; got {app_env!r}")
    profile = yaml.safe_load(Path(config_dir, f"{app_env}.yaml").read_text(encoding="utf-8"))
    return Settings(
        app_env=app_env,
        model_alias=env.get("MODEL_ALIAS") or profile["model_alias"],
        log_level=(env.get("LOG_LEVEL") or profile["log_level"]).upper(),
        require_credentials=bool(profile["require_credentials"]),
    )


def check_credentials(settings: Settings, env: Mapping[str, str] | None = None) -> None:
    """Fail fast in production if the MLflow registry cannot be reached with credentials."""
    if not settings.require_credentials:
        return
    env = os.environ if env is None else env
    missing = [name for name in CREDENTIAL_VARS if not env.get(name)]
    if missing:
        raise RuntimeError(
            f"APP_ENV={settings.app_env} needs these environment variables: "
            f"{', '.join(missing)} (from a secret store, never the image)."
        )
