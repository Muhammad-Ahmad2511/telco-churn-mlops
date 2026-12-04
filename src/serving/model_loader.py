# src/serving/model_loader.py
"""Load the approved model from the MLflow Model Registry.

Smoke test (needs .env): python -m src.serving.model_loader
Alias comes from the APP_ENV profile in configs/env/ (production -> `production`,
development -> `candidate`); env MODEL_ALIAS overrides it. See src/serving/settings.py.
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlflow.sklearn
import yaml
from dotenv import load_dotenv
from mlflow import MlflowClient

from src.serving.settings import load_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelBundle:
    model: Any
    name: str
    version: str
    alias: str
    run_id: str | None
    tags: dict[str, str] = field(default_factory=dict)


def single_threaded(model: Any) -> Any:
    """Set n_jobs=1 on every estimator that has it (serving only, training is unchanged).

    Models are trained with n_jobs=-1. For one request with a few rows, starting a
    thread pool costs more than the prediction: measured in the API container,
    Random Forest predict_proba took 159 ms with n_jobs=-1 vs 62 ms with n_jobs=1.
    The API already serves requests in parallel with gunicorn threads.
    """
    for _, step in getattr(model, "steps", [("model", model)]):
        if hasattr(step, "n_jobs"):
            step.n_jobs = 1
    return model


def load_registered_model(cfg_path: str = "configs/model_params.yaml") -> ModelBundle:
    load_dotenv()
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    name = cfg["registry"]["model_name"]
    alias = load_settings().model_alias

    mv = MlflowClient().get_model_version_by_alias(name, alias)
    model = None
    for uri in (f"models:/{name}/{mv.version}", mv.source):
        try:
            model = mlflow.sklearn.load_model(uri)
            logger.info("Loaded %s version %s from %s", name, mv.version, uri)
            break
        except Exception:  # noqa: BLE001 - MLflow raises different errors; try next URI
            logger.warning("Could not load model from %s, trying next option", uri)
    if model is None:
        raise RuntimeError(f"Could not load {name} version {mv.version}")
    single_threaded(model)

    return ModelBundle(
        model=model,
        name=name,
        version=str(mv.version),
        alias=alias,
        run_id=mv.run_id or None,
        tags=dict(mv.tags),
    )


class ModelStore:
    """Holds the loaded model. Retries loading if an earlier attempt failed.

    Only one thread loads at a time. While a load is running, other callers get
    None immediately instead of starting a second download or waiting. Found via
    Kubernetes probes: concurrent /health calls each downloaded the model, used up
    all gunicorn threads, and made the /metrics liveness probe time out.
    """

    def __init__(self, loader: Callable[[], ModelBundle] = load_registered_model):
        self._loader = loader
        self._bundle: ModelBundle | None = None
        self._loading = threading.Lock()

    def get(self) -> ModelBundle | None:
        if self._bundle is None and self._loading.acquire(blocking=False):
            try:
                if self._bundle is None:
                    self._bundle = self._loader()
            except Exception:
                logger.exception("Model load failed")
            finally:
                self._loading.release()
        return self._bundle

    def warm_up(self) -> threading.Thread:
        """Start loading in a background thread so the first requests are not blocked."""
        thread = threading.Thread(target=self.get, name="model-warm-up", daemon=True)
        thread.start()
        return thread


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from src.serving.schema import SAMPLE_RECORD, to_dataframe

    bundle = load_registered_model()
    print("model:", bundle.name, "version:", bundle.version, "alias:", bundle.alias)
    print("run_id:", bundle.run_id)
    print("tags:", bundle.tags)
    X = to_dataframe([SAMPLE_RECORD])
    print("prediction:", bundle.model.predict(X))
    print("churn probability:", bundle.model.predict_proba(X)[:, 1])