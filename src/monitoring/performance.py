"""Model performance check once ground-truth labels are available (spec §3.12, §3.12A-B).

The drift check (src.monitoring.monitor) asks "have the inputs changed?" and needs no
labels. This check asks "is the deployed model still accurate?": it scores customers
whose real outcome (churned or not) is now known with the model behind a registry
alias (default: the production model, as the API serves it), and compares the result
with the same quality gate that training uses (configs/model_params.yaml, thresholds).

Real outcome labels arrive weeks after a prediction and are not available in this
course project, so the default labelled set is the held-out test split. --simulate
degrade relabels a share of non-churners as churned, i.e. customers who left for a
reason the model never saw: a controlled degradation scenario (spec §3.12 allows one).

    python -m src.monitoring.performance                       # held-out labels
    python -m src.monitoring.performance --simulate degrade    # SIMULATED degradation
    python -m src.monitoring.performance --labels outcomes.csv # your own labelled file
    add --exit-code to exit with 2 when the model fails the gate (retraining trigger)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.features.preprocessing import load_config, load_processed, split_train_val_test
from src.models.evaluate import check_thresholds, compute_metrics
from src.serving.schema import FEATURE_ORDER

logger = logging.getLogger(__name__)

PERFORMANCE_EXIT_CODE = 2  # same retraining signal as the drift check
POSITIVE_LABELS = {"1", "yes", "true"}
NEGATIVE_LABELS = {"0", "no", "false"}


def load_settings(path: str = "configs/monitoring.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))["performance"]


def load_thresholds(path: str = "configs/model_params.yaml") -> dict[str, float]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))["thresholds"]


def encode_labels(labels: pd.Series) -> pd.Series:
    """Accept 0/1, Yes/No or True/False; reject anything else instead of guessing."""
    text = labels.astype(str).str.strip().str.lower()
    unknown = sorted(set(text) - POSITIVE_LABELS - NEGATIVE_LABELS)
    if unknown:
        raise ValueError(f"unrecognised label values: {unknown[:5]}")
    return text.isin(POSITIVE_LABELS).astype("int64")


def split_features_labels(frame: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    missing = [c for c in [*FEATURE_ORDER, target] if c not in frame.columns]
    if missing:
        raise ValueError(f"labelled data is missing columns: {missing}")
    return frame[list(FEATURE_ORDER)], encode_labels(frame[target])


def holdout_labelled(pipeline_cfg_path: str = "configs/pipeline_config.yaml"):
    """Test rows with their true labels: never used to fit or select the model."""
    cfg = load_config(pipeline_cfg_path)
    _, _, X_test, _, _, y_test = split_train_val_test(load_processed(cfg), cfg)
    return X_test[list(FEATURE_ORDER)], y_test.astype("int64")


def degrade_labels(y: pd.Series, flip_share: float, seed: int = 0) -> pd.Series:
    """SIMULATION: relabel `flip_share` of the non-churners as churned."""
    if not 0 < flip_share < 1:
        raise ValueError("flip_share must be between 0 and 1")
    rng = np.random.default_rng(seed)
    negatives = y.index[y == 0]
    flipped = rng.choice(negatives, size=round(len(negatives) * flip_share), replace=False)
    out = y.copy()
    out.loc[flipped] = 1
    return out


def evaluate_performance(model: Any, X: pd.DataFrame, y: pd.Series,
                         thresholds: dict[str, float], min_rows: int) -> dict:
    """Score labelled rows and apply the quality gate. Pure: no I/O, no registry."""
    if len(X) < min_rows:
        raise ValueError(f"need at least {min_rows} labelled rows, got {len(X)}")
    if y.nunique() < 2:
        raise ValueError("labels contain only one class; recall and ROC-AUC are undefined")
    metrics = compute_metrics(y, model.predict(X), model.predict_proba(X)[:, 1])
    passed, failures = check_thresholds(metrics, thresholds)
    return {
        "rows": len(X),
        "positive_rate": round(float(y.mean()), 4),
        "metrics": {k: round(v, 4) for k, v in metrics.items()},
        "thresholds": thresholds,
        "passed": passed,
        "failures": failures,
    }


def load_model(alias: str, model_cfg_path: str = "configs/model_params.yaml"):
    """The model behind `alias`, loaded the same way the API loads it."""
    import mlflow.sklearn
    from dotenv import load_dotenv
    from mlflow import MlflowClient

    load_dotenv()
    name = yaml.safe_load(Path(model_cfg_path).read_text(encoding="utf-8"))["registry"]["model_name"]
    version = MlflowClient().get_model_version_by_alias(name, alias).version
    return mlflow.sklearn.load_model(f"models:/{name}/{version}"), name, str(version)


def run(simulate: str = "none", labels_path: str | None = None, seed: int = 0,
        alias: str | None = None, model_loader=load_model,
        settings_path: str = "configs/monitoring.yaml",
        model_cfg_path: str = "configs/model_params.yaml") -> dict:
    settings = load_settings(settings_path)
    alias = alias or os.getenv("MODEL_ALIAS", "production")
    if labels_path:
        p = Path(labels_path)
        frame = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
        X, y = split_features_labels(frame, load_config()["target"])
        source = str(p)
    else:
        X, y = holdout_labelled()
        source = "held-out test split (labels known)"
    if simulate == "degrade":
        y = degrade_labels(y, settings["simulation"]["flip_share"], seed)
        source = f"SIMULATED degradation of {source}"

    model, name, version = model_loader(alias)
    result = evaluate_performance(model, X, y, load_thresholds(model_cfg_path), settings["min_rows"])
    result.update(model_name=name, model_version=version, alias=alias, label_source=source,
                  checked_at=datetime.now(UTC).isoformat(timespec="seconds"))

    out = Path(settings["report_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "performance_report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logger.info("%s@%s (version %s) on %d rows, %s", name, alias, version, result["rows"], source)
    for metric, value in result["metrics"].items():
        logger.info("  %-9s %.4f", metric, value)
    if result["passed"]:
        logger.info("Quality gate: PASSED -> no retraining needed")
    else:
        logger.info("Quality gate: FAILED (%s) -> retraining recommended", "; ".join(result["failures"]))
    logger.info("Report: %s", (out / "performance_report.json").resolve())
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Model performance check on labelled data.")
    parser.add_argument("--simulate", choices=["none", "degrade"], default="none")
    parser.add_argument("--labels", help="CSV or Parquet with the model features and the Churn label")
    parser.add_argument("--alias", help="registry alias to check (default: MODEL_ALIAS or production)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exit-code", action="store_true",
                        help=f"exit {PERFORMANCE_EXIT_CODE} when the model fails the quality gate")
    args = parser.parse_args(argv)
    result = run(args.simulate, args.labels, args.seed, args.alias)
    return PERFORMANCE_EXIT_CODE if (args.exit_code and not result["passed"]) else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sys.exit(main())
