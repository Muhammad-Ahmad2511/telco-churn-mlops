# src/features/preprocessing.py
"""Cleaning, splitting and encoding for Telco churn (Person A).

Raw CSV is never edited. All fixes happen here, in code.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)


def load_config(path: str = "configs/pipeline_config.yaml") -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)["data"]


def fix_types(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Fix TotalCharges and encode the target. Keeps every column.

    customerID is kept for the feature store (entity key) and gender for the
    fairness check; both are removed by drop_unused() before training.
    """
    out = df.copy()

    # TotalCharges arrives as text. The 11 blank rows all have tenure == 0.
    total = pd.to_numeric(out["TotalCharges"].astype("string").str.strip(), errors="coerce")
    fixable = total.isna() & (out["tenure"] == 0)
    total = total.mask(fixable, 0.0)
    if total.isna().any():
        raise ValueError(
            f"{int(total.isna().sum())} TotalCharges values are missing "
            "and tenure is not 0; refusing to guess."
        )
    out["TotalCharges"] = total.astype("float64")
    logger.info("Set TotalCharges to 0.0 for %d rows with tenure 0", int(fixable.sum()))

    target = cfg["target"]
    out[target] = (out[target] == "Yes").astype("int64")
    return out


def drop_unused(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Drop the ID and the sensitive attribute (not model inputs)."""
    return df.drop(columns=cfg["drop_columns"])


def clean_raw(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Fix TotalCharges, encode the target, drop ID and sensitive columns."""
    return drop_unused(fix_types(df, cfg), cfg)


def split_data(df: pd.DataFrame, cfg: dict):
    """Stratified train/test split. Returns X_train, X_test, y_train, y_test."""
    target = cfg["target"]
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(
        X,
        y,
        test_size=cfg["test_size"],
        random_state=cfg["random_state"],
        stratify=y,
    )


def split_train_val_test(df: pd.DataFrame, cfg: dict):
    """Stratified train/validation/test split.

    The test set is identical to split_data() (same size and seed), so tuned models
    are scored on exactly the rows the baseline used.
    Returns X_train, X_val, X_test, y_train, y_val, y_test.
    """
    X_trainval, X_test, y_trainval, y_test = split_data(df, cfg)
    val_share = cfg["val_size"] / (1 - cfg["test_size"])
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=val_share,
        random_state=cfg["random_state"],
        stratify=y_trainval,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Scale numeric columns, one-hot encode the rest. Unseen categories are ignored."""
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]
    )


def load_processed(cfg: dict) -> pd.DataFrame:
    """Read the DVC-tracked processed dataset and drop non-model columns."""
    path = Path(cfg["processed_path"])
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `dvc repro preprocess` or `dvc pull`.")
    return drop_unused(pd.read_parquet(path), cfg)


def load_feast_training(cfg: dict) -> pd.DataFrame:
    """Read the training set exported from the Feast offline store (spec 12.1).

    Feast never serves gender, so only the drop columns that are present are removed.
    The remaining columns must match the processed data exactly (no extra, none missing).
    """
    path = Path(cfg["feast_training_path"])
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m feature_store.export_training` in .venv-feast."
        )
    df = pd.read_parquet(path)
    return df.drop(columns=[c for c in cfg["drop_columns"] if c in df.columns])


def main(cfg_path: str = "configs/pipeline_config.yaml") -> Path:
    """DVC stage `preprocess`: raw CSV -> typed Parquet (all columns kept)."""
    cfg = load_config(cfg_path)
    processed = fix_types(pd.read_csv(cfg["raw_path"]), cfg)
    out = Path(cfg["processed_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    processed.to_parquet(out, index=False)
    logger.info("Wrote %s: %d rows, %d columns", out, *processed.shape)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()