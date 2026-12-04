"""Training from the Feast offline-store export (spec 12.1), main environment (no Feast)."""
import pandas as pd
import pytest
import yaml
from feature_store_helpers import make_processed

from src.features.preprocessing import load_feast_training
from src.models.tune import tune

DROP = ["customerID", "gender"]


def write_configs(tmp_path, processed: pd.DataFrame, feast: pd.DataFrame | None):
    processed_path = tmp_path / "telco_clean.parquet"
    feast_path = tmp_path / "feast_training.parquet"
    processed.to_parquet(processed_path, index=False)
    if feast is not None:
        feast.to_parquet(feast_path, index=False)
    cfg = {"data": {"raw_path": "data/raw/telco_churn.csv",
                    "processed_path": str(processed_path),
                    "feast_training_path": str(feast_path), "target": "Churn",
                    "drop_columns": DROP, "test_size": 0.2, "val_size": 0.2,
                    "random_state": 42}}
    path = tmp_path / "pipeline_config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path), cfg["data"]


def test_load_feast_training_drops_only_present_columns(tmp_path):
    processed = make_processed(30)
    feast = processed.drop(columns=["gender"])  # Feast never serves gender
    _, cfg = write_configs(tmp_path, processed, feast)
    loaded = load_feast_training(cfg)
    assert list(loaded.columns) == [c for c in processed.columns if c not in DROP]
    assert loaded["Churn"].tolist() == processed["Churn"].tolist()


def test_missing_export_explains_how_to_create_it(tmp_path):
    _, cfg = write_configs(tmp_path, make_processed(10), feast=None)
    with pytest.raises(FileNotFoundError, match="feature_store.export_training"):
        load_feast_training(cfg)


def test_tune_rejects_unknown_data_source(tmp_path):
    cfg_path, _ = write_configs(tmp_path, make_processed(10), feast=None)
    with pytest.raises(ValueError, match="data_source"):
        tune(pipeline_cfg_path=cfg_path, data_source="s3")


def test_tune_rejects_feast_export_with_missing_feature(tmp_path):
    processed = make_processed(30)
    feast = processed.drop(columns=["gender", "tenure"])
    cfg_path, _ = write_configs(tmp_path, processed, feast)
    with pytest.raises(ValueError, match="tenure"):
        tune(pipeline_cfg_path=cfg_path, data_source="feast")
