"""Export the training set from the Feast offline store (spec 12.1).

"Load historical features for training from the offline store": the features come
from Feast (point-in-time join on customerID + event_timestamp); only the label
(Churn) and the entity keys come from the processed data.

Runs in the Feast environment (.venv-feast), after build_features and `feast apply`:

    python -m feature_store.build_features                       # main .venv
    cd feature_store/feature_repo && feast apply && cd ../..     # .venv-feast
    .venv-feast/Scripts/python -m feature_store.export_training  # .venv-feast
    python -m src.models.tune --data-source feast                # main .venv

Rows keep the order of the processed data, so tune.py makes exactly the same
train/validation/test split as the DVC path.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from feature_store.feature_repo.features import (
    ENTITY_KEY,
    EVENT_TIMESTAMP,
    FEATURE_COLUMNS,
)
from feature_store.materialize import (
    FEATURE_SERVICE,
    REPO_PATH,
    get_store,
    get_training_features,
)

DEFAULT_PROCESSED = Path("data/processed/telco_clean.parquet")
DEFAULT_OUTPUT = Path("data/processed/feast_training.parquet")
LABEL = "Churn"


def build_entity_df(processed: pd.DataFrame, as_of: datetime) -> pd.DataFrame:
    """Entity keys + label + the time the features are requested for."""
    missing = [c for c in (ENTITY_KEY, LABEL) if c not in processed.columns]
    if missing:
        raise ValueError(f"processed data is missing columns: {missing}")
    if processed[ENTITY_KEY].duplicated().any():
        raise ValueError(f"duplicate values in entity key {ENTITY_KEY}")
    entity_df = processed[[ENTITY_KEY, LABEL]].copy().reset_index(drop=True)
    entity_df[EVENT_TIMESTAMP] = pd.Timestamp(as_of)
    return entity_df


def export_training_set(store, processed: pd.DataFrame, as_of: datetime) -> pd.DataFrame:
    """Features from the Feast offline store, in the processed data's row and column order.

    Raises if any customer gets missing (unknown or stale) feature values.
    """
    entity_df = build_entity_df(processed, as_of)
    features = get_training_features(store, entity_df).drop(columns=[EVENT_TIMESTAMP, LABEL])
    training = entity_df[[ENTITY_KEY, LABEL]].merge(
        features, on=ENTITY_KEY, how="left", validate="one_to_one"
    )
    incomplete = training[list(FEATURE_COLUMNS)].isna().any(axis=1)
    if incomplete.any():
        raise ValueError(
            f"{int(incomplete.sum())} of {len(training)} customers have missing or stale "
            "features in the offline store; rebuild with feature_store.build_features "
            "and run `feast apply`."
        )
    # Same column order as the processed data (minus columns Feast does not serve),
    # so the scikit-learn preprocessing sees the features in the usual order.
    order = [c for c in processed.columns if c in training.columns]
    return training[order]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export training data from the Feast offline store.")
    parser.add_argument("--repo", type=Path, default=REPO_PATH)
    parser.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    as_of = datetime.now(UTC)
    training = export_training_set(get_store(args.repo), pd.read_parquet(args.processed), as_of)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    training.to_parquet(args.output, index=False)
    summary = {
        "feature_service": FEATURE_SERVICE,
        "as_of": as_of.isoformat(),
        "rows": len(training),
        "columns": list(training.columns),
        "label_share": round(float(training[LABEL].mean()), 4),
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(training)} rows x {training.shape[1]} columns to {args.output}")


if __name__ == "__main__":
    main()
