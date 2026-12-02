"""Step A: data acquisition, validation, feature engineering and the train/val/test split."""

from kfp import dsl

from pipelines.kubeflow.components.common import ML_IMAGE, SHELL

# $1 = expected md5 (input), $2 = processed data, $3 = splits, $4 = split summary (outputs)
PREPARE_SCRIPT = """
set -eu
set +x
dvc remote modify origin --local auth basic
dvc remote modify origin --local user "$MLFLOW_TRACKING_USERNAME"
dvc remote modify origin --local password "$MLFLOW_TRACKING_PASSWORD"
dvc pull data/raw/telco_churn.csv.dvc
python -m src.orchestration.steps verify-data --file data/raw/telco_churn.csv --expected-md5 "$1"
python -m src.data.validation data/raw/telco_churn.csv --report /tmp/validation.json
python -m src.features.preprocessing
mkdir -p "$(dirname "$2")"
cp data/processed/telco_clean.parquet "$2"
python -m src.orchestration.steps splits --out-data "$3" --out-summary "$4"
"""


@dsl.container_component
def prepare_data(
    expected_data_md5: str,
    processed_data: dsl.Output[dsl.Dataset],
    splits: dsl.Output[dsl.Dataset],
    split_summary: dsl.Output[dsl.Artifact],
):
    """Pull the DVC-versioned data, check it is what Airflow validated, then prepare it.

    Outputs the processed dataset and an explicit train/validation/test split (one
    Parquet file with a `split` column) with a summary of row counts and hashes.
    """
    return dsl.ContainerSpec(
        image=ML_IMAGE,
        command=SHELL,
        args=[
            PREPARE_SCRIPT,
            "prepare",
            expected_data_md5,
            processed_data.path,
            splits.path,
            split_summary.path,
        ],
    )
