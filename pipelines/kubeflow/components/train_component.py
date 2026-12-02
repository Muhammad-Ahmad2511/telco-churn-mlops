"""Step B: model training and hyperparameter tuning."""

from kfp import dsl

from pipelines.kubeflow.components.common import ML_IMAGE, SHELL

# $1 = processed data, $2 = split summary (inputs), $3 = metrics.json, $4 = MLflow run id (outputs)
TRAIN_SCRIPT = """
set -eu
mkdir -p data/processed
cp "$1" data/processed/telco_clean.parquet
python -m src.orchestration.steps check-splits --summary "$2"
python -m src.orchestration.steps tune --metrics-out "$3" --run-id-out "$4"
"""


@dsl.container_component
def tune_model(
    processed_data: dsl.Input[dsl.Dataset],
    split_summary: dsl.Input[dsl.Artifact],
    metrics: dsl.Output[dsl.Artifact],
    mlflow_run_id: dsl.OutputPath(str),
):
    """Verify the split is Step A's, then run the project's tuning (logged to MLflow).

    Runs without --enforce-gate on purpose: the quality gate is evaluated by the next
    component, so a failed gate stops promotion through a pipeline condition instead of
    crashing this step.
    """
    return dsl.ContainerSpec(
        image=ML_IMAGE,
        command=SHELL,
        args=[TRAIN_SCRIPT, "tune", processed_data.path, split_summary.path, metrics.path,
              mlflow_run_id],
    )
