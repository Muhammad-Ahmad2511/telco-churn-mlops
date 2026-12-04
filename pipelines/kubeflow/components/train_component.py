"""Step B: model training and hyperparameter tuning across containerized pods (spec 3.4).

One `tune_model_family` pod per model family scores that family's candidates in parallel;
`select_and_refit` then picks the winner from all families, refits it on train + validation
and scores it once on the test split.
"""

from kfp import dsl

from pipelines.kubeflow.components.common import ML_IMAGE, SHELL

# Must match the keys of tuning.candidates in configs/model_params.yaml (checked by a test).
MODEL_FAMILIES = ("logistic_regression", "random_forest", "hist_gradient_boosting")

# $1 = processed data, $2 = split summary, $3 = model family (inputs), $4 = results (output)
TUNE_FAMILY_SCRIPT = """
set -eu
mkdir -p data/processed
cp "$1" data/processed/telco_clean.parquet
python -m src.orchestration.steps check-splits --summary "$2"
python -m src.orchestration.steps tune-family --model-type "$3" --results-out "$4"
"""

# $1 = processed data, $2 = split summary, $3-$5 = family results (inputs),
# $6 = metrics.json, $7 = MLflow run id (outputs)
SELECT_SCRIPT = """
set -eu
mkdir -p data/processed
cp "$1" data/processed/telco_clean.parquet
python -m src.orchestration.steps check-splits --summary "$2"
python -m src.orchestration.steps tune --metrics-out "$6" --run-id-out "$7" \
  --candidate-results "$3" "$4" "$5"
"""


@dsl.container_component
def tune_model_family(
    processed_data: dsl.Input[dsl.Dataset],
    split_summary: dsl.Input[dsl.Artifact],
    model_type: str,
    results: dsl.Output[dsl.Artifact],
):
    """Verify the split is Step A's, then score one family's candidates on validation."""
    return dsl.ContainerSpec(
        image=ML_IMAGE,
        command=SHELL,
        args=[TUNE_FAMILY_SCRIPT, "tune-family", processed_data.path, split_summary.path,
              model_type, results.path],
    )


@dsl.container_component
def select_and_refit(
    processed_data: dsl.Input[dsl.Dataset],
    split_summary: dsl.Input[dsl.Artifact],
    logistic_regression: dsl.Input[dsl.Artifact],
    random_forest: dsl.Input[dsl.Artifact],
    hist_gradient_boosting: dsl.Input[dsl.Artifact],
    metrics: dsl.Output[dsl.Artifact],
    mlflow_run_id: dsl.OutputPath(str),
):
    """Pick the best candidate of all families, refit it, score it on test (logged to MLflow).

    Runs without --enforce-gate on purpose: the quality gate is evaluated by the next
    component, so a failed gate stops promotion through a pipeline condition instead of
    crashing this step.
    """
    return dsl.ContainerSpec(
        image=ML_IMAGE,
        command=SHELL,
        args=[SELECT_SCRIPT, "select", processed_data.path, split_summary.path,
              logistic_regression.path, random_forest.path, hist_gradient_boosting.path,
              metrics.path, mlflow_run_id],
    )
