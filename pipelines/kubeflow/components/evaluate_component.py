"""Step C: evaluation against the quality thresholds, with an MLflow cross-check."""

from kfp import dsl

from pipelines.kubeflow.components.common import ML_IMAGE, SHELL

# $1 = metrics.json (input), $2 = MLflow run id (input), $3 = "true"/"false" (output)
EVALUATE_SCRIPT = """
set -eu
python -m src.orchestration.steps evaluate --metrics "$1" --run-id "$2" --out "$3"
"""


@dsl.container_component
def evaluate_gate(
    metrics: dsl.Input[dsl.Artifact],
    mlflow_run_id: str,
    gate_passed: dsl.OutputPath(str),
):
    """Apply the project's thresholds and confirm the run, its verdict and metrics in MLflow."""
    return dsl.ContainerSpec(
        image=ML_IMAGE,
        command=SHELL,
        args=[EVALUATE_SCRIPT, "evaluate", metrics.path, mlflow_run_id, gate_passed],
    )
