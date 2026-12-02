"""Step D (registration): register the candidate model and compare it with production."""

from kfp import dsl

from pipelines.kubeflow.components.common import ML_IMAGE, SHELL

# $1 run id, $2 comparison, $3 candidate version, $4 decision, $5 package flag (outputs),
# $6 processed data (input: `promote compare` scores both models on the same test rows),
# $7 package_rejected (input)
REGISTER_SCRIPT = """
set -eu
mkdir -p data/processed
cp "$6" data/processed/telco_clean.parquet
python -m src.orchestration.steps register --run-id "$1" --comparison-out "$2" \\
    --version-out "$3" --decision-out "$4" --package-out "$5" --package-rejected "$7"
"""


@dsl.container_component
def register_candidate(
    mlflow_run_id: str,
    processed_data: dsl.Input[dsl.Dataset],
    package_rejected: bool,
    comparison: dsl.Output[dsl.Artifact],
    candidate_version: dsl.OutputPath(str),
    compare_decision: dsl.OutputPath(str),
    package_flag: dsl.OutputPath(str),
):
    """Register the run as @candidate (clean commit and passed gate only) and compare.

    `promote compare` is read-only: promotion to @production stays a manual step.
    `package_flag` is "true" for a candidate that was not rejected, or for any candidate
    when package_rejected is set.
    """
    return dsl.ContainerSpec(
        image=ML_IMAGE,
        command=SHELL,
        args=[
            REGISTER_SCRIPT,
            "register",
            mlflow_run_id,
            comparison.path,
            candidate_version,
            compare_decision,
            package_flag,
            processed_data.path,
            package_rejected,
        ],
    )
