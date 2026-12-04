"""Kubeflow Pipelines v2 definition for the telco-churn training workflow (spec 3.4, 3.11).

    prepare_data -> tune_model_family x3 (parallel pods: LR, RF, HGB) -> select_and_refit
        -> evaluate_gate --[gate passed]--> register_candidate
        --[candidate eligible, or package_rejected]--> package_candidate
        --[build_image]--> bento_build_context -> build_image_with_kaniko

Runtime parameters: expected_data_md5 (required, from Airflow), package_rejected (default
false) and build_image (default false). Compile (needs the SDK from requirements-kfp.txt):

    python -m pipelines.kubeflow.pipeline_definition
"""

import argparse
import operator
from pathlib import Path

from kfp import compiler, dsl

from pipelines.kubeflow.components.common import use_local_image, with_credentials
from pipelines.kubeflow.components.evaluate_component import evaluate_gate
from pipelines.kubeflow.components.image_build_component import (
    bento_build_context,
    build_image_with_kaniko,
)
from pipelines.kubeflow.components.package_component import package_candidate
from pipelines.kubeflow.components.prepare_component import prepare_data
from pipelines.kubeflow.components.register_component import register_candidate
from pipelines.kubeflow.components.train_component import (
    MODEL_FAMILIES,
    select_and_refit,
    tune_model_family,
)

PIPELINE_NAME = "telco-churn-training"
DEFAULT_OUTPUT = Path("pipelines/kubeflow/compiled_pipeline.yaml")
# (memory, cpu) per tuning pod; small enough for the three to run together on a laptop kind node.
FAMILY_RESOURCES = {
    "logistic_regression": ("1G", "1"),
    "random_forest": ("2G", "2"),
    "hist_gradient_boosting": ("1536M", "2"),
}


def _configure(
    task: dsl.PipelineTask,
    memory: str,
    cpu: str,
    project_image: bool = True,
    credentials: bool = True,
):
    """Resource limits and no cached results (steps have side effects).

    Tasks that use the training image never try to pull it; only those that talk to DagsHub
    or MLflow get the credentials Secret.
    """
    task.set_caching_options(False)
    task.set_memory_limit(memory)
    task.set_cpu_limit(cpu)
    if project_image:
        use_local_image(task)
        if credentials:
            with_credentials(task)
    return task


@dsl.pipeline(
    name=PIPELINE_NAME,
    description="Prepare and split data, tune, gate, register, package and optionally build",
)
def telco_churn_pipeline(
    expected_data_md5: str,
    package_rejected: bool = False,
    build_image: bool = False,
):
    prepare = _configure(prepare_data(expected_data_md5=expected_data_md5), "1G", "1")

    # Step B: one pod per model family, all three run in parallel.
    families = {}
    for family in MODEL_FAMILIES:
        task = _configure(
            tune_model_family(
                processed_data=prepare.outputs["processed_data"],
                split_summary=prepare.outputs["split_summary"],
                model_type=family,
            ),
            *FAMILY_RESOURCES[family],
        )
        task.set_display_name(f"tune-{family.replace('_', '-')}")
        families[family] = task.outputs["results"]

    tune = _configure(
        select_and_refit(
            processed_data=prepare.outputs["processed_data"],
            split_summary=prepare.outputs["split_summary"],
            **families,
        ),
        "2G",
        "2",
    )

    evaluate = _configure(
        evaluate_gate(
            metrics=tune.outputs["metrics"], mlflow_run_id=tune.outputs["mlflow_run_id"]
        ),
        "1G",
        "1",
    )

    with dsl.If(evaluate.outputs["gate_passed"] == "true", name="quality-gate-passed"):
        register = _configure(
            register_candidate(
                mlflow_run_id=tune.outputs["mlflow_run_id"],
                processed_data=prepare.outputs["processed_data"],
                package_rejected=package_rejected,
            ),
            "1G",
            "1",
        )
        with dsl.If(register.outputs["package_flag"] == "true", name="candidate-to-package"):
            package = _configure(
                package_candidate(registered=register.outputs["candidate_version"]), "2G", "2"
            )
            with dsl.If(operator.eq(build_image, True), name="image-build-requested"):
                context = _configure(
                    bento_build_context(bento=package.outputs["bento"]),
                    "1G",
                    "1",
                    credentials=False,
                )
                _configure(
                    build_image_with_kaniko(
                        context=context.outputs["context"],
                        image_name=package.outputs["bento_tag"],
                    ),
                    "3G",
                    "2",
                    project_image=False,
                )


def compile_pipeline(output: Path = DEFAULT_OUTPUT) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(pipeline_func=telco_churn_pipeline, package_path=str(output))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile the Kubeflow pipeline to YAML.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(f"compiled {compile_pipeline(args.output)}")


if __name__ == "__main__":
    main()
