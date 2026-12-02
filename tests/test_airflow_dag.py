"""Structure and branching tests for the Airflow DAG (need Airflow; skipped without it).

They load the DAG file with the real Airflow library. Nothing is scheduled or run.
"""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("airflow")

ROOT = Path(__file__).resolve().parents[1]
DAG_FILE = ROOT / "pipelines" / "airflow" / "dags" / "ml_orchestrator_dag.py"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("ml_orchestrator_dag", DAG_FILE)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def downstream(module, task_id):
    return set(module.dag.get_task(task_id).downstream_task_ids)


def test_the_default_dvc_path_has_the_same_tasks_and_edges_as_before(module):
    assert downstream(module, "ingest") == {"validate"}
    assert downstream(module, "validate") == {"drift_check"}
    assert downstream(module, "skip_retrain") == {"finish"}
    assert downstream(module, "retrain") == {"register_candidate"}
    assert downstream(module, "register_candidate") == {"compare_candidate"}
    assert downstream(module, "compare_candidate") == {"finish"}
    assert {t.task_id for t in module.dag.tasks} == {
        "ingest", "validate", "drift_check", "skip_retrain", "retrain",
        "register_candidate", "compare_candidate", "trigger_kubeflow", "finish",
    }


def test_the_existing_commands_are_unchanged(module):
    def command(task_id):
        return module.dag.get_task(task_id).bash_command

    assert command("ingest").endswith("python -m src.data.ingestion")
    assert command("retrain").endswith("dvc repro --force")
    assert command("register_candidate").endswith("python -m src.models.register")
    assert command("compare_candidate").endswith("python -m src.models.promote compare")


def test_drift_check_has_three_outcomes(module):
    assert downstream(module, "drift_check") == {"skip_retrain", "retrain", "trigger_kubeflow"}
    assert downstream(module, "trigger_kubeflow") == {"finish"}


def test_parameters_default_to_the_existing_behaviour(module):
    assert module.dag.params.dump() == {
        "simulate": "none", "orchestrator": "dvc", "package_rejected": False, "build_image": False,
    }
    assert module.dag.params.get_param("orchestrator").schema["enum"] == ["dvc", "kubeflow"]


def test_trigger_task_submits_once_and_passes_the_step_d_flags(module):
    task = module.dag.get_task("trigger_kubeflow")
    command = task.bash_command
    assert "python -m pipelines.kubeflow.submit_pipeline" in command
    assert '--host "$KFP_HOST"' in command
    assert task.env == {"KFP_HOST": "{{ var.value.KFP_HOST }}"}
    assert task.append_env is True
    assert '--expected-data-md5 \'{{ ti.xcom_pull(task_ids="validate") }}\'' in command
    assert "--package-rejected {{ 'true' if params.package_rejected else 'false' }}" in command
    assert "--build-image {{ 'true' if params.build_image else 'false' }}" in command
    assert task.retries == 0  # a retry would start a second run
    assert task.execution_timeout is not None


def test_trigger_task_renders_kfp_host_from_airflow_variable(module):
    task = module.dag.get_task("trigger_kubeflow")
    expected_host = "http://telco-control-plane:8888"
    context = {"var": SimpleNamespace(value={"KFP_HOST": expected_host})}

    assert task.render_template(task.env, context) == {"KFP_HOST": expected_host}


def test_validation_pushes_its_digest_to_xcom(module):
    task = module.dag.get_task("validate")
    assert task.do_xcom_push is True
    assert "python -m src.data.validation" in task.bash_command


def test_finish_still_runs_when_branches_are_skipped(module):
    assert module.dag.get_task("finish").trigger_rule == "none_failed_min_one_success"


def test_tasks_that_change_state_do_not_retry(module):
    for task_id in ("retrain", "register_candidate", "compare_candidate", "trigger_kubeflow"):
        assert module.dag.get_task(task_id).retries == 0, task_id


def test_promotion_is_not_part_of_the_dag(module):
    for task in module.dag.tasks:
        command = getattr(task, "bash_command", "") or ""
        assert "promote promote" not in command and "rollback" not in command


@pytest.mark.parametrize(
    "returncode, params, expected",
    [
        (0, {}, "skip_retrain"),
        (0, {"orchestrator": "kubeflow"}, "skip_retrain"),
        (2, {}, "retrain"),
        (2, {"orchestrator": "dvc"}, "retrain"),
        (2, {"orchestrator": "kubeflow"}, "trigger_kubeflow"),
    ],
)
def test_drift_branch_choice(module, monkeypatch, returncode, params, expected):
    monkeypatch.setattr(
        module.subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=returncode, stdout="", stderr=""),
    )
    assert module._drift_branch(params) == expected


def test_unexpected_drift_exit_code_fails_the_task(module, monkeypatch):
    monkeypatch.setattr(
        module.subprocess, "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="boom"),
    )
    with pytest.raises(RuntimeError, match="exit code 1"):
        module._drift_branch({"orchestrator": "kubeflow"})


def test_drift_check_still_passes_simulate_to_the_monitor(module, monkeypatch):
    seen = {}

    def fake_run(command, **kwargs):
        seen["command"] = command
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    module._drift_branch({"simulate": "drift", "orchestrator": "kubeflow"})
    assert seen["command"][-3:] == ["--simulate", "drift", "--exit-code"]
