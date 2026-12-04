"""Compile-time tests for the Kubeflow pipeline (need the KFP SDK; skipped without it).

They check the compiled definition. They do not run anything on a cluster.
"""

import importlib
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

pytest.importorskip("kfp")
pipeline_module = importlib.import_module("pipelines.kubeflow.pipeline_definition")
common = importlib.import_module("pipelines.kubeflow.components.common")

COMPONENTS = "pipelines.kubeflow.components"
ROOT = Path(__file__).resolve().parents[1]
COMMITTED = ROOT / "pipelines" / "kubeflow" / "compiled_pipeline.yaml"


def _script(module, name):
    return getattr(importlib.import_module(f"{COMPONENTS}.{module}"), name)


SCRIPTS = {
    "exec-prepare-data": _script("prepare_component", "PREPARE_SCRIPT"),
    "exec-tune-model-family": _script("train_component", "TUNE_FAMILY_SCRIPT"),
    "exec-tune-model-family-2": _script("train_component", "TUNE_FAMILY_SCRIPT"),
    "exec-tune-model-family-3": _script("train_component", "TUNE_FAMILY_SCRIPT"),
    "exec-select-and-refit": _script("train_component", "SELECT_SCRIPT"),
    "exec-evaluate-gate": _script("evaluate_component", "EVALUATE_SCRIPT"),
    "exec-register-candidate": _script("register_component", "REGISTER_SCRIPT"),
    "exec-package-candidate": _script("package_component", "PACKAGE_SCRIPT"),
    "exec-bento-build-context": _script("image_build_component", "CONTEXT_SCRIPT"),
}
PROJECT_IMAGE_EXECUTORS = set(SCRIPTS)
FAMILY_TASKS = ("tune-model-family", "tune-model-family-2", "tune-model-family-3")


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    path = pipeline_module.compile_pipeline(tmp_path_factory.mktemp("kfp") / "pipeline.yaml")
    text = path.read_text(encoding="utf-8")
    documents = list(yaml.safe_load_all(text))
    assert len(documents) == 2, "no platform spec: tasks are missing their Kubernetes settings"
    return {"text": text, "pipeline": documents[0], "platform": documents[1]}


def _dag(compiled, component):
    return compiled["pipeline"]["components"][component]["dag"]["tasks"]


def _all_tasks(compiled):
    tasks = dict(compiled["pipeline"]["root"]["dag"]["tasks"])
    for name, component in compiled["pipeline"]["components"].items():
        if name.startswith("comp-condition"):
            tasks.update(component["dag"]["tasks"])
    return tasks


def _producer(task, kind, name):
    spec = task["inputs"][kind][name]
    return (spec.get("taskOutputArtifact") or spec.get("taskOutputParameter") or {}).get(
        "producerTask"
    )


# ------------------------------------------------------------------- the graph
def test_all_components_and_the_three_conditions_exist(compiled):
    assert set(compiled["pipeline"]["components"]) == {
        "comp-prepare-data", "comp-tune-model-family", "comp-tune-model-family-2",
        "comp-tune-model-family-3", "comp-select-and-refit", "comp-evaluate-gate",
        "comp-register-candidate",
        "comp-package-candidate", "comp-bento-build-context", "comp-build-image-with-kaniko",
        "comp-condition-1", "comp-condition-2", "comp-condition-3",
    }


def test_step_order_matches_the_specification(compiled):
    root = compiled["pipeline"]["root"]["dag"]["tasks"]
    assert root["prepare-data"].get("dependentTasks", []) == []
    for name in FAMILY_TASKS:  # only on prepare-data, so the three pods run in parallel
        assert root[name]["dependentTasks"] == ["prepare-data"], name
    assert root["select-and-refit"]["dependentTasks"] == ["prepare-data", *FAMILY_TASKS]
    assert root["evaluate-gate"]["dependentTasks"] == ["select-and-refit"]
    assert "evaluate-gate" in root["condition-1"]["dependentTasks"]
    inner_one = _dag(compiled, "comp-condition-1")
    inner_two = _dag(compiled, "comp-condition-2")
    assert "register-candidate" in inner_one["condition-2"]["dependentTasks"]
    assert "package-candidate" in inner_two["condition-3"]["dependentTasks"]
    assert _dag(compiled, "comp-condition-3")["build-image-with-kaniko"]["dependentTasks"] == [
        "bento-build-context"
    ]


def test_each_stage_only_runs_when_its_condition_holds(compiled):
    root = compiled["pipeline"]["root"]["dag"]["tasks"]
    first = root["condition-1"]["triggerPolicy"]["condition"]
    assert "gate_passed" in first and first.endswith("== 'true'")
    second = _dag(compiled, "comp-condition-1")["condition-2"]["triggerPolicy"]["condition"]
    assert "package_flag" in second and second.endswith("== 'true'")
    third = _dag(compiled, "comp-condition-2")["condition-3"]["triggerPolicy"]["condition"]
    assert "build_image" in third and third.endswith("== true")


def test_the_gate_is_not_enforced_by_crashing_the_training_step():
    for name in ("exec-tune-model-family", "exec-select-and-refit"):
        assert "--enforce-gate" not in SCRIPTS[name]


def test_one_tuning_pod_per_configured_model_family(compiled):
    train = importlib.import_module(f"{COMPONENTS}.train_component")
    config = yaml.safe_load((ROOT / "configs" / "model_params.yaml").read_text(encoding="utf-8"))
    assert list(train.MODEL_FAMILIES) == list(config["tuning"]["candidates"])
    root = compiled["pipeline"]["root"]["dag"]["tasks"]
    families = [root[t]["inputs"]["parameters"]["model_type"]["runtimeValue"]["constant"]
                for t in FAMILY_TASKS]
    assert families == list(train.MODEL_FAMILIES)
    assert [root[t]["taskInfo"]["name"] for t in FAMILY_TASKS] == [
        "tune-" + f.replace("_", "-") for f in train.MODEL_FAMILIES]


def test_the_selection_step_gets_every_family_result(compiled):
    select = compiled["pipeline"]["root"]["dag"]["tasks"]["select-and-refit"]
    train = importlib.import_module(f"{COMPONENTS}.train_component")
    producers = {name: _producer(select, "artifacts", name) for name in train.MODEL_FAMILIES}
    assert producers == dict(zip(train.MODEL_FAMILIES, FAMILY_TASKS, strict=True))
    assert "--candidate-results" in SCRIPTS["exec-select-and-refit"]
    assert "steps tune-family" in SCRIPTS["exec-tune-model-family"]


def test_component_outputs_feed_later_stages(compiled):
    tasks = _all_tasks(compiled)
    for name in (*FAMILY_TASKS, "select-and-refit"):
        assert _producer(tasks[name], "artifacts", "processed_data") == "prepare-data"
        assert _producer(tasks[name], "artifacts", "split_summary") == "prepare-data"
    assert _producer(tasks["evaluate-gate"], "artifacts", "metrics") == "select-and-refit"
    assert _producer(tasks["evaluate-gate"], "parameters", "mlflow_run_id") == "select-and-refit"
    # Across a condition boundary a value travels as a channel: package-candidate reads the
    # channel, and the enclosing condition task fills it from register-candidate.
    channel = "pipelinechannel--register-candidate-candidate_version"
    assert tasks["package-candidate"]["inputs"]["parameters"]["registered"] == {
        "componentInputParameter": channel
    }
    gate = _dag(compiled, "comp-condition-1")["condition-2"]
    assert _producer(gate, "parameters", channel) == "register-candidate"
    kaniko = tasks["build-image-with-kaniko"]
    assert _producer(kaniko, "artifacts", "context") == "bento-build-context"
    condition_one = compiled["pipeline"]["root"]["dag"]["tasks"]["condition-1"]
    names = condition_one["inputs"]["parameters"]
    producers = {_producer(condition_one, "parameters", n) for n in names}
    assert {"select-and-refit", "evaluate-gate"} <= producers


def test_runtime_parameters(compiled):
    params = compiled["pipeline"]["root"]["inputDefinitions"]["parameters"]
    assert params["expected_data_md5"] == {"parameterType": "STRING"}  # required, no default
    for name in ("package_rejected", "build_image"):
        assert params[name]["parameterType"] == "BOOLEAN" and params[name]["defaultValue"] is False
    prepare = compiled["pipeline"]["root"]["dag"]["tasks"]["prepare-data"]
    assert prepare["inputs"]["parameters"]["expected_data_md5"] == {
        "componentInputParameter": "expected_data_md5"
    }


# ------------------------------------------------------- images, secrets, limits
def test_images(compiled):
    executors = compiled["pipeline"]["deploymentSpec"]["executors"]
    for name, spec in executors.items():
        expected = common.KANIKO_IMAGE if "kaniko" in name else common.ML_IMAGE
        assert spec["container"]["image"] == expected, name
    assert not common.ML_IMAGE.endswith(":latest") and ":" in common.ML_IMAGE
    assert re.search(r":v\d+\.\d+\.\d+$", common.KANIKO_IMAGE)
    assert "gcr.io/kaniko-project" not in common.KANIKO_IMAGE  # frozen, unmaintained images


def test_credentials_only_reach_the_tasks_that_need_them(compiled):
    executors = compiled["platform"]["platforms"]["kubernetes"]["deploymentSpec"]["executors"]
    needs_credentials = PROJECT_IMAGE_EXECUTORS - {"exec-bento-build-context"}
    for name in needs_credentials:
        secrets = executors[name]["secretAsEnv"]
        assert [s["secretName"] for s in secrets] == [common.CREDENTIALS_SECRET], name
        assert {k["envVar"] for k in secrets[0]["keyToEnv"]} == set(common.CREDENTIAL_KEYS), name
    for name in ("exec-bento-build-context", "exec-build-image-with-kaniko"):
        assert not executors.get(name, {}).get("secretAsEnv"), name
    text = compiled["text"]
    assert "dagshub.com" not in text
    assert not re.search(r"://[^/\s:@]+:[^/\s@]+@", text)


def test_the_local_image_is_never_pulled(compiled):
    executors = compiled["platform"]["platforms"]["kubernetes"]["deploymentSpec"]["executors"]
    for name in PROJECT_IMAGE_EXECUTORS:
        assert executors[name]["imagePullPolicy"] == "IfNotPresent", name
    assert "imagePullPolicy" not in executors.get("exec-build-image-with-kaniko", {})


def test_cached_results_are_not_reused(compiled):
    for name, task in _all_tasks(compiled).items():
        if name.startswith("condition-"):
            continue
        assert not (task.get("cachingOptions") or {}).get("enableCache"), name


def test_resource_limits_are_set_everywhere(compiled):
    limits = {n: s["container"]["resources"]
              for n, s in compiled["pipeline"]["deploymentSpec"]["executors"].items()}
    assert limits["exec-select-and-refit"]["resourceMemoryLimit"] == "2G"
    family_memory = [limits[f"exec-{t}"]["resourceMemoryLimit"] for t in FAMILY_TASKS]
    assert family_memory == ["1G", "2G", "1536M"]  # LR, RF, HGB; ~4.5 GB when run together
    assert limits["exec-build-image-with-kaniko"]["resourceMemoryLimit"] == "3G"
    assert all("resourceMemoryLimit" in r for r in limits.values())


# ----------------------------------------------------------- script contracts
def test_every_positional_argument_is_passed_and_used(compiled):
    """$1..$n of each script must be exactly the placeholders the compiler passes."""
    executors = compiled["pipeline"]["deploymentSpec"]["executors"]
    for name, script in SCRIPTS.items():
        args = executors[name]["container"]["args"]
        assert args[0].strip() == script.strip(), name
        passed = len(args) - 2  # args[1] is $0, the label
        used = sorted({int(n) for n in re.findall(r"\$([1-9])", script)})
        assert used == list(range(1, passed + 1)), f"{name}: passes {passed}, script uses {used}"


def test_the_data_identity_check_runs_before_anything_reads_the_data():
    script = SCRIPTS["exec-prepare-data"]
    order = [script.index(x) for x in
             ("dvc pull", "steps verify-data", "src.data.validation", "src.features.preprocessing",
              "steps splits")]
    assert order == sorted(order)
    assert "set -x" not in script and "set +x" in script


def test_training_verifies_the_split_before_tuning():
    for name in ("exec-tune-model-family", "exec-select-and-refit"):
        script = SCRIPTS[name]
        assert script.index("check-splits") < script.index("steps tune"), name


def test_registration_goes_through_the_checked_step_and_never_promotes():
    assert "steps register" in SCRIPTS["exec-register-candidate"]
    for name, script in SCRIPTS.items():
        assert "promote promote" not in script and "rollback" not in script, name


def test_kaniko_builds_without_pushing_from_the_bento_dockerfile(compiled):
    container = compiled["pipeline"]["deploymentSpec"]["executors"][
        "exec-build-image-with-kaniko"]["container"]
    args = container["args"]
    assert container["command"] == ["/kaniko/executor"]
    assert "--no-push" in args and "--tar-path" in args
    assert args[args.index("--dockerfile") + 1] == "env/docker/Dockerfile"
    context = args[args.index("--context") + 1]
    # Regression (KFP run c757e9cd): a {"Concat": [...]} placeholder reached kaniko unresolved.
    # A plain string with the placeholder inside is substituted by the launcher.
    assert context == "tar://{{$.inputs.artifacts['context'].path}}"
    assert "--destination" in args


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX shell")
@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_shell_scripts_parse(name):
    result = subprocess.run(["sh", "-n", "-c", SCRIPTS[name]], check=False,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------- reproducibility
def test_compilation_is_deterministic(compiled, tmp_path):
    again = pipeline_module.compile_pipeline(tmp_path / "again.yaml")
    assert again.read_text(encoding="utf-8") == compiled["text"]


@pytest.mark.skipif(not COMMITTED.exists(), reason="compiled_pipeline.yaml not generated yet")
def test_committed_yaml_matches_the_current_definition(compiled):
    assert COMMITTED.read_text(encoding="utf-8") == compiled["text"], (
        "compiled_pipeline.yaml is out of date: run "
        "python -m pipelines.kubeflow.pipeline_definition"
    )
