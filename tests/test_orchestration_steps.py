"""Unit tests for src/orchestration/steps.py (pandas, mlflow and sklearn only).

They use the project's real split, threshold and registration modules, and mock only
MLflow, git and subprocess calls.
"""

import hashlib
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from feature_store_helpers import make_processed

from src.orchestration import steps

SHA = "a" * 40
OTHER_SHA = "b" * 40
CONFIG = """\
data:
  raw_path: data/raw/telco_churn.csv
  processed_path: data/processed/telco_clean.parquet
  target: Churn
  drop_columns: [customerID, gender]
  test_size: 0.2
  val_size: 0.2
  random_state: 42
"""
MODEL_CONFIG = """\
registry:
  model_name: telco-churn-classifier
mlflow:
  experiment_name: telco-churn
thresholds:
  min_recall: 0.60
  min_f1: 0.55
"""


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """A project-shaped working directory with a processed dataset of 300 rows."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "pipeline_config.yaml").write_text(CONFIG, encoding="utf-8")
    (tmp_path / "configs" / "model_params.yaml").write_text(MODEL_CONFIG, encoding="utf-8")
    (tmp_path / "data" / "processed").mkdir(parents=True)
    make_processed(300).to_parquet(tmp_path / "data" / "processed" / "telco_clean.parquet")
    monkeypatch.chdir(tmp_path)
    return tmp_path


# ------------------------------------------------------------------ data identity
def test_md5_matches_hashlib(tmp_path):
    path = tmp_path / "x.csv"
    path.write_bytes(b"a,b\n1,2\n" * 1000)
    assert steps.file_md5(path) == hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def test_verify_data_accepts_identical_data(tmp_path):
    path = tmp_path / "x.csv"
    path.write_bytes(b"a,b\n1,2\n")
    assert steps.verify_data(path, steps.file_md5(path).upper()) == steps.file_md5(path)


def test_verify_data_rejects_different_data(tmp_path):
    path = tmp_path / "x.csv"
    path.write_bytes(b"a,b\n1,2\n")
    with pytest.raises(SystemExit, match="data identity check failed"):
        steps.verify_data(path, "0" * 32)


@pytest.mark.parametrize("expected", ["", "abc", "z" * 32, None])
def test_verify_data_requires_a_real_md5(tmp_path, expected):
    path = tmp_path / "x.csv"
    path.write_bytes(b"x")
    with pytest.raises(SystemExit, match="32-character md5"):
        steps.verify_data(path, expected)


def test_verify_data_rejects_a_missing_file(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        steps.verify_data(tmp_path / "nope.csv", "0" * 32)


# ------------------------------------------------------------------------ split
def test_split_covers_every_row_with_the_configured_shares(workdir):
    summary = steps.write_splits(workdir / "out" / "splits.parquet", workdir / "out" / "s.json")
    rows = {name: info["rows"] for name, info in summary["splits"].items()}
    assert sum(rows.values()) == 300 == summary["total_rows"]
    assert abs(rows["test"] - 60) <= 3 and abs(rows["val"] - 60) <= 3
    assert json.loads((workdir / "out" / "s.json").read_text()) == summary


def test_split_file_has_a_split_column_and_the_target(workdir):
    import pandas as pd

    steps.write_splits(workdir / "splits.parquet", workdir / "s.json")
    frame = pd.read_parquet(workdir / "splits.parquet")
    assert set(frame["split"]) == {"train", "val", "test"}
    assert "Churn" in frame.columns
    assert "customerID" not in frame.columns and "gender" not in frame.columns


def test_split_is_deterministic_and_check_passes(workdir):
    first = steps.write_splits(workdir / "a.parquet", workdir / "a.json")
    second = steps.write_splits(workdir / "b.parquet", workdir / "b.json")
    assert first == second
    steps.check_splits(workdir / "a.json")


def test_check_splits_fails_when_the_data_changed(workdir):
    import pandas as pd

    steps.write_splits(workdir / "a.parquet", workdir / "a.json")
    path = workdir / "data" / "processed" / "telco_clean.parquet"
    frame = pd.read_parquet(path)
    frame.loc[frame.index[0], "MonthlyCharges"] += 1.0
    frame.to_parquet(path)
    with pytest.raises(SystemExit, match="split check failed"):
        steps.check_splits(workdir / "a.json")


def test_check_splits_fails_when_the_summary_was_tampered_with(workdir):
    steps.write_splits(workdir / "a.parquet", workdir / "a.json")
    summary = json.loads((workdir / "a.json").read_text())
    summary["splits"]["train"]["rows"] += 1
    (workdir / "a.json").write_text(json.dumps(summary))
    with pytest.raises(SystemExit, match="split check failed"):
        steps.check_splits(workdir / "a.json")


# --------------------------------------------------- image fallbacks (clean gate)
@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("GIT_COMMIT_SHA", "GIT_TREE_CLEAN", "FEATURE_REPO_COMMIT"):
        monkeypatch.delenv(name, raising=False)


def test_image_commit_is_used_only_when_git_cannot_answer(monkeypatch):
    monkeypatch.setenv("GIT_COMMIT_SHA", SHA)
    monkeypatch.setenv("GIT_TREE_CLEAN", "true")
    wrapped = steps.git_info_with_image_fallback(lambda: ("unknown", True))
    assert wrapped() == (SHA, False)


def test_live_git_wins_and_a_dirty_checkout_stays_dirty(monkeypatch):
    """The clean-commit gate is not weakened: env variables cannot clean a dirty tree."""
    monkeypatch.setenv("GIT_COMMIT_SHA", SHA)
    monkeypatch.setenv("GIT_TREE_CLEAN", "true")
    assert steps.git_info_with_image_fallback(lambda: (OTHER_SHA, True))() == (OTHER_SHA, True)
    assert steps.git_info_with_image_fallback(lambda: (OTHER_SHA, False))() == (OTHER_SHA, False)


@pytest.mark.parametrize("clean", ["false", "", "yes"])
def test_image_fallback_needs_the_clean_flag_to_be_true(monkeypatch, clean):
    monkeypatch.setenv("GIT_COMMIT_SHA", SHA)
    monkeypatch.setenv("GIT_TREE_CLEAN", clean)
    assert steps.git_info_with_image_fallback(lambda: ("unknown", True))() == ("unknown", True)


@pytest.mark.parametrize("sha", ["abc123", "A" * 40, "g" * 40, "a" * 39, ""])
def test_image_fallback_needs_a_full_lowercase_hash(monkeypatch, sha):
    monkeypatch.setenv("GIT_COMMIT_SHA", sha)
    monkeypatch.setenv("GIT_TREE_CLEAN", "true")
    assert steps.git_info_with_image_fallback(lambda: ("unknown", True))() == ("unknown", True)


def test_without_image_variables_the_run_stays_dirty():
    assert steps.git_info_with_image_fallback(lambda: ("unknown", True))() == ("unknown", True)


def test_feature_repo_commit_fallback(monkeypatch):
    def original():
        return {"feast_version": "0.68.0", "feature_repo_commit": "unknown"}

    assert steps.lineage_with_image_fallback(original)()["feature_repo_commit"] == "unknown"
    monkeypatch.setenv("FEATURE_REPO_COMMIT", SHA)
    tags = steps.lineage_with_image_fallback(original)()
    assert tags == {"feast_version": "0.68.0", "feature_repo_commit": SHA}


def test_a_real_feature_repo_commit_is_never_overwritten(monkeypatch):
    monkeypatch.setenv("FEATURE_REPO_COMMIT", SHA)
    def original():
        return {"feature_repo_commit": OTHER_SHA}

    assert steps.lineage_with_image_fallback(original)()["feature_repo_commit"] == OTHER_SHA


def test_fallbacks_are_installed_for_the_call_and_removed_afterwards():
    module = SimpleNamespace(git_info=lambda: ("unknown", True), feature_lineage=dict)
    originals = (module.git_info, module.feature_lineage)
    restore = steps.install_image_fallbacks(module)
    assert (module.git_info, module.feature_lineage) != originals
    restore()
    assert (module.git_info, module.feature_lineage) == originals


def test_a_tune_module_without_lineage_is_tolerated():
    module = SimpleNamespace(git_info=lambda: ("unknown", True))
    steps.install_image_fallbacks(module)()


def test_run_tune_uses_the_fallbacks_exports_the_report_and_restores(workdir, monkeypatch):
    monkeypatch.setenv("GIT_COMMIT_SHA", SHA)
    monkeypatch.setenv("GIT_TREE_CLEAN", "true")
    seen = {}

    def fake_tune(candidate_results=None):
        seen["git"] = fake_module.git_info()
        seen["candidate_results"] = candidate_results
        (workdir / "reports").mkdir(exist_ok=True)
        (workdir / "reports" / "metrics.json").write_text(json.dumps({"mlflow_run_id": "run-42"}))
        return {}, {}, True

    fake_module = SimpleNamespace(
        git_info=lambda: ("unknown", True), feature_lineage=dict, tune=fake_tune
    )
    original = fake_module.git_info
    monkeypatch.setattr(steps.importlib, "import_module", lambda name: fake_module)

    assert steps.run_tune(workdir / "o" / "metrics.json", workdir / "o" / "run_id") == "run-42"
    assert seen["git"] == (SHA, False)
    assert fake_module.git_info is original
    assert (workdir / "o" / "run_id").read_text() == "run-42"
    assert json.loads((workdir / "o" / "metrics.json").read_text())["mlflow_run_id"] == "run-42"
    assert seen["candidate_results"] is None  # single process: candidates trained in tune()


def _result(model_type, f1, **params):
    return {"model_type": model_type, "params": params,
            "val_metrics": {"recall": 0.7, "f1": f1}}


def test_run_tune_family_writes_the_family_results_and_restores(workdir, monkeypatch):
    results = [_result("random_forest", 0.6, max_depth=8)]
    seen = {}

    def fake_family(model_type):
        seen["family"] = model_type
        return results

    fake_module = SimpleNamespace(git_info=lambda: ("unknown", True), feature_lineage=dict,
                                  tune_family=fake_family)
    original = fake_module.git_info
    monkeypatch.setattr(steps.importlib, "import_module", lambda name: fake_module)

    out = workdir / "o" / "rf.json"
    assert steps.run_tune_family("random_forest", out) == results
    assert seen["family"] == "random_forest"
    assert json.loads(out.read_text()) == results
    assert fake_module.git_info is original


def test_run_tune_with_pod_results_passes_them_merged(workdir, monkeypatch):
    files = []
    for name, f1 in (("logistic_regression", 0.62), ("random_forest", 0.63)):
        path = workdir / f"{name}.json"
        path.write_text(json.dumps([_result(name, f1)]))
        files.append(path)
    seen = {}

    def fake_tune(candidate_results=None):
        seen["candidate_results"] = candidate_results
        (workdir / "reports").mkdir(exist_ok=True)
        (workdir / "reports" / "metrics.json").write_text(json.dumps({"mlflow_run_id": "r"}))

    fake_module = SimpleNamespace(git_info=lambda: ("x", False), feature_lineage=dict,
                                  tune=fake_tune)
    monkeypatch.setattr(steps.importlib, "import_module", lambda name: fake_module)
    steps.run_tune(workdir / "m.json", workdir / "id", candidate_results=files)
    assert [r["model_type"] for r in seen["candidate_results"]] == [
        "logistic_regression", "random_forest"]


@pytest.mark.parametrize("content", ["[]", "{}"])
def test_empty_pod_results_are_rejected(workdir, content):
    path = workdir / "empty.json"
    path.write_text(content)
    with pytest.raises(SystemExit, match="no candidate results"):
        steps.load_candidate_results([path])


def test_cli_accepts_the_parallel_tuning_commands():
    parser = steps.build_parser()
    args = parser.parse_args(["tune-family", "--model-type", "random_forest",
                              "--results-out", "r.json"])
    assert (args.model_type, args.results_out) == ("random_forest", "r.json")
    args = parser.parse_args(["tune", "--metrics-out", "m", "--run-id-out", "i",
                              "--candidate-results", "a", "b", "c"])
    assert args.candidate_results == ["a", "b", "c"]
    assert parser.parse_args(["tune", "--metrics-out", "m", "--run-id-out", "i"]
                             ).candidate_results is None


# ------------------------------------------------------------------- evaluate
def _run(tags, metrics=None):
    return SimpleNamespace(data=SimpleNamespace(tags=tags, metrics=metrics or {}))


GOOD = {"accuracy": 0.76, "precision": 0.53, "recall": 0.77, "f1": 0.63, "roc_auc": 0.84}
BAD = {**GOOD, "recall": 0.40}


def _write_metrics(path, test):
    path.write_text(json.dumps({"mlflow_run_id": "r", "test": test}), encoding="utf-8")


def test_gate_passes_when_thresholds_and_mlflow_agree(workdir, monkeypatch):
    import mlflow

    _write_metrics(workdir / "m.json", GOOD)
    monkeypatch.setattr(mlflow, "get_run", lambda rid: _run({"quality_gate": "passed"}, GOOD))
    assert steps.evaluate(workdir / "m.json", "r", workdir / "gate") is True
    assert (workdir / "gate").read_text() == "true"


def test_gate_fails_cleanly_below_the_thresholds(workdir, monkeypatch):
    import mlflow

    _write_metrics(workdir / "m.json", BAD)
    monkeypatch.setattr(mlflow, "get_run", lambda rid: _run({"quality_gate": "failed"}, BAD))
    assert steps.evaluate(workdir / "m.json", "r", workdir / "gate") is False
    assert (workdir / "gate").read_text() == "false"


def test_gate_rejects_an_mlflow_run_with_a_different_verdict(workdir, monkeypatch):
    import mlflow

    _write_metrics(workdir / "m.json", GOOD)
    monkeypatch.setattr(mlflow, "get_run", lambda rid: _run({"quality_gate": "failed"}, GOOD))
    with pytest.raises(SystemExit, match="says quality_gate=failed"):
        steps.evaluate(workdir / "m.json", "r", workdir / "gate")


def test_gate_accepts_full_precision_mlflow_metrics_rounded_in_the_report(workdir, monkeypatch):
    # Real case from the first KFP run: metrics.json said 0.758, MLflow 0.7579843860894251.
    import mlflow

    _write_metrics(workdir / "m.json", {**GOOD, "accuracy": 0.758})
    logged = {**GOOD, "accuracy": 0.7579843860894251}
    monkeypatch.setattr(mlflow, "get_run", lambda rid: _run({"quality_gate": "passed"}, logged))
    assert steps.evaluate(workdir / "m.json", "r", workdir / "gate") is True


@pytest.mark.parametrize("logged", [{}, {**GOOD, "f1": 0.5}, {**GOOD, "f1": 0.6302}])
def test_gate_rejects_metrics_missing_or_different_in_mlflow(workdir, monkeypatch, logged):
    import mlflow

    _write_metrics(workdir / "m.json", GOOD)
    monkeypatch.setattr(mlflow, "get_run", lambda rid: _run({"quality_gate": "passed"}, logged))
    with pytest.raises(SystemExit, match="metric"):
        steps.evaluate(workdir / "m.json", "r", workdir / "gate")


# ------------------------------------------------------- registration gate
@pytest.mark.parametrize(
    "tags, message",
    [
        ({"quality_gate": "failed", "git_dirty": "False"}, "quality gate"),
        ({"git_dirty": "False"}, "quality gate"),
        ({"quality_gate": "passed", "git_dirty": "True"}, "clean commit"),
        ({"quality_gate": "passed"}, "clean commit"),
        ({"quality_gate": "passed", "git_dirty": "unknown"}, "clean commit"),
    ],
)
def test_only_clean_gate_passed_runs_are_registrable(tags, message):
    with pytest.raises(SystemExit, match=message):
        steps.check_run_registrable(tags, "r")


def test_a_clean_gate_passed_run_is_registrable():
    steps.check_run_registrable({"quality_gate": "passed", "git_dirty": "False"}, "r")


def test_parse_decision():
    assert steps.parse_decision("INFO Decision: REJECT (f1 0.6289 < 0.634)") == "REJECT"
    assert steps.parse_decision("x\nINFO Decision: promote ok") == "PROMOTE"
    assert steps.parse_decision("nothing here") is None


@pytest.mark.parametrize(
    "decision, rejected, expected",
    [("REJECT", False, False), ("REJECT", True, True), ("PROMOTE", False, True),
     (None, False, False), (None, True, True)],
)
def test_package_decision(decision, rejected, expected):
    assert steps.package_wanted(decision, rejected) is expected


REGISTERED: list[str] = []


@pytest.fixture
def registration(workdir, monkeypatch):
    import mlflow

    REGISTERED.clear()
    fake_register = SimpleNamespace(register=lambda run_id: REGISTERED.append(run_id) or "7")
    real_import = steps.importlib.import_module
    monkeypatch.setattr(
        steps.importlib,
        "import_module",
        lambda name: fake_register if name == "src.models.register" else real_import(name),
    )
    monkeypatch.setattr(
        mlflow, "get_run", lambda rid: _run({"quality_gate": "passed", "git_dirty": "False"})
    )

    def compare(output, code=0):
        monkeypatch.setattr(
            steps.subprocess, "run",
            lambda *a, **k: subprocess.CompletedProcess(a, code, stdout=output, stderr=""),
        )

    compare("INFO Decision: REJECT (f1 0.6289 < production 0.6289 + 0.005)\n")
    return SimpleNamespace(dir=workdir, compare=compare, monkeypatch=monkeypatch, mlflow=mlflow)


def _register(reg, package_rejected=False):
    d = reg.dir
    return steps.register_candidate(
        "run-1", d / "cmp", d / "ver", d / "dec", d / "pkg", package_rejected
    )


def test_registration_writes_version_decision_and_package_flag(registration):
    assert _register(registration) == "7"
    d = registration.dir
    assert REGISTERED == ["run-1"]
    assert (d / "ver").read_text() == "7" and (d / "dec").read_text() == "REJECT"
    assert (d / "pkg").read_text() == "false"
    assert "Decision: REJECT" in (d / "cmp").read_text()


def test_a_rejected_candidate_is_packaged_only_when_asked(registration):
    _register(registration, package_rejected=True)
    assert (registration.dir / "pkg").read_text() == "true"


def test_an_improved_candidate_is_packaged(registration):
    registration.compare("INFO Decision: PROMOTE (f1 0.66 >= 0.634)\n")
    _register(registration)
    assert (registration.dir / "pkg").read_text() == "true"


def test_an_unreadable_comparison_is_recorded_and_not_packaged(registration):
    registration.compare("no decision line\n")
    _register(registration)
    assert (registration.dir / "dec").read_text() == "UNKNOWN"
    assert (registration.dir / "pkg").read_text() == "false"


def test_a_failed_comparison_stops_the_step(registration):
    registration.compare("boom", code=1)
    with pytest.raises(SystemExit, match="promote compare failed"):
        _register(registration)


@pytest.mark.parametrize(
    "tags", [{"quality_gate": "passed", "git_dirty": "True"}, {"quality_gate": "failed"}]
)
def test_unclean_or_failed_runs_are_never_registered(registration, tags):
    registration.monkeypatch.setattr(registration.mlflow, "get_run", lambda rid: _run(tags))
    with pytest.raises(SystemExit):
        _register(registration)
    assert REGISTERED == []  # the registration module was never called


def test_the_module_never_promotes_or_rolls_back():
    source = Path(steps.__file__).read_text(encoding="utf-8")
    assert not re.search(r'"promote",\s*"(promote|rollback|init)"', source)
    assert '"rollback"' not in source


# ---------------------------------------------------------- Bento output handling
def _fake_bentoml(monkeypatch, stdout):
    monkeypatch.setattr(
        steps, "_bentoml", lambda *a: subprocess.CompletedProcess(a, 0, stdout=stdout, stderr="")
    )


def test_the_bento_tag_prefix_is_stripped(monkeypatch):
    _fake_bentoml(monkeypatch, "__tag__:telco_churn:a7ztikxlyctev37y\n")
    assert steps.build_bento() == "telco_churn:a7ztikxlyctev37y"


def test_log_lines_before_the_tag_are_ignored(monkeypatch):
    _fake_bentoml(monkeypatch, "Building Bento...\n\n__tag__:telco_churn:abc123\n")
    assert steps.build_bento() == "telco_churn:abc123"


@pytest.mark.parametrize("out", ["", "\n\n", "Successfully built Bento\n", "__tag__:bad tag\n"])
def test_unexpected_build_output_is_an_error(monkeypatch, out):
    _fake_bentoml(monkeypatch, out)
    with pytest.raises(SystemExit):
        steps.build_bento()


def test_cli_parses_every_command_and_a_boolean_flag(tmp_path):
    parser = steps.build_parser()
    assert parser.parse_args(["verify-data", "--file", "f", "--expected-md5", "m"]).command
    assert parser.parse_args(["check-splits", "--summary", "s"]).summary == "s"
    args = parser.parse_args(
        ["register", "--run-id", "r", "--comparison-out", "a", "--version-out", "b",
         "--decision-out", "c", "--package-out", "d", "--package-rejected", "TRUE"]
    )
    assert steps._as_bool(args.package_rejected) is True
    assert steps._as_bool("false") is False and steps._as_bool(True) is True
