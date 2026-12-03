"""Performance check on labelled data (spec §3.12, §3.12A-B). Fake model, no network."""
import json

import numpy as np
import pandas as pd
import pytest

from src.monitoring import performance
from src.serving.schema import FEATURE_ORDER, SAMPLE_RECORD

THRESHOLDS = {"min_recall": 0.60, "min_f1": 0.55}


class ThresholdModel:
    """Predicts churn when MonthlyCharges > 70: a stand-in for the registry model."""

    def predict_proba(self, X):
        p = (X["MonthlyCharges"].to_numpy() > 70).astype(float) * 0.8 + 0.1
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def labelled_frame(n: int = 400, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Rows whose label mostly agrees with ThresholdModel (about 90% accurate)."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame([SAMPLE_RECORD] * n)[list(FEATURE_ORDER)]
    X["MonthlyCharges"] = rng.uniform(20, 120, n).round(2)
    y = pd.Series((X["MonthlyCharges"] > 70).astype("int64"))
    noise = rng.random(n) < 0.1
    y[noise] = 1 - y[noise]
    return X, y


def test_good_model_passes_the_gate():
    X, y = labelled_frame()
    result = performance.evaluate_performance(ThresholdModel(), X, y, THRESHOLDS, min_rows=200)
    assert result["passed"] is True
    assert result["failures"] == []
    assert result["metrics"]["recall"] >= 0.6
    assert result["rows"] == 400


def test_simulated_degradation_fails_the_gate():
    X, y = labelled_frame()
    degraded = performance.degrade_labels(y, flip_share=0.8, seed=1)
    result = performance.evaluate_performance(ThresholdModel(), X, degraded, THRESHOLDS, min_rows=200)
    assert result["passed"] is False
    assert any("recall" in f for f in result["failures"])


def test_degrade_labels_only_turns_non_churners_into_churners():
    _, y = labelled_frame()
    degraded = performance.degrade_labels(y, flip_share=0.3, seed=2)
    assert (degraded[y == 1] == 1).all()
    assert int(degraded.sum() - y.sum()) == round((y == 0).sum() * 0.3)
    assert y.equals(labelled_frame()[1])  # the input is not modified


@pytest.mark.parametrize("share", [0, 1, -0.1, 1.5])
def test_degrade_labels_rejects_invalid_shares(share):
    with pytest.raises(ValueError, match="flip_share"):
        performance.degrade_labels(pd.Series([0, 1, 0]), share)


def test_too_few_rows_are_refused():
    X, y = labelled_frame(n=50)
    with pytest.raises(ValueError, match="at least 200"):
        performance.evaluate_performance(ThresholdModel(), X, y, THRESHOLDS, min_rows=200)


def test_single_class_labels_are_refused():
    X, _ = labelled_frame()
    with pytest.raises(ValueError, match="one class"):
        performance.evaluate_performance(
            ThresholdModel(), X, pd.Series(0, index=X.index), THRESHOLDS, min_rows=200
        )


@pytest.mark.parametrize("raw", [["Yes", "No"], [1, 0], ["true", "false"], [" yes ", "NO"]])
def test_label_encodings_are_accepted(raw):
    assert performance.encode_labels(pd.Series(raw)).tolist() == [1, 0]


def test_unknown_labels_are_rejected():
    with pytest.raises(ValueError, match="unrecognised"):
        performance.encode_labels(pd.Series(["Yes", "maybe"]))


def test_missing_columns_are_reported():
    frame = pd.DataFrame([SAMPLE_RECORD]).drop(columns=["tenure"])
    frame["Churn"] = "Yes"
    with pytest.raises(ValueError, match="tenure"):
        performance.split_features_labels(frame, "Churn")


@pytest.fixture
def labelled_csv(tmp_path):
    X, y = labelled_frame()
    path = tmp_path / "outcomes.csv"
    X.assign(Churn=y.map({1: "Yes", 0: "No"})).to_csv(path, index=False)
    return path


@pytest.fixture
def settings_file(tmp_path):
    path = tmp_path / "monitoring.yaml"
    path.write_text(
        "performance:\n"
        "  min_rows: 200\n"
        f"  report_dir: {(tmp_path / 'out').as_posix()}\n"
        "  simulation:\n"
        "    flip_share: 0.8\n",
        encoding="utf-8",
    )
    return path


def fake_loader(alias):
    return ThresholdModel(), "telco-churn-classifier", "7"


@pytest.mark.parametrize("simulate, passed", [("none", True), ("degrade", False)])
def test_run_writes_a_report_with_model_identity(labelled_csv, settings_file, tmp_path,
                                                 simulate, passed):
    result = performance.run(simulate, str(labelled_csv), seed=1, alias="production",
                             model_loader=fake_loader, settings_path=str(settings_file))
    assert result["passed"] is passed
    saved = json.loads((tmp_path / "out" / "performance_report.json").read_text(encoding="utf-8"))
    assert saved["model_version"] == "7"
    assert saved["alias"] == "production"
    assert saved["passed"] is passed
    assert ("SIMULATED" in saved["label_source"]) is (simulate == "degrade")


@pytest.mark.parametrize("simulate, code", [("none", 0), ("degrade", 2)])
def test_exit_code_signals_retraining(monkeypatch, labelled_csv, settings_file, simulate, code):
    real_run = performance.run

    def run_with_fakes(simulate, labels, seed, alias):
        return real_run(simulate, labels, seed, alias, model_loader=fake_loader,
                        settings_path=str(settings_file))

    monkeypatch.setattr(performance, "run", run_with_fakes)
    argv = ["--labels", str(labelled_csv), "--simulate", simulate, "--seed", "1", "--exit-code"]
    assert performance.main(argv) == code


def test_project_config_has_a_performance_section():
    settings = performance.load_settings()
    assert settings["min_rows"] > 0
    assert 0 < settings["simulation"]["flip_share"] < 1
    assert performance.load_thresholds() == {"min_recall": 0.60, "min_f1": 0.55}
