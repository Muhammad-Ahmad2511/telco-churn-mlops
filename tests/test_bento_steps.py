"""Real-BentoML tests for the packaging, export and build-context steps (skipped without bentoml).

A temporary BentoML model store is used. The stand-in model has the project's 18 input
columns. The registry download in `package` is not exercised here; the Bento build, export
and context steps it runs are.
"""

import os
import subprocess
import sys
import tarfile
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("bentoml")

from src.orchestration import steps

ROOT = Path(__file__).resolve().parents[1]

SAVE_MODEL = textwrap.dedent(
    """
    import numpy as np
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from src.serving.bentoml_package import package_model
    from src.serving.schema import CATEGORICAL, NUMERIC, to_dataframe

    rng = np.random.default_rng(0)
    rows = []
    for _ in range(200):
        row = {k: str(rng.choice(list(v))) for k, v in CATEGORICAL.items()}
        row.update(SeniorCitizen=int(rng.integers(0, 2)), tenure=int(rng.integers(0, 72)))
        row["MonthlyCharges"] = float(rng.uniform(18, 120))
        row["TotalCharges"] = row["MonthlyCharges"] * row["tenure"]
        rows.append(row)
    X = to_dataframe(rows)
    y = (X["tenure"] < 12).astype(int)
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL)),
                             ("num", "passthrough", list(NUMERIC))])
    model = Pipeline([("pre", pre), ("m", RandomForestClassifier(n_estimators=5, random_state=0))])
    package_model(model.fit(X, y), registry_name="telco-churn-classifier", version="2",
                  alias="candidate", run_id="run-abc", tags={})
    """
)


@pytest.fixture(scope="module")
def bento(tmp_path_factory):
    """Package a stand-in model, then run the real build and export steps once."""
    home = tmp_path_factory.mktemp("bentoml_home")
    env = {**os.environ, "BENTOML_HOME": str(home)}
    subprocess.run([sys.executable, "-c", SAVE_MODEL], cwd=ROOT, env=env, check=True, timeout=300)
    previous = os.environ.get("BENTOML_HOME")
    previous_cwd = Path.cwd()
    os.environ["BENTOML_HOME"] = str(home)
    os.chdir(ROOT)
    try:
        tag = steps.build_bento()
        exported = steps.export_bento(tag, home / "kfp" / "outputs" / "bento" / "data")
        yield {"tag": tag, "exported": exported, "home": home}
    finally:
        os.chdir(previous_cwd)
        if previous is None:
            os.environ.pop("BENTOML_HOME", None)
        else:
            os.environ["BENTOML_HOME"] = previous


def test_the_built_tag_has_no_cli_prefix(bento):
    assert bento["tag"].startswith("telco_churn:")
    assert "__tag__" not in bento["tag"]
    assert steps.BENTO_TAG.fullmatch(bento["tag"])


def test_export_writes_exactly_the_requested_path(bento):
    exported = bento["exported"]
    assert exported.name == "data" and exported.is_file() and exported.stat().st_size > 0
    assert [p.name for p in exported.parent.iterdir()] == ["data"]  # no stray data.bento


def test_the_exported_bento_contains_the_generated_dockerfile(bento):
    with tarfile.open(bento["exported"], "r:*") as archive:
        names = [name.removeprefix("./") for name in archive.getnames()]
    assert "env/docker/Dockerfile" in names
    assert any(name.startswith("models/") for name in names)


def test_exporting_an_unknown_tag_fails(bento, tmp_path):
    previous = os.environ.get("BENTOML_HOME")
    os.environ["BENTOML_HOME"] = str(bento["home"])
    try:
        with pytest.raises(subprocess.CalledProcessError):
            steps.export_bento("telco_churn:doesnotexist", tmp_path / "x")
    finally:
        if previous is None:
            os.environ.pop("BENTOML_HOME", None)
        else:
            os.environ["BENTOML_HOME"] = previous


def test_the_build_context_is_a_gzip_tar_rooted_at_the_bento(bento, tmp_path):
    context = steps.make_build_context(bento["exported"], tmp_path / "out" / "context")
    with tarfile.open(context, "r:gz") as archive:
        names = archive.getnames()
    assert "env/docker/Dockerfile" in names
    for name in names:
        assert not name.startswith(("/", "./", "..")), name
        assert ".." not in name.split("/"), name


def test_a_bento_without_a_dockerfile_is_rejected(tmp_path):
    broken = tmp_path / "broken"
    with tarfile.open(broken, "w:xz") as archive:
        marker = tmp_path / "bento.yaml"
        marker.write_text("service: x")
        archive.add(marker, arcname="bento.yaml")
    with pytest.raises(SystemExit, match="no env/docker/Dockerfile"):
        steps.make_build_context(broken, tmp_path / "ctx")


def test_a_path_escaping_archive_is_not_extracted(tmp_path):
    evil = tmp_path / "evil"
    payload = tmp_path / "payload.txt"
    payload.write_text("x")
    with tarfile.open(evil, "w:xz") as archive:
        archive.add(payload, arcname="../escaped.txt")
    with pytest.raises(tarfile.TarError):  # the "data" extraction filter refuses ../ paths
        steps.make_build_context(evil, tmp_path / "ctx")
    assert not (tmp_path.parent / "escaped.txt").exists()
