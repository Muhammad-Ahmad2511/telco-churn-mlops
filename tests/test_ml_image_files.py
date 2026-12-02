"""Static checks of the component image files (docker/Dockerfile.ml and friends).

They do not build the image.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def _pins(name):
    pins = {}
    for raw in _read(name).splitlines():
        line = raw.strip()
        if line and not line.startswith(("#", "-r")) and "==" in line:
            package, version = line.split("==", 1)
            pins[package.lower()] = version
    return pins


def test_ml_requirements_use_the_projects_pins():
    ml, project, bento = (_pins(n) for n in ("requirements-ml.txt", "requirements.txt",
                                             "requirements-bento.txt"))
    for package, version in ml.items():
        expected = project.get(package) or bento.get(package)
        assert expected == version, f"{package} {version} differs from project pin {expected}"


def test_ml_requirements_leave_out_serving_and_dev_tools():
    ml = _pins("requirements-ml.txt")
    for package in ("flask", "gunicorn", "pytest", "ruff", "prometheus-client"):
        assert package not in ml


def test_dockerfile_uses_the_same_base_as_the_api_image():
    base = re.search(r"^FROM (\S+)", _read("docker/Dockerfile.ml"), re.MULTILINE).group(1)
    api_base = re.search(r"^FROM (\S+)", _read("docker/Dockerfile.api"), re.MULTILINE).group(1)
    assert base == api_base


def test_dockerfile_bakes_in_no_secrets_and_no_datasets():
    text = _read("docker/Dockerfile.ml")
    copies = re.findall(r"^COPY (?:--\S+ )*(.+?)\s+\S+$", text, re.MULTILINE)
    sources = {s for line in copies for s in line.split()}
    assert not {s for s in sources if s in (".", "./") or s.startswith((".env", ".git/"))}
    assert "data/raw/telco_churn.csv" not in sources  # only the DVC pointer file
    assert "telco_churn.csv.dvc" in text


def test_dockerfile_receives_both_commits_as_build_arguments():
    text = _read("docker/Dockerfile.ml")
    for name in ("GIT_COMMIT_SHA", "GIT_TREE_CLEAN", "FEATURE_REPO_COMMIT"):
        assert f"ARG {name}" in text
        assert re.search(rf"{name}=\$\{{{name}\}}", text)


def test_the_image_carries_what_the_lineage_tags_need():
    text = _read("docker/Dockerfile.ml")
    assert "COPY requirements-feast.txt" in text  # feast_version is read from this pin
    assert "DVC_NO_ANALYTICS=true" in text
    assert "core.no_scm true" in text  # DVC runs without git inside the image


def test_every_copied_path_is_allowed_by_the_allow_list_ignore_file():
    ignore = [line.strip() for line in _read("docker/Dockerfile.ml.dockerignore").splitlines()
              if line.strip() and not line.startswith("#")]
    assert ignore[0] in {"*", "**"}, "the ignore file must start with a catch-all exclusion"
    allowed = {line[1:].rstrip("/") for line in ignore if line.startswith("!")}
    for line in re.findall(r"^COPY (.+)$", _read("docker/Dockerfile.ml"), re.MULTILINE):
        source = line.split()[0]
        assert source.rstrip("/") in allowed, f"{source} is copied but not in the ignore allow-list"
    for forbidden in (".env", ".git", "data/raw/telco_churn.csv", ".dvc/config.local"):
        assert forbidden not in allowed


def test_the_orchestration_code_reaches_the_image():
    assert "COPY src src" in _read("docker/Dockerfile.ml")
    assert (ROOT / "src" / "orchestration" / "steps.py").is_file()


def test_build_script_refuses_a_dirty_tree_and_passes_both_commits():
    script = _read("docker/build_ml_image.ps1")
    assert "git status --porcelain" in script and "throw" in script
    assert "GIT_COMMIT_SHA=$sha" in script and "GIT_TREE_CLEAN=true" in script
    assert "FEATURE_REPO_COMMIT=$featureSha" in script
    assert "git log -1 --format=%H -- feature_store" in script
    assert "docker/Dockerfile.ml" in script
