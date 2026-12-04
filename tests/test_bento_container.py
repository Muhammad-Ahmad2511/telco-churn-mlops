"""Docker test for the BentoML serving artifact (spec 12.2: build and run it in Docker).

A stand-in model with the project's 18 input columns is packaged into a temporary
BentoML store, the Bento is built and containerized with `bentoml containerize`, the
image is started with `docker run`, and the same smoke test used for the manual
check (`src.serving.bentoml_smoke_test`) is run against the container.

Skipped when bentoml is not installed or no Docker daemon is reachable. CI runs it
in the "BentoML tests" job, which fails if anything is skipped.
"""

import os
import shutil
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

pytest.importorskip("bentoml")

from test_bento_steps import SAVE_MODEL  # stand-in model script

from src.orchestration import steps
from src.serving.bentoml_smoke_test import call as http_call
from src.serving.bentoml_smoke_test import run as run_smoke_test

ROOT = Path(__file__).resolve().parents[1]


def _docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    result = subprocess.run(
        ["docker", "version", "--format", "{{.Server.Version}}"],
        check=False, capture_output=True, text=True, timeout=60,
    )
    return result.returncode == 0


pytestmark = pytest.mark.skipif(not _docker_available(), reason="no Docker daemon reachable")


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def container(tmp_path_factory):
    """Package, build, containerize and start the Bento; yield its base URL."""
    home = tmp_path_factory.mktemp("bentoml_home")
    env = {**os.environ, "BENTOML_HOME": str(home)}
    subprocess.run([sys.executable, "-c", SAVE_MODEL], cwd=ROOT, env=env, check=True, timeout=300)

    previous = os.environ.get("BENTOML_HOME")
    previous_cwd = Path.cwd()
    os.environ["BENTOML_HOME"] = str(home)
    os.chdir(ROOT)
    try:
        tag = steps.build_bento()
    finally:
        os.chdir(previous_cwd)
        if previous is None:
            os.environ.pop("BENTOML_HOME", None)
        else:
            os.environ["BENTOML_HOME"] = previous

    suffix = uuid.uuid4().hex[:8]
    image = f"telco-churn-bento:test-{suffix}"
    name = f"telco-bento-test-{suffix}"
    subprocess.run(
        [sys.executable, "-m", "bentoml", "containerize", tag, "-t", image],
        cwd=ROOT, env=env, check=True, timeout=1500,
    )
    port = _free_port()
    try:
        subprocess.run(
            ["docker", "run", "-d", "--name", name, "-p", f"127.0.0.1:{port}:3000", image],
            check=True, capture_output=True, text=True, timeout=120,
        )
        base = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if http_call(f"{base}/readyz")[0] == 200:
                break
            time.sleep(2)
        else:
            logs = subprocess.run(
                ["docker", "logs", name], check=False, capture_output=True, text=True
            )
            pytest.fail(f"container not ready within 180 s:\n{logs.stdout}\n{logs.stderr}")
        yield {"url": base, "name": name, "tag": tag}
    finally:
        subprocess.run(["docker", "rm", "-f", name], check=False, capture_output=True, timeout=120)
        subprocess.run(["docker", "rmi", "-f", image], check=False, capture_output=True, timeout=120)


def test_smoke_test_passes_against_the_container(container):
    assert run_smoke_test(container["url"]) == []


def test_container_reports_the_packaged_model_version(container):
    status, info = http_call(f"{container['url']}/model-info", "POST", {})
    assert status == 200
    assert info["model_name"] == "telco-churn-classifier"
    assert info["model_version"] == "2"
    assert info["alias"] == "candidate"


def test_container_rejects_malformed_json_with_400_not_500(container):
    status, _ = http_call(f"{container['url']}/predict", "POST", {"no_instances": []})
    assert status == 400


def test_container_logs_do_not_contain_request_values(container):
    from src.serving.schema import SAMPLE_RECORD

    status, _ = http_call(f"{container['url']}/predict", "POST", {"instances": [SAMPLE_RECORD]})
    assert status == 200
    logs = subprocess.run(
        ["docker", "logs", container["name"]],
        check=False, capture_output=True, text=True, timeout=60,
    )
    assert SAMPLE_RECORD["PaymentMethod"] not in logs.stdout + logs.stderr
