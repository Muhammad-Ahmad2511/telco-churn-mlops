"""Submit the compiled pipeline to Kubeflow Pipelines and wait for the result.

Used by the Airflow DAG (the Airflow -> KFP trigger required by spec 3.4). It needs only
the standard library and PyYAML, so it runs inside the existing Airflow image. It follows
the KFP v2beta1 REST API with the same request shapes as the KFP SDK (the pipeline is the
first YAML document, later documents form the platform spec).

Airflow passes the MD5 of the exact CSV bytes its validation task parsed as the run
parameter expected_data_md5; the pipeline refuses to train on data that does not match it.
When run manually without that argument, this script computes the MD5 from --data-file.

    python -m pipelines.kubeflow.submit_pipeline --host http://localhost:8888
    python -m pipelines.kubeflow.submit_pipeline --no-wait --build-image true

Exit codes in normal waiting mode: 0 only for SUCCEEDED; 1 for any other terminal state
(including SKIPPED) or a timeout; 2 for API/input errors. Invalid CLI arguments also exit 2.
With --no-wait, 0 means submission succeeded only; it does not report the run result.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import ipaddress
import json
import math
import os
import re
import sys
import time
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path

import yaml

DEFAULT_PACKAGE = Path("pipelines/kubeflow/compiled_pipeline.yaml")
DEFAULT_DATA_FILE = Path("data/raw/telco_churn.csv")
DEFAULT_EXPERIMENT = "telco-churn"
FILTER_EQUALS = 1  # KFP list-filter operation code for "equals"
TERMINAL_STATES = {"SUCCEEDED", "SKIPPED", "FAILED", "CANCELED"}
EXIT_OK, EXIT_RUN_FAILED, EXIT_API_ERROR = 0, 1, 2


class KfpApiError(RuntimeError):
    """The KFP API could not be reached or returned an unexpected answer."""


def file_md5(path: Path) -> str:
    """md5 of the file's bytes (same as src.orchestration.steps.file_md5)."""
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _flag(value: str) -> bool:
    if value.lower() not in {"true", "false"}:
        raise argparse.ArgumentTypeError("expected true or false")
    return value.lower() == "true"


def _positive_finite_seconds(value: str) -> float:
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number of seconds")
    return seconds


def _valid_host(host: str | None) -> bool:
    if not host or host != host.strip() or any(char.isspace() for char in host):
        return False
    if "?" in host or "#" in host:
        return False

    candidate = host if "://" in host else f"http://{host}"
    try:
        parts = urllib.parse.urlsplit(candidate)
        port = parts.port
    except ValueError:
        return False

    hostname = parts.hostname
    if not hostname:
        return False
    try:
        if ":" in hostname:
            ipaddress.ip_address(hostname)
        else:
            ascii_hostname = hostname.encode("idna").decode("ascii")
            domain = ascii_hostname[:-1] if ascii_hostname.endswith(".") else ascii_hostname
            labels = domain.split(".")
            if len(domain) > 253 or not all(
                0 < len(label) <= 63
                and label[0].isalnum()
                and label[-1].isalnum()
                and all(char.isalnum() or char == "-" for char in label)
                for label in labels
            ):
                return False
    except (UnicodeError, ValueError):
        return False

    return (
        parts.scheme in {"http", "https"}
        and parts.username is None
        and parts.password is None
        and not parts.netloc.endswith(":")
        and (port is None or port > 0)
    )


class KfpClient:
    def __init__(self, host: str, timeout: float = 30.0) -> None:
        parts = urllib.parse.urlsplit(host if "://" in host else f"http://{host}")
        self.scheme = parts.scheme
        self.netloc = parts.netloc
        self.prefix = parts.path.rstrip("/")
        self.timeout = timeout

    def request(self, method: str, path: str, body: dict | None = None, query: dict | None = None):
        url = f"{self.prefix}{path}"
        if query:
            url += "?" + urllib.parse.urlencode(query)
        connection_class = (
            http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        )
        payload = json.dumps(body) if body is not None else None
        try:
            connection = connection_class(self.netloc, timeout=self.timeout)
            try:
                connection.request(
                    method, url, body=payload, headers={"Content-Type": "application/json"}
                )
                response = connection.getresponse()
                raw = response.read().decode()
                status = response.status
            finally:
                connection.close()
        except (OSError, http.client.HTTPException):
            raise KfpApiError("cannot reach KFP API") from None
        if status >= 400:
            raise KfpApiError(f"{method} {path} returned HTTP {status}: {raw[:300]}")
        if not raw.strip():
            return {}
        try:
            return json.loads(raw)
        except json.JSONDecodeError as error:
            raise KfpApiError(f"{method} {path} returned invalid JSON") from error

    def find_or_create_experiment(self, name: str) -> str:
        predicate = {"operation": FILTER_EQUALS, "key": "display_name", "stringValue": name}
        query = {"filter": json.dumps({"predicates": [predicate]})}
        listing = self.request("GET", "/apis/v2beta1/experiments", query=query)
        found = listing.get("experiments") or []
        if len(found) > 1:
            raise KfpApiError(f"several experiments are named {name!r}")
        if found:
            return found[0]["experiment_id"]
        created = self.request("POST", "/apis/v2beta1/experiments", {"display_name": name})
        return created["experiment_id"]

    def create_run(
        self, experiment_id: str, display_name: str, pipeline_spec: dict, parameters: dict
    ) -> str:
        body = {
            "experiment_id": experiment_id,
            "display_name": display_name,
            "pipeline_spec": pipeline_spec,
            "runtime_config": {"parameters": parameters},
        }
        return self.request("POST", "/apis/v2beta1/runs", body)["run_id"]

    def run_state(self, run_id: str) -> str:
        return self.request("GET", f"/apis/v2beta1/runs/{run_id}").get("state", "UNKNOWN")


def load_pipeline_spec(package: Path) -> dict:
    """Same shape the KFP SDK sends: the pipeline, plus a platform spec when present."""
    documents = [d for d in yaml.safe_load_all(package.read_text(encoding="utf-8")) if d]
    if not documents:
        raise KfpApiError(f"{package} contains no YAML documents")
    pipeline, platform = documents[0], {}
    for extra in documents[1:]:
        platform.update(extra)
    return {"pipeline_spec": pipeline, "platform_spec": platform} if platform else pipeline


def run_parameters(
    data_file: Path,
    package_rejected: bool,
    build_image: bool,
    expected_data_md5: str | None = None,
) -> dict:
    """Build runtime parameters using Airflow's digest or the standalone file fallback."""
    if expected_data_md5 is not None:
        if re.fullmatch(r"[0-9a-fA-F]{32}", expected_data_md5) is None:
            raise KfpApiError("expected data md5 must be a 32-character hexadecimal MD5")
        data_md5 = expected_data_md5.lower()
    else:
        if not data_file.is_file():
            raise KfpApiError(f"data file not found: {data_file}")
        data_md5 = file_md5(data_file)
    return {
        "expected_data_md5": data_md5,
        "package_rejected": package_rejected,
        "build_image": build_image,
    }


def wait_for_run(client: KfpClient, run_id: str, timeout_s: float, poll_s: float, log=print) -> str:
    """Poll until the run reaches a final state; tolerate short API outages."""
    deadline = time.monotonic() + timeout_s
    last_state, failures = None, 0
    while time.monotonic() < deadline:
        try:
            state = client.run_state(run_id)
            failures = 0
        except KfpApiError as error:
            failures += 1
            log(f"poll error ({failures}/5): {error}")
            if failures >= 5:
                raise
            time.sleep(poll_s)
            continue
        if state != last_state:
            log(f"run {run_id}: {state}")
            last_state = state
        if state in TERMINAL_STATES:
            return state
        time.sleep(poll_s)
    return "TIMEOUT"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Submit the compiled KFP pipeline.")
    parser.add_argument("--host", default=os.environ.get("KFP_HOST"))
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--data-file", type=Path, default=DEFAULT_DATA_FILE)
    parser.add_argument(
        "--expected-data-md5",
        help="MD5 captured by Airflow validation; defaults to hashing --data-file",
    )
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--package-rejected", type=_flag, default=False)
    parser.add_argument("--build-image", type=_flag, default=False)
    parser.add_argument(
        "--timeout",
        type=_positive_finite_seconds,
        default=3600,
        help="seconds to wait for the run",
    )
    parser.add_argument(
        "--poll",
        type=_positive_finite_seconds,
        default=15,
        help="seconds between status checks",
    )
    parser.add_argument("--no-wait", action="store_true", help="print the run id and exit")
    args = parser.parse_args(argv)
    if not _valid_host(args.host):
        parser.error("--host or KFP_HOST must be a valid HTTP(S) host")

    try:
        spec = load_pipeline_spec(args.package)
        parameters = run_parameters(
            args.data_file,
            args.package_rejected,
            args.build_image,
            args.expected_data_md5,
        )
        client = KfpClient(args.host)
        experiment_id = client.find_or_create_experiment(args.experiment)
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        run_id = client.create_run(experiment_id, f"telco-churn-training-{stamp}", spec, parameters)
        print(f"submitted run {run_id} (experiment {args.experiment})", flush=True)
        print(f"data md5 sent to the pipeline: {parameters['expected_data_md5']}", flush=True)
        if args.no_wait:
            return EXIT_OK
        state = wait_for_run(
            client, run_id, args.timeout, args.poll, log=lambda m: print(m, flush=True)
        )
    except (KfpApiError, OSError, yaml.YAMLError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_API_ERROR

    print(f"final state: {state}")
    return EXIT_OK if state == "SUCCEEDED" else EXIT_RUN_FAILED


if __name__ == "__main__":
    sys.exit(main())
