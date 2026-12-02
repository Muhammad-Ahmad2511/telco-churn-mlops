"""Tests for the Airflow -> Kubeflow trigger (pipelines/kubeflow/submit_pipeline.py).

A fake KFP API server follows the v2beta1 routes and request shapes used by the KFP SDK.
These tests do not prove the script works against a real KFP server.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

from pipelines.kubeflow import submit_pipeline as sp
from src.orchestration.steps import file_md5 as steps_md5

PIPELINE_YAML = """\
pipelineInfo:
  name: demo
root:
  dag: {}
---
platforms:
  kubernetes:
    deploymentSpec: {}
"""
DATA = b"customerID,Churn\nA,1\nB,0\n"


class FakeKfp:
    def __init__(self):
        self.experiments = {}
        self.runs = {}
        self.requests = []
        self.states = ["PENDING", "RUNNING", "SUCCEEDED"]
        self.fail_polls = 0
        self.malformed_json = False
        self.lock = threading.Lock()


def make_server(state: FakeKfp):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, payload):
            raw = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_raw(self, code, raw):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _body(self):
            length = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(length)) if length else {}

        def handle_get(self):
            parts = urlsplit(self.path)
            with state.lock:
                state.requests.append(("GET", parts.path, parse_qs(parts.query)))
                if state.malformed_json:
                    return self._send_raw(200, b"{")
                if parts.path == "/apis/v2beta1/experiments":
                    flt = json.loads(parse_qs(parts.query)["filter"][0])
                    name = flt["predicates"][0]["stringValue"]
                    found = [e for e in state.experiments.values() if e["display_name"] == name]
                    return self._send(200, {"experiments": found, "total_size": len(found)})
                if parts.path.startswith("/apis/v2beta1/runs/"):
                    if state.fail_polls > 0:
                        state.fail_polls -= 1
                        return self._send(500, {"error": "boom"})
                    run_id = parts.path.rsplit("/", 1)[1]
                    index = state.runs[run_id]["polls"]
                    state.runs[run_id]["polls"] += 1
                    now = state.states[min(index, len(state.states) - 1)]
                    return self._send(200, {"run_id": run_id, "state": now})
            return self._send(404, {"error": "not found"})

        def handle_post(self):
            body = self._body()
            with state.lock:
                state.requests.append(("POST", self.path, body))
                if self.path == "/apis/v2beta1/experiments":
                    exp_id = f"exp-{len(state.experiments) + 1}"
                    state.experiments[exp_id] = {"experiment_id": exp_id, **body}
                    return self._send(200, state.experiments[exp_id])
                if self.path == "/apis/v2beta1/runs":
                    run_id = f"run-{len(state.runs) + 1}"
                    state.runs[run_id] = {"polls": 0, "body": body}
                    return self._send(200, {"run_id": run_id, "state": "PENDING"})
            return self._send(404, {"error": "not found"})

    Handler.do_GET = Handler.handle_get
    Handler.do_POST = Handler.handle_post
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def kfp(tmp_path):
    state = FakeKfp()
    server = make_server(state)
    state.package = tmp_path / "pipeline.yaml"
    state.package.write_text(PIPELINE_YAML, encoding="utf-8")
    state.data = tmp_path / "telco_churn.csv"
    state.data.write_bytes(DATA)
    state.host = f"http://127.0.0.1:{server.server_address[1]}"
    yield state
    server.shutdown()
    server.server_close()


def run_main(kfp, *extra):
    return sp.main(["--host", kfp.host, "--package", str(kfp.package),
                    "--data-file", str(kfp.data), "--poll", "0.01", *extra])


def test_valid_kfp_host_environment_is_used(kfp, monkeypatch):
    monkeypatch.setenv("KFP_HOST", kfp.host)

    assert sp.main([
        "--package", str(kfp.package), "--data-file", str(kfp.data), "--no-wait",
    ]) == sp.EXIT_OK
    assert any(request[:2] == ("GET", "/apis/v2beta1/experiments") for request in kfp.requests)


def test_host_path_prefix_is_included_in_request_path(monkeypatch):
    request_paths = []

    class Response:
        status = 200

        def read(self):
            return b"{}"

    class Connection:
        def __init__(self, netloc, timeout):
            pass

        def request(self, method, path, body=None, headers=None):
            request_paths.append(path)

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(sp.http.client, "HTTPConnection", Connection)
    client = sp.KfpClient("example.invalid/some-path")
    client.request("GET", "/apis/v2beta1/healthz")

    assert request_paths == ["/some-path/apis/v2beta1/healthz"]


def test_missing_host_fails_before_api_requests(kfp, monkeypatch, capsys):
    monkeypatch.delenv("KFP_HOST", raising=False)

    with pytest.raises(SystemExit) as error:
        sp.main(["--package", str(kfp.package), "--data-file", str(kfp.data)])

    assert error.value.code == 2
    assert "must be a valid HTTP(S) host" in capsys.readouterr().err
    assert kfp.requests == []


@pytest.mark.parametrize(
    ("source", "host"),
    [
        ("argument", ""),
        ("argument", "bad host"),
        ("argument", "bad^host"),
        ("argument", "ftp://invalid"),
        ("argument", "bad:port"),
        ("argument", "example.invalid?tenant=value"),
        ("argument", "example.invalid#section"),
        ("environment", ""),
        ("environment", "bad host"),
        ("environment", "bad^host"),
        ("environment", "ftp://invalid"),
        ("environment", "bad:port"),
        ("environment", "example.invalid?tenant=value"),
        ("environment", "example.invalid#section"),
    ],
    ids=[
        "empty-argument",
        "malformed-argument",
        "invalid-hostname-character-argument",
        "unsupported-scheme-argument",
        "invalid-port-argument",
        "query-argument",
        "fragment-argument",
        "empty-environment",
        "malformed-environment",
        "invalid-hostname-character-environment",
        "unsupported-scheme-environment",
        "invalid-port-environment",
        "query-environment",
        "fragment-environment",
    ],
)
def test_invalid_host_fails_before_api_requests(kfp, monkeypatch, capsys, source, host):
    monkeypatch.delenv("KFP_HOST", raising=False)
    args = ["--package", str(kfp.package), "--data-file", str(kfp.data)]
    if source == "argument":
        args.extend(["--host", host])
    else:
        monkeypatch.setenv("KFP_HOST", host)

    with pytest.raises(SystemExit) as error:
        sp.main(args)

    error_output = capsys.readouterr().err
    assert error.value.code == 2
    assert "must be a valid HTTP(S) host" in error_output
    if host and host in error_output:
        pytest.fail("host value was included in validation output")
    assert kfp.requests == []


def run_posts(kfp):
    return [r for r in kfp.requests if r[:2] == ("POST", "/apis/v2beta1/runs")]


def test_the_two_md5_implementations_agree(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(DATA * 5000)
    assert sp.file_md5(path) == steps_md5(path)


def test_pipeline_spec_includes_platform_spec_like_the_sdk(tmp_path):
    package = tmp_path / "p.yaml"
    package.write_text(PIPELINE_YAML, encoding="utf-8")
    spec = sp.load_pipeline_spec(package)
    assert set(spec) == {"pipeline_spec", "platform_spec"}
    assert "platforms" in spec["platform_spec"]


def test_single_document_package_is_sent_as_is(tmp_path):
    package = tmp_path / "p.yaml"
    package.write_text("pipelineInfo:\n  name: demo\n", encoding="utf-8")
    assert sp.load_pipeline_spec(package) == {"pipelineInfo": {"name": "demo"}}


def test_successful_run_sends_the_data_md5_and_the_flags(kfp, capsys):
    assert run_main(kfp) == sp.EXIT_OK
    out = capsys.readouterr().out
    assert "submitted run run-1" in out and "final state: SUCCEEDED" in out
    body = kfp.runs["run-1"]["body"]
    assert body["experiment_id"] == "exp-1"
    assert body["display_name"].startswith("telco-churn-training-")
    assert set(body["pipeline_spec"]) == {"pipeline_spec", "platform_spec"}
    assert body["runtime_config"]["parameters"] == {
        "expected_data_md5": steps_md5(kfp.data),
        "package_rejected": False,
        "build_image": False,
    }


def test_flags_are_sent_as_booleans(kfp):
    assert run_main(kfp, "--package-rejected", "true", "--build-image", "true") == sp.EXIT_OK
    parameters = kfp.runs["run-1"]["body"]["runtime_config"]["parameters"]
    assert parameters["package_rejected"] is True and parameters["build_image"] is True


def test_supplied_validation_md5_is_used_if_the_local_file_changes(kfp):
    validated_md5 = steps_md5(kfp.data)
    kfp.data.write_bytes(DATA + b"C,1\n")

    assert run_main(kfp, "--expected-data-md5", validated_md5, "--no-wait") == sp.EXIT_OK

    parameters = kfp.runs["run-1"]["body"]["runtime_config"]["parameters"]
    assert parameters["expected_data_md5"] == validated_md5


def test_supplied_validation_md5_does_not_require_a_local_data_file(kfp):
    validated_md5 = steps_md5(kfp.data)
    kfp.data.unlink()

    assert run_main(kfp, "--expected-data-md5", validated_md5, "--no-wait") == sp.EXIT_OK
    assert run_posts(kfp)[0][2]["runtime_config"]["parameters"]["expected_data_md5"] == (
        validated_md5
    )


@pytest.mark.parametrize("invalid_md5", ["bad", "0" * 31, "g" * 32])
def test_invalid_supplied_md5_fails_before_api_requests(kfp, capsys, invalid_md5):
    assert run_main(kfp, "--expected-data-md5", invalid_md5) == sp.EXIT_API_ERROR
    assert "32-character hexadecimal MD5" in capsys.readouterr().err
    assert kfp.requests == []


def test_a_missing_data_file_stops_before_anything_is_submitted(kfp, capsys):
    kfp.data.unlink()
    assert run_main(kfp) == sp.EXIT_API_ERROR
    assert "data file not found" in capsys.readouterr().err
    assert run_posts(kfp) == []


def test_invalid_flag_values_are_rejected(kfp):
    with pytest.raises(SystemExit):
        run_main(kfp, "--build-image", "maybe")


@pytest.mark.parametrize("option", ["--timeout", "--poll"])
@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "-inf"])
def test_timeout_and_poll_must_be_positive_finite_before_api_requests(kfp, capsys, option, value):
    with pytest.raises(SystemExit) as error:
        run_main(kfp, f"{option}={value}")

    assert error.value.code == 2
    assert "positive finite number of seconds" in capsys.readouterr().err
    assert kfp.requests == []


def test_malformed_success_response_returns_api_error(kfp, capsys):
    kfp.malformed_json = True

    assert run_main(kfp) == sp.EXIT_API_ERROR

    assert "returned invalid JSON" in capsys.readouterr().err
    assert len(kfp.requests) == 1
    assert run_posts(kfp) == []


def test_existing_experiment_is_reused(kfp):
    kfp.experiments["exp-9"] = {"experiment_id": "exp-9", "display_name": "telco-churn"}
    assert run_main(kfp) == sp.EXIT_OK
    assert not [r for r in kfp.requests if r[:2] == ("POST", "/apis/v2beta1/experiments")]
    assert kfp.runs["run-1"]["body"]["experiment_id"] == "exp-9"


def test_experiment_filter_uses_the_sdk_predicate(kfp):
    run_main(kfp, "--experiment", "my-exp")
    get = next(r for r in kfp.requests if r[1] == "/apis/v2beta1/experiments" and r[0] == "GET")
    predicate = json.loads(get[2]["filter"][0])["predicates"][0]
    assert predicate == {"operation": 1, "key": "display_name", "stringValue": "my-exp"}


def test_ambiguous_experiment_name_is_an_api_error(kfp):
    for i in (1, 2):
        kfp.experiments[f"e{i}"] = {"experiment_id": f"e{i}", "display_name": "telco-churn"}
    assert run_main(kfp) == sp.EXIT_API_ERROR


@pytest.mark.parametrize("final", ["FAILED", "CANCELED"])
def test_failed_or_cancelled_run_returns_one(kfp, final):
    kfp.states = ["RUNNING", final]
    assert run_main(kfp) == sp.EXIT_RUN_FAILED


def test_no_wait_returns_immediately_after_submitting(kfp, capsys):
    assert run_main(kfp, "--no-wait") == sp.EXIT_OK
    assert "submitted run run-1" in capsys.readouterr().out
    assert kfp.runs["run-1"]["polls"] == 0


def test_timeout_is_reported_as_a_failed_run(kfp, capsys):
    kfp.states = ["RUNNING"]
    assert run_main(kfp, "--timeout", "0.2") == sp.EXIT_RUN_FAILED
    assert "final state: TIMEOUT" in capsys.readouterr().out


def test_short_api_outage_while_polling_is_tolerated(kfp):
    kfp.fail_polls = 2
    assert run_main(kfp) == sp.EXIT_OK


def test_persistent_api_outage_while_polling_is_an_api_error(kfp):
    kfp.fail_polls = 100
    assert run_main(kfp) == sp.EXIT_API_ERROR


def test_unreachable_server_returns_two(kfp, capsys):
    code = sp.main(["--host", "http://127.0.0.1:9", "--package", str(kfp.package),
                    "--data-file", str(kfp.data)])
    assert code == sp.EXIT_API_ERROR
    assert "cannot reach KFP" in capsys.readouterr().err


def test_missing_package_returns_two(kfp, tmp_path, capsys):
    code = sp.main(["--host", kfp.host, "--package", str(tmp_path / "nope.yaml"),
                    "--data-file", str(kfp.data)])
    assert code == sp.EXIT_API_ERROR
    assert "error:" in capsys.readouterr().err
