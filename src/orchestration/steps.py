"""Logic of the Kubeflow pipeline steps (spec 3.4).

The pipeline components stay thin: they prepare the pod (DVC credentials, artifact
paths) and call this module, so every decision (data identity, split check, quality
gate, clean-commit registration check, Bento build and export, build context) is plain
Python with unit tests.

    python -m src.orchestration.steps <command> --help
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

PIPELINE_CONFIG = "configs/pipeline_config.yaml"
MODEL_CONFIG = "configs/model_params.yaml"
REPORT_DIR = Path("reports")
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX32 = re.compile(r"[0-9a-f]{32}")
BENTO_TAG = re.compile(r"[a-z0-9_.\-]+:[a-z0-9_.\-]+")
BENTO_TAG_PREFIX = "__tag__:"
DECISION = re.compile(r"Decision:\s*([A-Za-z_]+)")
METRIC_TOLERANCE = 1e-6
# src.models.tune writes test metrics to metrics.json rounded to this many decimals,
# while MLflow keeps full precision: round MLflow's value the same way before comparing.
REPORT_METRIC_DECIMALS = 4


def _write_text(path: str | Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _as_bool(value: str | bool) -> bool:
    return value if isinstance(value, bool) else str(value).strip().lower() in {"true", "1", "yes"}


# ---------------------------------------------------------------- data identity
def file_md5(path: str | Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_data(path: str | Path, expected_md5: str) -> str:
    """Fail unless the pulled raw data is byte-identical to what Airflow validated."""
    expected = (expected_md5 or "").strip().lower()
    if not HEX32.fullmatch(expected):
        raise SystemExit("expected_data_md5 must be a 32-character md5 hex digest")
    if not Path(path).is_file():
        raise SystemExit(f"raw data file not found: {path}")
    actual = file_md5(path)
    if actual != expected:
        raise SystemExit(
            f"data identity check failed: {path} has md5 {actual} but Airflow validated "
            f"{expected}. Not training on different data."
        )
    return actual


# ------------------------------------------------------------------ Step A: split
def _frame_digest(frame: Any) -> str:
    import pandas as pd

    digest = hashlib.sha256()
    digest.update(",".join(map(str, frame.columns)).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def compute_splits(pipeline_cfg_path: str = PIPELINE_CONFIG) -> tuple[dict[str, Any], dict]:
    """Run the project's own split function; return {name: features + target} and its config."""
    from src.features.preprocessing import (
        load_config,
        load_processed,
        split_train_val_test,
    )

    data_cfg = load_config(pipeline_cfg_path)
    x_train, x_val, x_test, y_train, y_val, y_test = split_train_val_test(
        load_processed(data_cfg), data_cfg
    )
    target = data_cfg["target"]
    parts = {"train": (x_train, y_train), "val": (x_val, y_val), "test": (x_test, y_test)}
    return {name: x.assign(**{target: y}) for name, (x, y) in parts.items()}, data_cfg


def split_summary(splits: dict[str, Any], data_cfg: dict) -> dict:
    target = data_cfg["target"]
    return {
        "random_state": data_cfg.get("random_state"),
        "target": target,
        "total_rows": int(sum(len(frame) for frame in splits.values())),
        "splits": {
            name: {
                "rows": len(frame),
                "positive_rate": round(float(frame[target].mean()), 4),
                "sha256": _frame_digest(frame),
            }
            for name, frame in splits.items()
        },
    }


def write_splits(data_out: str | Path, summary_out: str | Path) -> dict:
    import pandas as pd

    splits, data_cfg = compute_splits()
    combined = pd.concat([f.assign(split=name) for name, f in splits.items()], ignore_index=True)
    Path(data_out).parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(data_out, index=False)
    summary = split_summary(splits, data_cfg)
    _write_text(summary_out, json.dumps(summary, indent=2))
    return summary


def check_splits(summary_path: str | Path) -> None:
    """Step B only trains on the split that Step A produced: recompute and compare."""
    expected = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    splits, data_cfg = compute_splits()
    actual = split_summary(splits, data_cfg)
    problems = []
    for name, want in expected["splits"].items():
        got = actual["splits"].get(name)
        if got is None or got["rows"] != want["rows"] or got["sha256"] != want["sha256"]:
            problems.append(f"{name}: expected {want['rows']} rows / {want['sha256'][:12]}")
    if problems:
        raise SystemExit("split check failed, the data differs from Step A: " + "; ".join(problems))


# ----------------------------------------------------------------- Step B: tune
def git_info_with_image_fallback(original: Callable[[], tuple[str, bool]]):
    """Wrap git_info(): live git always wins; the image commit is only a fallback.

    The fallback applies only when git cannot answer (original returns ("unknown", True)),
    and only for a full lowercase commit hash with GIT_TREE_CLEAN=true, both set by the
    image build, which refuses to build from a dirty tree. A checkout where git works and
    reports changes stays dirty, so the clean-commit registration gate is not weakened.
    """

    def wrapper() -> tuple[str, bool]:
        result = original()
        if result != ("unknown", True):
            return result
        commit = os.environ.get("GIT_COMMIT_SHA", "")
        clean = os.environ.get("GIT_TREE_CLEAN", "").lower() == "true"
        if clean and HEX40.fullmatch(commit):
            return commit, False
        return result

    return wrapper


def lineage_with_image_fallback(original: Callable[..., dict[str, str]]):
    """Fill feature_repo_commit from the image build when git is not available."""

    def wrapper(*args: Any, **kwargs: Any) -> dict[str, str]:
        tags = dict(original(*args, **kwargs))
        commit = os.environ.get("FEATURE_REPO_COMMIT", "")
        if tags.get("feature_repo_commit", "unknown") == "unknown" and HEX40.fullmatch(commit):
            tags["feature_repo_commit"] = commit
        return tags

    return wrapper


def install_image_fallbacks(tune_module: Any) -> Callable[[], None]:
    """Patch the names that tune() looks up at call time; return a function that undoes it."""
    saved = {name: getattr(tune_module, name) for name in ("git_info", "feature_lineage")
             if hasattr(tune_module, name)}
    if "git_info" in saved:
        tune_module.git_info = git_info_with_image_fallback(saved["git_info"])
    if "feature_lineage" in saved:
        tune_module.feature_lineage = lineage_with_image_fallback(saved["feature_lineage"])

    def restore() -> None:
        for name, value in saved.items():
            setattr(tune_module, name, value)

    return restore


def run_tune_family(model_type: str, results_out: str | Path) -> list[dict]:
    """Step B in parallel: score one model family's candidates, write their validation results."""
    tune_module = importlib.import_module("src.models.tune")
    restore = install_image_fallbacks(tune_module)
    try:
        results = tune_module.tune_family(model_type)
    finally:
        restore()
    _write_text(results_out, json.dumps(results, indent=2))
    return results


def load_candidate_results(paths: list[str | Path]) -> list[dict]:
    """Merge the per-family result files written by the parallel tuning pods."""
    merged: list[dict] = []
    for path in paths:
        results = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(results, list) or not results:
            raise SystemExit(f"no candidate results in {path}")
        merged.extend(results)
    return merged


def run_tune(metrics_out: str | Path, run_id_out: str | Path,
             candidate_results: list[str | Path] | None = None) -> str:
    """Run the project's tuning (without --enforce-gate) and export its report and run id.

    With candidate_results (files from the parallel pods) only the selection, refit, test
    scoring and gate run here; the candidates are not trained again.
    """
    tune_module = importlib.import_module("src.models.tune")
    results = load_candidate_results(candidate_results) if candidate_results else None
    restore = install_image_fallbacks(tune_module)
    try:
        tune_module.tune(candidate_results=results)
    finally:
        restore()
    report = json.loads((REPORT_DIR / "metrics.json").read_text(encoding="utf-8"))
    Path(metrics_out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPORT_DIR / "metrics.json", metrics_out)
    _write_text(run_id_out, report["mlflow_run_id"])
    return report["mlflow_run_id"]


# --------------------------------------------------------------- Step C: evaluate
def evaluate(metrics_path: str | Path, run_id: str, out_path: str | Path,
             model_cfg_path: str = MODEL_CONFIG) -> bool:
    """Apply the project's thresholds and cross-check the run and its metrics in MLflow."""
    import mlflow
    import yaml

    from src.models.evaluate import check_thresholds

    result = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    thresholds = yaml.safe_load(Path(model_cfg_path).read_text(encoding="utf-8"))["thresholds"]
    passed, failures = check_thresholds(result["test"], thresholds)

    run = mlflow.get_run(run_id)
    expected = "passed" if passed else "failed"
    logged = run.data.tags.get("quality_gate")
    if logged != expected:
        raise SystemExit(
            f"MLflow run {run_id} says quality_gate={logged}, thresholds say {expected}"
        )
    for name, value in result["test"].items():
        stored = run.data.metrics.get(name)
        if stored is None or abs(round(stored, REPORT_METRIC_DECIMALS) - value) > METRIC_TOLERANCE:
            raise SystemExit(f"MLflow run {run_id} metric {name}={stored} differs from {value}")

    print("thresholds:", thresholds)
    print("test metrics:", result["test"])
    print("gate:", expected, failures)
    _write_text(out_path, "true" if passed else "false")
    return passed


# ---------------------------------------------------- Step D: register and compare
def check_run_registrable(tags: dict[str, str], run_id: str) -> None:
    """The clean-commit gate. register.py only warns for an explicit run id, so enforce it here."""
    if tags.get("quality_gate") != "passed":
        raise SystemExit(f"run {run_id} did not pass the quality gate; not registering")
    if tags.get("git_dirty") != "False":
        raise SystemExit(
            f"run {run_id} was not trained from a clean commit "
            f"(git_dirty={tags.get('git_dirty')}); not registering"
        )


def parse_decision(text: str) -> str | None:
    match = DECISION.search(text)
    return match.group(1).upper() if match else None


def package_wanted(decision: str | None, package_rejected: bool) -> bool:
    """Package a candidate that promote-compare did not reject, or any candidate if asked."""
    eligible = decision is not None and decision != "REJECT"
    return eligible or package_rejected


def register_candidate(run_id: str, comparison_out: str | Path, version_out: str | Path,
                       decision_out: str | Path, package_out: str | Path,
                       package_rejected: bool = False) -> str:
    import mlflow

    check_run_registrable(mlflow.get_run(run_id).data.tags, run_id)
    register_module = importlib.import_module("src.models.register")
    version = register_module.register(run_id)

    compare = subprocess.run(
        [sys.executable, "-m", "src.models.promote", "compare"],
        check=False, capture_output=True, text=True, timeout=1800,
    )
    output = compare.stdout + compare.stderr
    _write_text(comparison_out, output)
    print(output)
    if compare.returncode != 0:
        raise SystemExit(f"promote compare failed with exit code {compare.returncode}")

    decision = parse_decision(output)
    _write_text(version_out, str(version))
    _write_text(decision_out, decision or "UNKNOWN")
    _write_text(package_out, "true" if package_wanted(decision, package_rejected) else "false")
    return str(version)


# ------------------------------------------------------- Step D: package and build
def _bentoml(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "bentoml", *args],
        check=True, capture_output=True, text=True, timeout=1800,
    )


def build_bento() -> str:
    """`bentoml build -o tag` prints a `__tag__:` prefix before the tag; strip it."""
    lines = [ln.strip() for ln in _bentoml("build", "-o", "tag").stdout.splitlines() if ln.strip()]
    if not lines:
        raise SystemExit("bentoml build printed no tag")
    tag = lines[-1].removeprefix(BENTO_TAG_PREFIX)
    if not BENTO_TAG.fullmatch(tag):
        raise SystemExit(f"unexpected bentoml build output: {lines[-1]!r}")
    return tag


def export_bento(tag: str, destination: str | Path) -> Path:
    """Export to exactly `destination`. bentoml appends .bento to other names, so export
    to a temporary .bento file and move it."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        exported = Path(tmp) / "bento.bento"
        _bentoml("export", tag, str(exported))
        if not exported.is_file():
            raise SystemExit(f"bentoml export did not create {exported}")
        shutil.move(str(exported), destination)
    return destination


def package(bento_out: str | Path, tag_out: str | Path, alias: str = "candidate") -> str:
    subprocess.run(
        [sys.executable, "-m", "src.serving.bentoml_package", "--alias", alias],
        check=True, timeout=1800,
    )
    tag = build_bento()
    export_bento(tag, bento_out)
    _write_text(tag_out, tag)
    return tag


def make_build_context(bento_file: str | Path, context_out: str | Path) -> Path:
    """Unpack an exported Bento and repack its root as a .tar.gz Docker build context."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "bento"
        root.mkdir()
        with tarfile.open(bento_file, "r:*") as archive:
            archive.extractall(root, filter="data")
        if not (root / "env" / "docker" / "Dockerfile").is_file():
            raise SystemExit("the Bento has no env/docker/Dockerfile")
        out = Path(context_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out, "w:gz") as context:
            for item in sorted(root.iterdir()):
                context.add(item, arcname=item.name)
    return Path(context_out)


# ------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kubeflow pipeline step logic.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("verify-data", help="pulled raw data must match the md5 Airflow validated")
    p.add_argument("--file", required=True)
    p.add_argument("--expected-md5", required=True)

    p = sub.add_parser("splits", help="write the train/val/test split and its summary")
    p.add_argument("--out-data", required=True)
    p.add_argument("--out-summary", required=True)

    p = sub.add_parser("check-splits", help="fail if the split differs from Step A's summary")
    p.add_argument("--summary", required=True)

    p = sub.add_parser("tune-family", help="score one model family's candidates (parallel pod)")
    p.add_argument("--model-type", required=True)
    p.add_argument("--results-out", required=True)

    p = sub.add_parser("tune", help="run tuning and export metrics.json and the MLflow run id")
    p.add_argument("--metrics-out", required=True)
    p.add_argument("--run-id-out", required=True)
    p.add_argument("--candidate-results", nargs="+", default=None,
                   help="result files from tune-family pods (skip training the candidates)")

    p = sub.add_parser("evaluate", help="apply the quality thresholds, cross-check MLflow")
    p.add_argument("--metrics", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--out", required=True)

    p = sub.add_parser("register", help="register the run as the candidate and compare")
    p.add_argument("--run-id", required=True)
    p.add_argument("--comparison-out", required=True)
    p.add_argument("--version-out", required=True)
    p.add_argument("--decision-out", required=True)
    p.add_argument("--package-out", required=True)
    p.add_argument("--package-rejected", default="false")

    p = sub.add_parser("package", help="package the candidate model as an exported Bento")
    p.add_argument("--bento-out", required=True)
    p.add_argument("--tag-out", required=True)
    p.add_argument("--alias", default="candidate")

    p = sub.add_parser("build-context", help="turn an exported Bento into a docker build context")
    p.add_argument("--bento", required=True)
    p.add_argument("--out", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "verify-data":
        print("raw data md5:", verify_data(args.file, args.expected_md5))
    elif args.command == "splits":
        print(json.dumps(write_splits(args.out_data, args.out_summary), indent=2))
    elif args.command == "check-splits":
        check_splits(args.summary)
        print("split matches Step A")
    elif args.command == "tune-family":
        results = run_tune_family(args.model_type, args.results_out)
        print(f"{args.model_type}: {len(results)} candidates scored")
    elif args.command == "tune":
        print("mlflow run id:",
              run_tune(args.metrics_out, args.run_id_out, args.candidate_results))
    elif args.command == "evaluate":
        evaluate(args.metrics, args.run_id, args.out)
    elif args.command == "register":
        register_candidate(args.run_id, args.comparison_out, args.version_out, args.decision_out,
                           args.package_out, _as_bool(args.package_rejected))
    elif args.command == "package":
        print("bento:", package(args.bento_out, args.tag_out, args.alias))
    elif args.command == "build-context":
        print("context:", make_build_context(args.bento, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
