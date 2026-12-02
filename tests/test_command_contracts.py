"""Contract tests: every command the pipeline runs exists and accepts the flags it is given.

Commands are read from the component scripts and from src/orchestration/steps.py, then
checked against the real modules of this repository (`--help`, signatures). Modules whose
command line is not known to use argparse are only checked for existence, so no test can
trigger a data-writing run.
"""

import importlib
import importlib.util
import inspect
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = ROOT / "pipelines" / "kubeflow" / "components"
STEPS_FILE = ROOT / "src" / "orchestration" / "steps.py"
# Modules known to parse arguments with argparse (their `--help` is safe to run).
HELP_SAFE = {
    "src.data.validation",
    "src.models.promote",
    "src.models.register",
    "src.models.tune",
    "src.serving.bentoml_package",
    "src.orchestration.steps",
}


def _component_scripts():
    scripts = {}
    for path in sorted(COMPONENTS.glob("*_component.py")):
        pattern = re.compile(r'^(\w+_SCRIPT) = """(.*?)"""', re.MULTILINE | re.DOTALL)
        for name, body in pattern.findall(path.read_text()):
            scripts[f"{path.stem}.{name}"] = body.replace("\\\n", " ")
    return scripts


def _commands_in_scripts():
    found = []
    for name, script in _component_scripts().items():
        for module, rest in re.findall(r"python -m (src[\w.]+)([^\n]*)", script):
            found.append((name, module, re.findall(r"--[a-z][a-z-]*", rest), rest.split()[:1]))
    return found


def _commands_in_steps():
    source = STEPS_FILE.read_text(encoding="utf-8")
    found = []
    pattern = re.compile(r'sys\.executable,\s*"-m",\s*"(src[\w.]+)"((?:,\s*"[^"]*")*)')
    for module, tail in pattern.findall(source):
        literals = re.findall(r'"([^"]*)"', tail)
        found.append(("steps.py", module, [x for x in literals if x.startswith("--")],
                      [x for x in literals if not x.startswith("--")][:1]))
    return found


def _help(module, *args):
    result = subprocess.run(
        [sys.executable, "-m", module, *args, "--help"],
        cwd=ROOT, capture_output=True, text=True, timeout=300, check=False,
    )
    assert result.returncode == 0, f"{module} --help failed:\n{result.stderr[-500:]}"
    return result.stdout + result.stderr


def test_the_scripts_call_the_expected_modules():
    modules = {m for _, m, _, _ in _commands_in_scripts()}
    expected = {"src.data.validation", "src.features.preprocessing", "src.orchestration.steps"}
    assert expected <= modules
    assert {"src.models.promote", "src.serving.bentoml_package"} <= {
        m for _, m, _, _ in _commands_in_steps()
    }


@pytest.mark.parametrize(
    "origin, module, flags, subcommand",
    _commands_in_scripts() + _commands_in_steps(),
    ids=lambda v: str(v)[:40],
)
def test_every_called_module_exists_and_accepts_its_flags(origin, module, flags, subcommand):
    assert importlib.util.find_spec(module) is not None, f"{origin}: {module} does not exist"
    if module not in HELP_SAFE:
        return
    args = [subcommand[0]] if module == "src.orchestration.steps" and subcommand else []
    text = _help(module, *args)
    for flag in flags:
        assert flag in text, f"{origin}: `{module} {' '.join(args)}` has no {flag}"
    if module == "src.models.promote" and subcommand:
        assert subcommand[0] in _help(module)  # `compare` is a real subcommand


def test_functions_called_in_process_have_the_expected_signatures():
    register = importlib.import_module("src.models.register")
    assert "run_id" in inspect.signature(register.register).parameters
    tune = importlib.import_module("src.models.tune")
    required = [p for p in inspect.signature(tune.tune).parameters.values()
                if p.default is inspect.Parameter.empty]
    assert not required, "tune() must be callable without arguments"
    assert callable(getattr(tune, "git_info", None)), "tune.git_info is patched at run time"
    pre = importlib.import_module("src.features.preprocessing")
    for name in ("load_config", "load_processed", "split_train_val_test"):
        assert callable(getattr(pre, name)), name
    assert len(inspect.signature(pre.split_train_val_test).parameters) >= 2
    evaluate = importlib.import_module("src.models.evaluate")
    assert len(inspect.signature(evaluate.check_thresholds).parameters) == 2


@pytest.mark.skipif(shutil.which("bentoml") is None and importlib.util.find_spec("bentoml") is None,
                    reason="bentoml not installed")
def test_the_bentoml_cli_has_the_options_the_package_step_uses():
    build = subprocess.run([sys.executable, "-m", "bentoml", "build", "--help"],
                           capture_output=True, text=True, timeout=300, check=False)
    assert "--output" in build.stdout and "tag" in build.stdout
    export = subprocess.run([sys.executable, "-m", "bentoml", "export", "--help"],
                            capture_output=True, text=True, timeout=300, check=False)
    assert export.returncode == 0
