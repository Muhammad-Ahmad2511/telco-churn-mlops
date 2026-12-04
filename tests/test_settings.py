"""Dev / prod configuration separation (spec 3.7): src/serving/settings.py + configs/env/."""
import json
from pathlib import Path

import pytest
import yaml

from src.serving.app import create_app
from src.serving.model_loader import ModelBundle, ModelStore
from src.serving.settings import CREDENTIAL_VARS, check_credentials, load_settings

ROOT = Path(__file__).resolve().parents[1]
CREDS = {name: "x" for name in CREDENTIAL_VARS}


def test_default_is_production():
    s = load_settings(env={})
    assert (s.app_env, s.model_alias, s.log_level, s.require_credentials) == (
        "production", "production", "INFO", True)


def test_development_profile():
    s = load_settings(env={"APP_ENV": "Development "})
    assert (s.app_env, s.model_alias, s.log_level, s.require_credentials) == (
        "development", "candidate", "DEBUG", False)


def test_environment_variables_override_the_profile():
    s = load_settings(env={"APP_ENV": "development", "MODEL_ALIAS": "production",
                           "LOG_LEVEL": "warning"})
    assert (s.model_alias, s.log_level) == ("production", "WARNING")


def test_unknown_app_env_is_rejected():
    with pytest.raises(ValueError, match="APP_ENV"):
        load_settings(env={"APP_ENV": "staging"})


def test_production_needs_every_credential():
    prod = load_settings(env={})
    check_credentials(prod, env=CREDS)  # all present: no error
    for name in CREDENTIAL_VARS:
        env = {k: v for k, v in CREDS.items() if k != name}
        with pytest.raises(RuntimeError, match=name):
            check_credentials(prod, env=env)


def test_development_does_not_check_credentials():
    check_credentials(load_settings(env={"APP_ENV": "development"}), env={})


def test_profiles_hold_no_secrets():
    for path in (ROOT / "configs" / "env").glob("*.yaml"):
        keys = set(yaml.safe_load(path.read_text(encoding="utf-8")))
        assert keys == {"app_env", "model_alias", "log_level", "require_credentials"}, path


def test_production_api_refuses_to_start_without_credentials(monkeypatch):
    for name in CREDENTIAL_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("src.serving.app.load_dotenv", lambda: False)  # ignore a local .env
    with pytest.raises(RuntimeError, match="MLFLOW_TRACKING_URI"):
        create_app(settings=load_settings(env={}))


def test_model_info_reports_the_environment():
    bundle = ModelBundle(model=None, name="m", version="3", alias="candidate", run_id=None)
    app = create_app(ModelStore(loader=lambda: bundle),
                     settings=load_settings(env={"APP_ENV": "development"}))
    assert app.test_client().get("/model-info").get_json()["app_env"] == "development"


def test_every_deployment_sets_the_production_profile():
    assert "APP_ENV=production" in (ROOT / "docker" / "Dockerfile.api").read_text()
    assert "COPY configs/env/" in (ROOT / "docker" / "Dockerfile.api").read_text()
    compose = yaml.safe_load((ROOT / "docker" / "docker-compose.yml").read_text())
    assert compose["services"]["api"]["environment"]["APP_ENV"] == "production"
    dev = yaml.safe_load((ROOT / "docker" / "docker-compose.dev.yml").read_text())
    assert dev["services"]["api"]["environment"]["APP_ENV"] == "development"
    k8s = next(d for d in yaml.safe_load_all((ROOT / "k8s" / "api-deployment.yaml").read_text())
               if d and d.get("kind") == "Deployment")
    env = {e["name"]: e.get("value") for e in
           k8s["spec"]["template"]["spec"]["containers"][0]["env"]}
    assert env["APP_ENV"] == "production"
    task = json.loads((ROOT / "deploy" / "aws" / "task-definition.json").read_text())
    env = {e["name"]: e["value"] for e in task["containerDefinitions"][0]["environment"]}
    assert env["APP_ENV"] == "production"
