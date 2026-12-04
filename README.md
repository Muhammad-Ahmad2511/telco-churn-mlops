# telco-churn-mlops

End-to-end MLOps system for **telecom customer churn prediction**. Given a customer's account details, the API predicts whether the customer is likely to leave, with a probability, so the business can act before they do.

The focus of the project is the **MLOps lifecycle around the model**, more than model accuracy: versioned data, tracked experiments, automated quality gates, containerised serving, cloud deployment, orchestration, monitoring, and controlled promotion and rollback.

> **Status (2026-12-04):** working and demonstrated: DVC pipeline, MLflow tracking and registry, promotion and rollback, CI/CD with gates, Flask API in Docker, Prometheus and Grafana with alerts, AWS ECS Fargate deployment (verified 2026-11-23 and 2026-12-04, Deploy run #36; scaled to 0 between demos), Kubernetes on kind, drift detection (custom KS/chi-square), Airflow DAG with drift-triggered retraining, and **Airflow triggering a Kubeflow Pipelines run that succeeded end to end** (2026-12-03; since 2026-12-04 the pipeline tunes each model family in its own parallel pod), and the BentoML serving path (Bento built, containerized and smoke-tested in Docker; tested automatically in CI).
> **Partial, stated honestly:** training can read its features from the Feast offline store (`tune --data-source feast`, a manual run; the default pipeline reads the DVC Parquet file) and the API does not use the online store; the BentoML container is not deployed to AWS or Kubernetes; the in-cluster Kaniko image build in Kubeflow works only after an administrator grants five Linux capabilities through the KFP API server (KFP 2.18 drops all of them by default; verified in run `30eb813b`, see docs/KUBEFLOW.md), and the image is saved as a tarball, not pushed to a registry.

---

## Architecture

```
            ┌─────────────── GitHub ───────────────┐
 code push  │  PR → CI: ruff, pytest, bandit,      │  merge to main + manual approval
 ─────────► │  pip-audit, Docker build, Trivy,     │ ─────────────────────────────────┐
            │  smoke test  (required checks)       │                                  │
            └──────────────────────────────────────┘                                  ▼
 data/raw/telco_churn.csv ──DVC──► DagsHub remote              AWS ap-southeast-2 (OIDC, no keys)
        │                                                       ECR → ECS Fargate (1 task)
        ▼  dvc repro                                            Secrets Manager → DagsHub token
 validate (Pandera) → preprocess (Parquet) → tune (3 model     CloudWatch logs + alarms
 types, 11 candidates) ──► MLflow on DagsHub (runs, metrics)
                                   │
                                   ▼
             Model Registry: telco-churn-classifier
             @candidate (register.py) → @production (promote.py: compare, promote, rollback)
                                   │
                                   ▼
        Flask API (gunicorn) loads @production ── /health /model-info /predict /metrics
          ├─ Docker Compose: API + Prometheus + Grafana (dashboard, 5+2 alerts)
          ├─ Kubernetes (kind): 3 replicas, probes, NodePort Service
          └─ AWS ECS Fargate

 Airflow (daily) : ingest → validate → drift check ──drift──► retrain with dvc repro, or
                   submit the Kubeflow pipeline on kind → register @candidate → compare
```

## Repository layout

| Path | What it contains |
|---|---|
| `src/data/validation.py` | Pandera schema for the raw CSV (21 columns, categories, ranges, unique IDs) |
| `src/features/preprocessing.py` | Type fixes, train/val/test split, scikit-learn preprocessing pipeline |
| `src/models/` | `train.py` (baseline), `tune.py` (model comparison), `evaluate.py` (metrics and quality gate), `register.py`, `promote.py` |
| `src/serving/` | Flask app, request schema, model loader, Prometheus metrics |
| `src/monitoring/` | `monitor.py` (drift and data quality), `performance.py` (accuracy on labelled outcomes), `fairness.py`, `traffic.py` (simulated traffic for dashboards and alerts) |
| `src/orchestration/steps.py` | Step logic run by the Kubeflow components |
| `pipelines/airflow/dags/` | Airflow DAG `telco_churn_ml_orchestrator` |
| `pipelines/kubeflow/` | KFP components, `pipeline_definition.py`, `compiled_pipeline.yaml`, `submit_pipeline.py` |
| `feature_store/` | Feast feature repository ([feature_store/README.md](feature_store/README.md)) |
| `src/serving/bentoml_*.py`, `bentofile.yaml` | BentoML serving path ([docs/BENTOML.md](docs/BENTOML.md)) |
| `configs/` | Pipeline and model configuration (thresholds, tuning grid, promotion rule) |
| `dvc.yaml`, `dvc.lock`, `reports/` | Reproducible pipeline and its outputs |
| `docker/` | `Dockerfile.api`, `docker-compose.yml`, `Dockerfile.ml` and `build_ml_image.ps1` (Kubeflow component image), `airflow/` (Airflow Compose stack) |
| `monitoring/` | Prometheus config and alert rules, Grafana provisioning and dashboard |
| `k8s/` | kind cluster config, Deployment, Service ([k8s/README.md](k8s/README.md)) |
| `deploy/aws/`, `.github/workflows/deploy.yml` | AWS task definition, IAM policies, CD workflow |
| `.github/workflows/ci.yml` | CI quality gates |
| `docs/` | [AWS_DEPLOYMENT.md](docs/AWS_DEPLOYMENT.md), [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md), [KUBEFLOW.md](docs/KUBEFLOW.md), [BENTOML.md](docs/BENTOML.md), [FAIRNESS_AND_RISKS.md](docs/FAIRNESS_AND_RISKS.md) |
| `tests/` | pytest suite: data, unit, model, API, integration, regression, metrics, promotion, drift, fairness, features, Airflow DAG and Kubeflow pipeline |

---

## 1. Setup

**Prerequisites:** Git, Python **3.12**, [uv](https://docs.astral.sh/uv/), Docker Desktop. Windows commands are shown in PowerShell. On Linux/macOS use `.venv/bin/` instead of `.venv\Scripts\`.

```powershell
git clone https://github.com/Muhammad-Ahmad2511/telco-churn-mlops.git
cd telco-churn-mlops
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### Credentials (names only; never commit values)
The project uses **DagsHub** for the DVC data remote and the MLflow tracking server. You need read access to the DagsHub repository and a DagsHub access token (DagsHub → Settings → Tokens).

1. Copy `.env.example` to `.env` and fill it in, **without quotes**:
   ```
   MLFLOW_TRACKING_URI=https://dagshub.com/Muhammad-Ahmad2511/telco-churn-mlops.mlflow
   MLFLOW_TRACKING_USERNAME=<your DagsHub username>
   MLFLOW_TRACKING_PASSWORD=<your DagsHub token>
   ```
2. Give DVC the same credentials. `--local` writes to the git-ignored `.dvc/config.local`:
   ```powershell
   .venv\Scripts\dvc remote modify origin --local auth basic
   .venv\Scripts\dvc remote modify origin --local user <your DagsHub username>
   .venv\Scripts\dvc remote modify origin --local password <your DagsHub token>
   ```
3. Download the versioned data:
   ```powershell
   .venv\Scripts\dvc pull
   ```

| Variable | Where | Used for |
|---|---|---|
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | `.env` (local), Kubernetes Secret, AWS Secrets Manager | MLflow tracking and Model Registry on DagsHub |
| `MODEL_ALIAS` | Container environment (default `production`) | Which registry alias the API serves |
| `LOG_LEVEL` | Container environment (default `INFO`) | API log level |
| `DAGSHUB_USERNAME`, `DAGSHUB_TOKEN` | GitHub Actions secrets | `dvc pull` and the smoke test in CI |
| `AWS_DEPLOY_ROLE_ARN`, `DAGSHUB_SECRET_ARN` | GitHub environment `production` secrets | AWS deployment ([docs/AWS_DEPLOYMENT.md](docs/AWS_DEPLOYMENT.md)) |
| `ECS_SUBNETS`, `ECS_SECURITY_GROUP`, `DEPLOY_ENABLED` | GitHub repository variables | AWS deployment |
| `GRAFANA_ADMIN_PASSWORD` | Optional, for Docker Compose | Grafana admin password (default `admin`, changed at first login) |

---

## 2. Run the tests and quality checks

```powershell
.venv\Scripts\ruff check .
.venv\Scripts\pytest -q
```
Expected: `All checks passed!` and no failed tests (a few tests are skipped when optional packages such as Airflow or Feast are not installed in the venv). The same checks, plus `bandit`, `pip-audit`, a Docker build, a Trivy scan and a container smoke test, run in GitHub Actions on every pull request. `main` is protected, so a failing check blocks the merge.

## 3. Train: the reproducible pipeline

```powershell
.venv\Scripts\dvc repro           # validate → preprocess → tune (logs to MLflow on DagsHub)
.venv\Scripts\dvc metrics show    # test metrics of the selected model
.venv\Scripts\dvc dag             # pipeline graph
```
- `tune` trains 11 candidates (Logistic Regression, Random Forest, HistGradientBoosting) on the training split, compares them on the validation split, refits the winner and scores it once on the test split. It **fails (exit 1) if the quality gate fails** (recall ≥ 0.60, F1 ≥ 0.55; see `configs/model_params.yaml`).
- Running `dvc repro` again without changes skips every stage. Changing data, code or params re-runs only the affected stages.
- To recover an earlier code version together with its dataset, see [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## 4. Register and promote a model

```powershell
.venv\Scripts\python -m src.models.register                  # newest gate-passed run → alias @candidate
.venv\Scripts\python -m src.models.promote compare           # candidate vs production on the same test rows (changes nothing)
.venv\Scripts\python -m src.models.promote promote           # moves @production only if the rule passes
.venv\Scripts\python -m src.models.promote rollback          # @production back to the previous version
```
Promotion rule: the candidate passed the quality gate, **and** F1 ≥ production + 0.005, **and** recall ≥ production − 0.02. Every decision is logged in MLflow. Promotion is a **manual** step, never automatic.

**Current registry:** v1 Logistic Regression (recall 0.783, F1 0.613) · **v2 Random Forest @production** (recall 0.773, F1 0.629, ROC-AUC 0.839) · v9 @candidate, from the last Kubeflow run on 2026-12-04, rejected by `compare` (same metrics as production, so no F1 gain). v5–v9 were all registered by Kubeflow runs and none was promoted.

To go back to a specific version, use `python -m src.models.promote rollback --to-version 2`.

## 5. Run the API locally

```powershell
.venv\Scripts\python -m src.serving.app      # http://127.0.0.1:5000 (production profile)
$env:APP_ENV="development"; .venv\Scripts\python -m src.serving.app   # candidate model, DEBUG logs
```

| Endpoint | Description |
|---|---|
| `GET /health` | `200 {"status":"ok","model_loaded":true}` once the model is loaded; `503` before that |
| `GET /model-info` | Model name, version, alias, git commit, DVC data hash, features |
| `POST /predict` | One customer object, or `{"instances": [...]}` with up to 100. Returns `churn` (0/1) and `churn_probability` |
| `GET /metrics` | Prometheus metrics |

Example request (PowerShell):
```powershell
$body = @{SeniorCitizen=0; Partner="Yes"; Dependents="No"; tenure=12; PhoneService="Yes"; MultipleLines="No"; InternetService="DSL"; OnlineSecurity="Yes"; OnlineBackup="No"; DeviceProtection="No"; TechSupport="No"; StreamingTV="No"; StreamingMovies="No"; Contract="Month-to-month"; PaperlessBilling="Yes"; PaymentMethod="Electronic check"; MonthlyCharges=29.85; TotalCharges=358.2} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:5000/predict -Method Post -ContentType "application/json" -Body $body
```
Response:
```json
{"model_name": "telco-churn-classifier", "model_version": "2",
 "predictions": [{"churn": 1, "churn_probability": 0.5728}]}
```
Invalid input returns **422** with the reasons, never echoing the values. Malformed JSON returns 400, and a body over 64 KB returns 413. Request contents are never logged.

## 6. Docker Compose: API + Prometheus + Grafana

```powershell
docker compose -f docker/docker-compose.yml up -d --build
.venv\Scripts\python -m src.monitoring.traffic --n 300 --invalid 0.1     # simulated traffic
```
| Service | URL |
|---|---|
| API | http://localhost:5000 |
| Prometheus (targets, alerts) | http://localhost:9090 |
| Grafana, dashboard "Telco Churn API" (user `admin`) | http://localhost:3000 |

Alert demos: `--invalid 0.6` fires `TelcoHighValidationFailureRate`; `docker compose -f docker/docker-compose.yml stop api` fires `TelcoApiDown` after about 1 minute. Stop everything with `docker compose -f docker/docker-compose.yml down`.

### Development vs production configuration

`APP_ENV` selects a profile in [configs/env/](configs/env/), loaded by [src/serving/settings.py](src/serving/settings.py). An environment variable (`MODEL_ALIAS`, `LOG_LEVEL`) overrides the profile value.

| | `development` | `production` (default) |
|---|---|---|
| Model alias served | `candidate` (newest gate-passed, not yet promoted) | `production` (approved by `src.models.promote`) |
| Log level | DEBUG | INFO |
| Missing MLflow credentials | allowed at startup | API refuses to start (gunicorn exits with code 3) |
| Where credentials come from | git-ignored `.env` | Kubernetes Secret (kind), AWS Secrets Manager (ECS) |
| Set in | `docker/docker-compose.dev.yml` | `docker/Dockerfile.api`, `docker/docker-compose.yml`, `k8s/api-deployment.yaml`, `deploy/aws/task-definition.json` |

```powershell
docker compose -f docker/docker-compose.yml -f docker/docker-compose.dev.yml up -d --build   # dev stack
Invoke-RestMethod http://127.0.0.1:5000/model-info    # shows "app_env" and "alias"
```
Profile files hold no secrets (a test checks their keys). CI also starts the production image without credentials and expects it to stop.

## 7. Kubernetes (kind)

See [k8s/README.md](k8s/README.md). In short: `kind create cluster --name telco --config k8s/kind-cluster.yaml`, load the image, create the `dagshub-credentials` secret from `.env`, `kubectl apply -f k8s/api-deployment.yaml -f k8s/api-service.yaml`, then use http://127.0.0.1:5050.

## 8. AWS deployment

The full runbook (one-time setup in AWS CloudShell, deploy, test, CloudWatch, rollback, **cleanup**) is in [docs/AWS_DEPLOYMENT.md](docs/AWS_DEPLOYMENT.md). After the one-time setup, every merge to `main` that passes CI triggers the **Deploy** workflow, which **waits for manual approval** in the GitHub `production` environment.

Cost control: a budget alert ($100, notifications at 85% and 100%); the smallest Fargate size that fits (0.5 vCPU / 1 GB); the service is scaled to 0 between demos; everything is deleted after the final demo (runbook "Cleanup").

## 9. Drift, model performance and fairness

```powershell
.venv\Scripts\python -m src.monitoring.monitor --exit-code                    # unchanged sample: no drift, exit code 0
.venv\Scripts\python -m src.monitoring.monitor --simulate drift --exit-code   # SIMULATED drift: exit code 2 = retrain
.venv\Scripts\python -m src.monitoring.fairness                               # per-group metrics (gender, SeniorCitizen) + permutation importance
```
Model performance once the real outcomes (churned or not) are known:
```powershell
.venv\Scripts\python -m src.monitoring.performance --exit-code                     # held-out test split
.venv\Scripts\python -m src.monitoring.performance --simulate degrade --exit-code  # SIMULATED degradation
.venv\Scripts\python -m src.monitoring.performance --labels new_labelled.csv --exit-code
```
It scores the `@production` model on labelled data against the same quality gate as training (recall ≥ 0.60, F1 ≥ 0.55) and returns **2** when the gate fails, the same retraining signal as the drift check. Report: `reports/performance/performance_report.json`. Measured on 2026-12-04 with production v2 on 1,409 test rows: recall 0.773, F1 0.629 (pass); with simulated degradation, recall 0.534 (fail, exit 2).

The drift check uses a KS test (numeric) and a chi-square test (categorical) against the training data. With `--exit-code` it returns **2** when drift is found, which is the signal the Airflow DAG uses to retrain. Fairness results and risks: [docs/FAIRNESS_AND_RISKS.md](docs/FAIRNESS_AND_RISKS.md).

## 10. Airflow orchestration

```powershell
docker compose -f docker/airflow/docker-compose.yml build
docker compose -f docker/airflow/docker-compose.yml up airflow-init
docker compose -f docker/airflow/docker-compose.yml up -d
```
UI: http://localhost:8080 (login `airflow` / `airflow`). MLflow credentials are read from the git-ignored `.env`.

DAG `telco_churn_ml_orchestrator` (daily at 02:00 UTC, or triggered by hand):

```
ingest -> validate -> drift_check --(no drift)--> skip_retrain ------------------------------> finish
                                  \-(drift)----> retrain (dvc repro) -> register_candidate -> compare_candidate -> finish
                                                 or trigger_kubeflow (orchestrator=kubeflow)
```
Trigger parameters: `simulate` (`none`/`drift`), `orchestrator` (`dvc`/`kubeflow`), `package_rejected` and `build_image` (Kubeflow only). The DAG never promotes; promotion stays manual (section 4).

## 11. Kubeflow Pipelines

The same steps (validate, preprocess, tune, evaluate gate, register, compare, Bento package) run as a Kubeflow pipeline on the kind cluster. Tuning runs across three parallel pods, one per model family (LR, RF, HGB), followed by a selection/refit step. Airflow submits it when triggered with `orchestrator=kubeflow`. A run started from Airflow succeeded end to end on 2026-12-03.

The setup runbook (KFP 2.18.3 install, credentials secret, component image, port-forward and the `KFP_HOST` Airflow Variable) and the troubleshooting table are in [docs/KUBEFLOW.md](docs/KUBEFLOW.md).

---

## Automated vs manual steps

| Step | Type |
|---|---|
| Lint, tests, security scans, Docker build and smoke test on every PR | **Automated**, blocks the merge on failure |
| Data validation, drift check and retraining | **Automated**: Airflow DAG daily at 02:00 UTC; retrains (DVC or Kubeflow) only when drift is found |
| Registering a retrained model as `@candidate` and comparing it | Automated inside the Airflow DAG / Kubeflow pipeline |
| Registering a gate-passed model as `@candidate` outside the DAG | Manual command; refuses failed or uncommitted runs |
| Promoting `@candidate` to `@production` | **Manual approval** (`promote.py`, rule-based, logged) |
| Deploying to AWS | Automatic after CI on `main`, then **manual approval** in GitHub |
| Rollback | Manual command (`promote.py rollback`, or redeploy a previous image) |

## Dataset

IBM **Telco Customer Churn** sample dataset (7,043 customers, 21 columns, 26.5% churn), versioned with DVC. See [DATASET_LICENSE.md](DATASET_LICENSE.md). `customerID` and the sensitive attribute `gender` are **not** used as model inputs; gender is kept only in the processed data for a fairness check.

## Team

Course project for a team of three. Individual contributions are listed in the project report.
