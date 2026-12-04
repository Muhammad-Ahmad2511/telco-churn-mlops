# Project report: summary

End-to-end MLOps system for telecom customer churn prediction (IBM Telco Customer Churn,
7,043 customers). The full technical report, with all evidence screenshots and the team
contribution statement, is submitted separately as a PDF. This page summarises the
architecture and results and points to the documentation in this repository. Run
instructions are in the [README](README.md).

## Results

| | |
|---|---|
| Production model | Random Forest (300 trees, depth 16, min leaf 5), registry version 2 `@production` |
| Test set (1,409 customers) | recall 0.773 · F1 0.629 · precision 0.530 · ROC-AUC 0.839 · accuracy 0.758 |
| Quality gate | recall ≥ 0.60 and F1 ≥ 0.55 (a failing model does not proceed) |
| Promotion rule | candidate F1 ≥ production F1 + 0.005 and recall ≥ production recall − 0.02; promotion and rollback are manual |
| Candidates compared | 11 (Logistic Regression, Random Forest, HistGradientBoosting), selected on validation F1 |

The same model and metrics were reproduced by three independent paths: the DVC pipeline,
training from the Feast offline store, and the Kubeflow pipeline with tuning spread across
parallel pods.

## Architecture

```
code push ─► GitHub Actions CI (ruff, pytest, bandit, pip-audit, Docker build, Trivy, smoke test)
              └─ merge to main ─► Deploy workflow (manual approval, OIDC) ─► ECR ─► ECS Fargate
data (DVC, DagsHub remote) ─► validate (Pandera) ─► preprocess ─► tune ─► MLflow on DagsHub
                                                                      └─► registry @candidate ─► compare ─► @production
Flask API (gunicorn, APP_ENV profiles) ─► Docker Compose + Prometheus/Grafana · kind (3 replicas) · AWS ECS
Airflow (daily or manual): ingest ─► validate ─► drift check ─► retrain with DVC, or submit Kubeflow pipeline
Kubeflow (kind): prepare ─► 3 parallel tuning pods ─► select & refit ─► gate ─► register ─► BentoML package ─► build context
Feast: offline store (training export) · online store (SQLite) · same values offline and online
```

## Where each requirement is documented

| Area | Document |
|---|---|
| Setup, run commands, endpoints, monitoring, Airflow, Kubeflow | [README.md](README.md) |
| Reproducing an earlier code + data version, `.dvc` merge conflicts | [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) |
| AWS deployment, cost control, cleanup | [docs/AWS_DEPLOYMENT.md](docs/AWS_DEPLOYMENT.md) |
| Kubernetes on kind | [k8s/README.md](k8s/README.md) |
| Airflow + Kubeflow Pipelines runbook and verified runs | [docs/KUBEFLOW.md](docs/KUBEFLOW.md) |
| BentoML serving path | [docs/BENTOML.md](docs/BENTOML.md) |
| Feast feature store, training from the offline store | [feature_store/README.md](feature_store/README.md) |
| Fairness, explainability, risks | [docs/FAIRNESS_AND_RISKS.md](docs/FAIRNESS_AND_RISKS.md) |
| Dataset licence | [DATASET_LICENSE.md](DATASET_LICENSE.md) |

## Key design decisions

- **Data storage:** DVC with the DagsHub remote (allowed by the specification), so data,
  experiments and the model registry share one place and one set of credentials. Amazon S3
  is not used; AWS is used for serving.
- **Human approval** for production decisions: promotion, rollback and AWS deployment.
  Pipelines register a `@candidate` and compare it with production, but never promote.
- **Development vs production configuration:** `APP_ENV` selects `configs/env/*.yaml`;
  production serves `@production` and refuses to start without registry credentials,
  development serves `@candidate`.
- **No Hugging Face model:** the problem is tabular, so scikit-learn is the suitable choice.
- **Fairness:** gender is not a model input; seniors have a significantly higher
  false-positive rate (45% vs 22%), so the score is meant only for positive retention
  offers with human review.

## Limitations

- Drift is demonstrated with simulated data, not live traffic.
- Training from Feast is a manually started run; the scheduled pipelines read the DVC
  Parquet file (Feast needs pandas 2, the project uses pandas 3). The API does not query
  the online store.
- Kubeflow runs on a local single-node kind cluster reached through a port-forward.
- The in-cluster image build with kaniko starts but cannot finish: KFP 2.18 drops all Linux
  capabilities from task containers, and kaniko needs some of them to unpack the base image.
  The serving image is built outside the cluster (`bentoml containerize`, tested in CI).
- The AWS service is scaled to zero between demonstrations to control cost.
