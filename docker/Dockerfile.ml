# Training image for the Kubeflow pipeline components (spec 3.4 and 3.7).
# Build with docker/build_ml_image.ps1 from the repository root; it refuses to build
# from a dirty working tree and passes the commits as build arguments.
# No credentials are copied in: they reach the pods from a Kubernetes Secret.
# The container runs as root; hardening is out of scope for this course project.
FROM python:3.12-slim

# GIT_COMMIT_SHA / GIT_TREE_CLEAN stand in for git, which is not installed here (used by
# src.orchestration.steps). FEATURE_REPO_COMMIT is the last commit that touched feature_store/.
ARG GIT_COMMIT_SHA=""
ARG GIT_TREE_CLEAN="false"
ARG FEATURE_REPO_COMMIT=""
ENV GIT_COMMIT_SHA=${GIT_COMMIT_SHA} \
    GIT_TREE_CLEAN=${GIT_TREE_CLEAN} \
    FEATURE_REPO_COMMIT=${FEATURE_REPO_COMMIT} \
    DVC_NO_ANALYTICS=true \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements-ml.txt
RUN python -c "import importlib.util; from pathlib import Path; spec = importlib.util.find_spec('tornado'); assert spec is not None and spec.origin is not None, 'Tornado dependency missing'; fixture = Path(spec.origin).parent / 'test' / 'test.key'; fixture.unlink(missing_ok=True)"

# Only what the components run (see docker/Dockerfile.ml.dockerignore).
COPY .dvc/config .dvc/config
COPY .dvcignore ./
COPY data/raw/telco_churn.csv.dvc data/raw/telco_churn.csv.dvc
COPY configs configs
COPY src src
COPY bentofile.yaml ./
COPY requirements-feast.txt ./

# DVC without Git; the raw data is pulled at run time with credentials from the Secret.
RUN mkdir -p data/processed reports \
    && dvc config --project core.no_scm true
