"""Shared settings for the Kubeflow Pipelines components.

Most components run project code from the training image (docker/Dockerfile.ml), which
is loaded into the kind cluster by hand. No secret is baked into an image or the compiled
pipeline: credentials reach the pods as environment variables from a Kubernetes Secret.
"""

from kfp import dsl, kubernetes

# Built by docker/build_ml_image.ps1 and loaded into the kind cluster.
ML_IMAGE = "telco-ml:kfp-local"

# Community-maintained fork of kaniko (the original Google images are frozen and
# unmaintained). Verify the tag exists before use:
#   docker manifest inspect ghcr.io/osscontainertools/kaniko:v1.29.1
KANIKO_IMAGE = "ghcr.io/osscontainertools/kaniko:v1.29.1"

# Kubernetes Secret in the pipeline namespace (created by hand, never committed).
CREDENTIALS_SECRET = "dagshub-credentials"
CREDENTIAL_KEYS = {
    "MLFLOW_TRACKING_URI": "MLFLOW_TRACKING_URI",
    "MLFLOW_TRACKING_USERNAME": "MLFLOW_TRACKING_USERNAME",
    "MLFLOW_TRACKING_PASSWORD": "MLFLOW_TRACKING_PASSWORD",
}

# Run a shell script; the arguments after the script become $1, $2, ...
SHELL = ["sh", "-c"]


def with_credentials(task: dsl.PipelineTask) -> dsl.PipelineTask:
    """Expose the DagsHub/MLflow credentials to a task as environment variables."""
    return kubernetes.use_secret_as_env(
        task, secret_name=CREDENTIALS_SECRET, secret_key_to_env=CREDENTIAL_KEYS
    )


def use_local_image(task: dsl.PipelineTask) -> dsl.PipelineTask:
    """The training image only exists on the kind node, so never try to pull it."""
    return kubernetes.set_image_pull_policy(task, "IfNotPresent")
