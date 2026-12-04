"""Step D (container build): build the serving image from the Bento's own Dockerfile."""

from kfp import dsl

from pipelines.kubeflow.components.common import KANIKO_IMAGE, ML_IMAGE, SHELL

# $1 = exported .bento (input), $2 = docker build context .tar.gz (output)
CONTEXT_SCRIPT = """
set -eu
python -m src.orchestration.steps build-context --bento "$1" --out "$2"
"""


@dsl.container_component
def bento_build_context(
    bento: dsl.Input[dsl.Artifact],
    context: dsl.Output[dsl.Artifact],
):
    """Unpack the exported Bento and repack its root as a Docker build context."""
    return dsl.ContainerSpec(
        image=ML_IMAGE,
        command=SHELL,
        args=[CONTEXT_SCRIPT, "context", bento.path, context.path],
    )


@dsl.container_component
def build_image_with_kaniko(
    context: dsl.Input[dsl.Artifact],
    image_name: str,
    image_tar: dsl.Output[dsl.Artifact],
):
    """Build the image without a Docker daemon. It is saved as a tarball, not pushed.

    A registry push would need an in-cluster registry and node-level containerd changes.

    KFP 2.18.3 drops all Linux capabilities from every task container and the SDK
    cannot add them back, while kaniko needs CHOWN, SETUID and similar while unpacking
    the base image (run f4d4311d stopped with "chown /etc/gshadow: operation not
    permitted"). The cluster administrator grants them through the API server's
    COMPILED_PIPELINE_SPEC_PATCH (see docs/KUBEFLOW.md); with it, run 30eb813b built
    the image.
    """
    return dsl.ContainerSpec(
        image=KANIKO_IMAGE,
        command=["/kaniko/executor"],
        args=[
            "--context",
            # A plain string with the placeholder inside: the KFP 2.18 launcher passed a
            # dsl.ConcatPlaceholder to kaniko unresolved ({"Concat": [...]}; KFP run c757e9cd).
            f"tar://{context.path}",
            "--dockerfile",
            "env/docker/Dockerfile",
            "--no-push",
            "--tar-path",
            image_tar.path,
            "--destination",
            image_name,
        ],
    )
