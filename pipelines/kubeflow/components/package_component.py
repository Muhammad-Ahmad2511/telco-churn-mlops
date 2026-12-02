"""Step D (packaging): package the candidate model as a versioned BentoML artifact."""

from kfp import dsl

from pipelines.kubeflow.components.common import ML_IMAGE, SHELL

# $1 = exported .bento file (output artifact), $2 = Bento tag (output)
PACKAGE_SCRIPT = """
set -eu
python -m src.orchestration.steps package --bento-out "$1" --tag-out "$2"
"""


@dsl.container_component
def package_candidate(
    registered: str,
    bento: dsl.Output[dsl.Artifact],
    bento_tag: dsl.OutputPath(str),
):
    """Package the @candidate registry model with `bentoml build` and export the Bento.

    `registered` only orders this step after registration.
    """
    return dsl.ContainerSpec(
        image=ML_IMAGE,
        command=SHELL,
        args=[PACKAGE_SCRIPT, "package", bento.path, bento_tag],
    )
