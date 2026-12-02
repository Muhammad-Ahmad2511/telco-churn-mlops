<#
.SYNOPSIS
  Build the training image for the Kubeflow pipeline components.
.DESCRIPTION
  Refuses to build from a working tree with uncommitted changes, so a model trained in
  the image is always tied to a real commit. Passes that commit, and the last commit that
  touched feature_store/, as build arguments. Optionally loads the image into the
  existing kind cluster. Run from the repository root:
    .\docker\build_ml_image.ps1
    .\docker\build_ml_image.ps1 -LoadIntoKind
#>
param(
    [string]$Tag = "telco-ml:kfp-local",
    [switch]$LoadIntoKind,
    [string]$KindCluster = "telco"
)
$ErrorActionPreference = "Stop"

$dirty = git status --porcelain
if ($dirty) {
    throw "The working tree has uncommitted changes. Commit or stash them, then run again."
}
$sha = (git rev-parse HEAD).Trim()
$featureSha = (git log -1 --format=%H -- feature_store).Trim()

docker build -f docker/Dockerfile.ml -t $Tag `
    --build-arg GIT_COMMIT_SHA=$sha --build-arg GIT_TREE_CLEAN=true `
    --build-arg FEATURE_REPO_COMMIT=$featureSha .
if ($LASTEXITCODE -ne 0) { throw "docker build failed" }
Write-Output "built $Tag from commit $sha (feature repo commit $featureSha)"

if ($LoadIntoKind) {
    kind load docker-image $Tag --name $KindCluster
    if ($LASTEXITCODE -ne 0) { throw "kind load failed" }
}
