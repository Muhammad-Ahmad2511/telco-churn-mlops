# Airflow + Kubeflow Pipelines (spec 3.4, 3.11 and 9)

> **Status: compiled and unit-tested. Historical runtime checks reported Kubernetes 1.37 and the
> KFP 2.18.2 API server as running and healthy, and confirmed that the Airflow scheduler could
> reach the KFP API health endpoint. These point-in-time checks do not guarantee current health.
> The actual Airflow-triggered KFP pipeline submission and execution have not yet been verified.**
> Recheck runtime health before a run and replace this note with dated evidence only after a
> pipeline run has actually succeeded.

## Roles of the two tools

| | Apache Airflow | Kubeflow Pipelines (KFP) |
|---|---|---|
| Job | Schedule, fetch and validate data, decide whether to retrain (drift check), trigger the ML workflow | Run the ML workflow as a graph of containerised steps on Kubernetes and pass artifacts between them |
| Where | Docker Compose (`docker/airflow/`) | The existing `telco` kind cluster, namespace `kubeflow` |
| Definition | `pipelines/airflow/dags/ml_orchestrator_dag.py` | `pipelines/kubeflow/pipeline_definition.py`, compiled to `compiled_pipeline.yaml` |

They do not run duplicate workloads. With the DAG parameter `orchestrator=dvc` (the default,
unchanged) Airflow runs `dvc repro` itself. With `orchestrator=kubeflow`, a drift decision runs
the single task `trigger_kubeflow` instead, which submits the compiled pipeline through the KFP
REST API and waits for the result (`pipelines/kubeflow/submit_pipeline.py`).

**Data identity.** Airflow's validation command reads the raw CSV bytes once, parses and validates
those same bytes, and prints their MD5 as its final output line. The Airflow `BashOperator` pushes
that line to XCom, and `trigger_kubeflow` passes it to the submit script as
`--expected-data-md5`. The script validates and forwards the supplied digest without recalculating
it. Step A pulls the DVC-versioned data and fails unless its MD5 matches, so KFP does not train on
different bytes from those Airflow validated. Manual submission without the option retains the
local `--data-file` MD5 fallback.

**Submission result.** In normal wait mode, exit 0 means `SUCCEEDED` only; any other terminal
state (including `SKIPPED`) or a timeout exits 1. API/input errors and invalid CLI arguments exit
2. With `--no-wait`, exit 0 confirms successful submission only, not successful execution.

## Prerequisites before a pipeline run

- The `kubeflow` namespace must contain the Kubernetes Secret `dagshub-credentials` with keys
  `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`. Supply their
  values securely; do not put credentials in the repository or image.
- The project component image `telco-ml:kfp-local` must be built and loaded into the existing
  `telco` Kind cluster before execution. From the repository root in PowerShell, use
  `.\docker\build_ml_image.ps1 -LoadIntoKind`. The script refuses to build from a dirty Git
  working tree; satisfy that check without bypassing it.
- The DAG reads the Airflow Variable `KFP_HOST` when rendering the submit task. For the current
  network setup, set that Variable to `http://telco-control-plane:8888`. Setting `KFP_HOST` in
  Docker Compose only creates a container environment variable; it does not create the Airflow
  Variable. In particular, the Compose default `http://host.docker.internal:8888` is not a
  substitute for the required Variable in this setup. The standalone submitter requires a valid
  `--host` or `KFP_HOST` and rejects missing or malformed values instead of defaulting to localhost.

## The pipeline

```
prepare_data -> tune_model -> evaluate_gate --[gate passed]--> register_candidate
   --[candidate not rejected, or package_rejected]--> package_candidate
   --[build_image]--> bento_build_context -> build_image_with_kaniko
```

Runtime parameters: `expected_data_md5` (required), `package_rejected` (default false),
`build_image` (default false).

| Step in the specification | Component | What it does | Outputs |
|---|---|---|---|
| A: feature engineering and split | `prepare_data` | `dvc pull`, data identity check, `src.data.validation`, `src.features.preprocessing`, then the project's own `split_train_val_test` | `processed_data`, `splits` (produced as one Parquet file with a `split` column; not consumed downstream), `split_summary` (row counts, positive rate, hashes) |
| B: training and tuning | `tune_model` | Receives `processed_data` and `split_summary`, recomputes the split and fails if it differs from Step A, then runs `tune` (no `--enforce-gate`) with MLflow logging | `metrics` (metrics.json), `mlflow_run_id` |
| C: evaluation against thresholds | `evaluate_gate` | `check_thresholds` on the test metrics; cross-checks the run's `quality_gate` tag and every metric in MLflow | `gate_passed` |
| D: registration | `register_candidate` | refuses runs that did not pass the gate or were not trained from a clean commit, registers `@candidate`, runs the read-only `promote compare` | `comparison`, `candidate_version`, `compare_decision`, `package_flag` |
| D: packaging | `package_candidate` | `bentoml_package --alias candidate`, `bentoml build`, `bentoml export` | `bento` (.bento file), `bento_tag` |
| D: container image build | `bento_build_context`, `build_image_with_kaniko` | repacks the Bento as a build context; builds the Bento's generated Dockerfile with kaniko (`--no-push`) | `context`, `image_tar` |

In the compiled graph, outputs are declared as KFP artifacts or parameters, and pipeline channels
pass consumed outputs between tasks. The `splits` artifact is produced by `prepare_data` but is not
passed downstream; `tune_model` receives `processed_data` and `split_summary`. Artifact writes to
the configured KFP artifact store are intended but have not been verified with a pipeline run.

**Conditional execution.** A failed gate skips registration. The training step runs without
`--enforce-gate`, so a failed gate is handled by the condition and the run still finishes cleanly.
A candidate that `promote compare` rejects is not packaged unless `package_rejected` is true
(use that for a demonstration run, because retraining on identical data produces an identical
model and a REJECT). The image build only runs when `build_image` is true.

**Not in the pipeline:** promotion to `@production` and rollback stay manual
(`python -m src.models.promote promote` / `rollback`).

## Clean-commit gate and image lineage

`register.register(run_id)` only logs a warning for a dirty run when a run id is given, so the
pipeline enforces the rule itself (`check_run_registrable`). Inside the image there is no `.git`,
so `src.orchestration.steps` wraps `git_info()` and `feature_lineage()` for the duration of the
`tune` call, without editing `train.py`, `tune.py` or `lineage.py`:

- live git always wins; a checkout that reports changes stays dirty;
- only when git cannot answer is the commit baked into the image used, and only if it is a full
  lowercase hash with `GIT_TREE_CLEAN=true`, both set by `docker/build_ml_image.ps1`, which
  refuses to build from a dirty tree;
- `feast_version` comes from `requirements-feast.txt` (copied into the image) and
  `feature_repo_commit` from the `FEATURE_REPO_COMMIT` build argument.

The guarantee is "the image was built from a clean commit", not "the tree is clean right now".

## Step D: what is and is not verified

| Part | Status |
|---|---|
| Registration and comparison | Logic unit-tested with mocked MLflow and git; never run against your registry |
| Bento build and export | Run for real in the sandbox with BentoML 1.4.40 (two defects found and fixed: the `__tag__:` prefix and the `.bento` suffix) |
| Build context | Run for real on an exported Bento; the Dockerfile uses no BuildKit-only syntax |
| Image build with kaniko | **Compiled only.** Never run. Needs `ghcr.io/osscontainertools/kaniko:v1.29.1` to exist (`docker manifest inspect` it first) and the `tar://` context syntax to work as documented. Saves a tarball; **no registry push** |

If the kaniko step cannot be made to work in kind, the exact gap is: *the pipeline produces a
build-ready context and a verified Bento, but the container image is not built inside KFP.*

## Known gaps and unverified assumptions

- The actual Airflow-triggered KFP pipeline submission and execution have not yet been verified.
  API-server health and scheduler connectivity do not establish that a pipeline run succeeds.
- The component image `telco-ml:kfp-local` has been built successfully but has not been loaded
  into the existing `telco` Kind cluster. The pipeline has not yet been run. The image runs as
  root.
- `promote compare` emits `Decision: PROMOTE` or `Decision: REJECT`. Only `REJECT` blocks packaging
  by default; if no decision is parsed, packaging is skipped unless `package_rejected` is true.
- Pods need outbound access to DagsHub and PyPI (during `bentoml build` and the optional image
  build). The optional build also needs Docker Hub for base images and GHCR (`ghcr.io`) to pull
  the Kaniko component image.
- The compiled pipeline uses KFP SDK 2.18.1 (`requirements-kfp.txt`); the current server was
  reported as 2.18.2. This SDK/server combination has not been verified by an actual submission
  and execution.
- `tune` is limited to 3 GB of memory; its real peak has not been measured.
- Earlier read-only checks reported that the Airflow scheduler could reach the KFP API health
  endpoint and was attached to Docker's existing `kind` bridge network. The port-forward was
  reported running inside `telco-control-plane` with
  `kubectl -n kubeflow port-forward --address 0.0.0.0 svc/ml-pipeline 8888:8888`. These are
  point-in-time checks, not guarantees of current state. The port-forward is not Docker-published
  to a Windows host port; it listens on the control-plane container's network interfaces. If the
  control-plane container restarts, the port-forward process must be restarted. Health-endpoint
  reachability confirms API connectivity only; it does not verify pipeline submission, execution
  or artifact writes.
- Feast is a standalone demonstration and is not used by this pipeline.

## Tests and where they run

| Environment | Command (repository root) |
|---|---|
| main `.venv` (project pins) | `pytest -q` (the KFP and Airflow files are skipped) |
| `.venv-kfp` | `pytest tests\test_kfp_pipeline.py tests\test_kfp_submit.py tests\test_ml_image_files.py -q` |
| an Airflow 3.4.0 environment (optional) | `pytest tests\test_airflow_dag.py -q` |

## Evidence to capture

1. Airflow graph with `trigger_kubeflow` succeeded and its log showing the run id and data md5.
2. The KFP run graph, including the skipped branches for the parameters used.
3. The MLflow tuning run, and the `@candidate` model version with its lineage tags.
4. The `comparison` artifact (the `promote compare` decision).
5. The exported Bento, and (if built) the `image_tar` artifact and kaniko log.
6. The report text explaining the roles of Airflow and KFP, and the gaps above.
