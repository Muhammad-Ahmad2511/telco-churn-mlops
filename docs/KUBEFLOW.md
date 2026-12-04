# Airflow + Kubeflow Pipelines (spec 3.4, 3.11 and 9)

> **Status (2026-12-03): verified end to end.** Airflow run `manual__2026-12-03T19:02:54`
> (`simulate=drift`, `orchestrator=kubeflow`, `package_rejected=true`, `build_image=false`)
> submitted KFP run `telco-churn-training-20261203-190313` to standalone **KFP 2.18.3** on the
> `telco` kind cluster. The run finished `SUCCEEDED` after 11 min 8 s: `prepare_data`,
> `tune_model`, `evaluate_gate`, `register_candidate` (version 5 → `@candidate`, compare
> decision `REJECT`, production unchanged) and `package_candidate` completed; the image build
> was skipped by its condition. Airflow marked `trigger_kubeflow` and the DAG run successful.
> An earlier run on the same day failed at `evaluate_gate` (fixed in PR #24), and Airflow
> correctly marked `trigger_kubeflow` failed. For the in-cluster image build see below.

> **Step B across pods (2026-12-04):** KFP run `e067b4aa-7aed-41f6-b1ff-466f7be679c4`
> (submitted with `submit_pipeline.py`, image built from commit `5406552`) finished `SUCCEEDED`
> in 8 min 44 s. The three tuning pods `tune-logistic-regression`, `tune-random-forest` and
> `tune-hist-gradient-boosting` all started at 12:04:44 UTC and ended between 12:06:56 and
> 12:07:06, so they ran in parallel; they logged 11 candidate runs (`tuning_mode=parallel_pods`).
> `select_and_refit` (MLflow run `0b3fcd55732c4eaf8290e69102281489`) chose the same model as the
> single-process tuning (Random Forest 300/16/5; test recall 0.7727, F1 0.6289, ROC AUC 0.8394),
> the gate passed, version 6 was registered as `@candidate`, `compare` rejected it (no F1 gain)
> and packaging was skipped by its condition. `@production` stayed on version 2.

> **Packaging and in-cluster image build (2026-12-04):** three runs with
> `package_rejected=true`, `build_image=true`. Run `d678478a` failed at `package_candidate`:
> the component image allow-list did not include `src/serving/settings.py` (added for the
> dev/prod configuration), fixed together with a test that checks every imported module is in
> the image. Run `c757e9cd` packaged the Bento and built the context, then kaniko failed with
> "unknown build context prefix": the KFP 2.18 launcher passed `dsl.ConcatPlaceholder`
> unresolved; fixed by a plain `tar://{{...}}` string (test updated). Run `f4d4311d`
> (`telco-churn-training-67x5p`): `package_candidate` and `bento_build_context` succeeded,
> kaniko resolved the context, pulled `python:3.12-slim` and parsed the Bento Dockerfile, then
> stopped with `chown /etc/gshadow: operation not permitted`. KFP 2.18 drops **all** Linux
> capabilities from task containers (`securityContext.capabilities.drop: [ALL]`, enforced by
> the backend; `kfp.kubernetes.set_security_context` cannot add capabilities), and kaniko needs
> CHOWN/SETUID/SETGID/FOWNER while unpacking the base image.
>
> **Image build verified (run `30eb813b`, `telco-churn-training-8pmdd`, 2026-12-04):** the
> capabilities were granted through the API server's `COMPILED_PIPELINE_SPEC_PATCH` (see
> "Enabling the kaniko build" below). The whole graph succeeded in about 41 minutes: kaniko
> built the Bento's Dockerfile and saved the image as the `image_tar` artifact
> (`--no-push`). Its first attempt built the image but the Argo `wait` container lost the
> Kubernetes API (`connection refused`, laptop memory pressure); Argo's retry ran the step
> again and it succeeded. The patch was removed after the run.
> These runs registered versions 7 to 10 as `@candidate` (all rejected by `compare`);
> `@production` stayed on version 2.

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

## Setup runbook (the configuration that ran successfully)

All commands run from the repository root in PowerShell. They assume the `telco` kind cluster
from [k8s/README.md](../k8s/README.md) and the Airflow stack from `docker/airflow/` exist.

1. **Install standalone KFP from a pinned release.** Do not use `master` images: their driver
   needs an Argo executor plugin that the standalone manifests do not install, and every run
   then fails with `no plugin executed the template`. Wait until every deployment is Available;
   on a 16 GB laptop this took well over 25 minutes.
   ```powershell
   kubectl --context kind-telco apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=2.18.3"
   kubectl --context kind-telco wait --for condition=established --timeout=60s crd/applications.app.k8s.io
   kubectl --context kind-telco apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic?ref=2.18.3"
   kubectl --context kind-telco wait --for=condition=Available deployment --all -n kubeflow --timeout=40m
   ```
   If `ml-pipeline-ui` stays in `CreateContainerConfigError` (missing `signing-secret`), its
   one-time job failed: delete the job `ml-pipeline-ui-signing-key-init-*` and re-run the
   `platform-agnostic` apply command.
2. **MLflow/DagsHub credentials** for the components, from the git-ignored `.env` (keys
   `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`; no values are
   printed or committed):
   ```powershell
   kubectl --context kind-telco -n kubeflow create secret generic dagshub-credentials --from-env-file=.env
   ```
3. **Component image** `telco-ml:kfp-local`, built from a clean, committed tree and loaded into
   kind (the script refuses a dirty tree; untracked files count):
   ```powershell
   .\docker\build_ml_image.ps1 -LoadIntoKind
   ```
4. **Network path from Airflow to KFP.** Airflow (Docker Compose) and kind are on different
   Docker networks, so the KFP API is port-forwarded to the Windows host and Airflow reaches it
   through `host.docker.internal`. Keep this terminal open for the whole run:
   ```powershell
   kubectl --context kind-telco -n kubeflow port-forward svc/ml-pipeline 8888:8888
   ```
   and set the Airflow Variable once (the Compose `KFP_HOST` environment value does not create
   it):
   ```powershell
   docker exec telco-airflow-airflow-scheduler-1 airflow variables set KFP_HOST http://host.docker.internal:8888
   ```
   This is a local demonstration path, not a production design. Port-forwards drop when a pod
   restarts; run the command again if it exits.
5. **Optional UI** for screenshots (it may drop; re-run it):
   ```powershell
   kubectl --context kind-telco -n kubeflow port-forward svc/ml-pipeline-ui 8081:80
   ```
   then open `http://localhost:8081`.
6. **Run it.** In the Airflow UI (`http://localhost:8080`), unpause
   `telco_churn_ml_orchestrator` and trigger it with `simulate=drift`, `orchestrator=kubeflow`,
   `package_rejected=true`, `build_image=false`. Unpausing also enables the daily 02:00 UTC
   schedule.

The standalone submitter requires a valid `--host` or `KFP_HOST` and rejects missing or
malformed values instead of defaulting to localhost.

### Troubleshooting seen in practice

| Symptom | Cause | Fix |
|---|---|---|
| `trigger_kubeflow`: `Name or service not known` / `Connection refused` | Wrong `KFP_HOST`, or the port-forward is not running | Step 4 |
| Run fails at `root-driver`: `no plugin executed the template` | KFP installed from `master` images | Reinstall the pinned release (step 1) |
| Pods restart, `etcdserver: request timed out` in controller logs | The laptop is out of memory | Close other applications; scale the API to 1 replica during runs |
| `evaluate_gate` fails: `metric accuracy=... differs from ...` | Fixed in PR #24 (report rounding vs MLflow precision) | Rebuild the component image from current `main` (step 3) |

## The pipeline

```
                  ┌─ tune_model_family (logistic_regression) ─┐
prepare_data ─────┼─ tune_model_family (random_forest) ───────┼─> select_and_refit -> evaluate_gate
                  └─ tune_model_family (hist_gradient_boosting) ┘
   --[gate passed]--> register_candidate
   --[candidate not rejected, or package_rejected]--> package_candidate
   --[build_image]--> bento_build_context -> build_image_with_kaniko
```

Runtime parameters: `expected_data_md5` (required), `package_rejected` (default false),
`build_image` (default false).

| Step in the specification | Component | What it does | Outputs |
|---|---|---|---|
| A: feature engineering and split | `prepare_data` | `dvc pull`, data identity check, `src.data.validation`, `src.features.preprocessing`, then the project's own `split_train_val_test` | `processed_data`, `splits` (produced as one Parquet file with a `split` column; not consumed downstream), `split_summary` (row counts, positive rate, hashes) |
| B: training and tuning across pods | `tune_model_family` ×3 (display names `tune-logistic-regression`, `tune-random-forest`, `tune-hist-gradient-boosting`) | One pod per model family, all three in parallel (each depends only on `prepare_data`). Each recomputes the split and fails if it differs from Step A, then scores its family's candidates on validation (`steps tune-family`); every candidate is an MLflow run tagged `tuning_mode=parallel_pods`. Limits: LR 1G/1 CPU, RF 2G/2, HGB 1.5G/2 | `results` (validation metrics per candidate, JSON) |
| B: selection and refit | `select_and_refit` | Merges the three `results` files, checks that every configured candidate has exactly one result, puts them back in config order, picks the winner (best validation F1 with recall ≥ 0.60), refits it on train + validation and scores it once on test (`steps tune --candidate-results`, no `--enforce-gate`) | `metrics` (metrics.json), `mlflow_run_id` |
| C: evaluation against thresholds | `evaluate_gate` | `check_thresholds` on the test metrics; cross-checks the run's `quality_gate` tag and every metric in MLflow | `gate_passed` |
| D: registration | `register_candidate` | refuses runs that did not pass the gate or were not trained from a clean commit, registers `@candidate`, runs the read-only `promote compare` | `comparison`, `candidate_version`, `compare_decision`, `package_flag` |
| D: packaging | `package_candidate` | `bentoml_package --alias candidate`, `bentoml build`, `bentoml export` | `bento` (.bento file), `bento_tag` |
| D: container image build | `bento_build_context`, `build_image_with_kaniko` | repacks the Bento as a build context; builds the Bento's generated Dockerfile with kaniko (`--no-push`) | `context`, `image_tar` |

In the compiled graph, outputs are declared as KFP artifacts or parameters, and pipeline channels
pass consumed outputs between tasks. The `splits` artifact is produced by `prepare_data` but is not
passed downstream; the tuning pods and `select_and_refit` receive `processed_data` and `split_summary`. In the verified
run the artifacts were written to the KFP artifact store (SeaweedFS), for example `comparison`
under `minio://mlpipeline/v2/artifacts/telco-churn-training/<run id>/register-candidate/`.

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
| Registration and comparison | **Ran in KFP on 2026-12-03** against the DagsHub registry: version 5 registered as `@candidate`, compare decision `REJECT` (identical metrics to production v2), production alias unchanged |
| Bento build and export | **Ran in KFP on 2026-12-03** (`package_candidate` succeeded). Earlier sandbox run with BentoML 1.4.40 found and fixed two defects: the `__tag__:` prefix and the `.bento` suffix |
| Build context | Run for real on an exported Bento; the Dockerfile uses no BuildKit-only syntax |
| Image build with kaniko | **Ran in KFP on 2026-12-04** (run `30eb813b`), after granting the capabilities below. Saves a tarball as the `image_tar` artifact; **no registry push** |

### Enabling the kaniko build

KFP 2.18 adds `capabilities.drop: [ALL]` to every task container, and kaniko (running as
root) needs a few capabilities to unpack the base image. The API server applies
`COMPILED_PIPELINE_SPEC_PATCH` as a strategic merge patch to the compiled workflow `spec`, so
an administrator can add them through Argo's `templateDefaults`. Run from Git Bash (the
`kubeflow` namespace enforces the `baseline` Pod Security level, which allows these five):

```bash
kubectl --context kind-telco -n kubeflow set env deploy/ml-pipeline 'COMPILED_PIPELINE_SPEC_PATCH={"templateDefaults":{"container":{"securityContext":{"capabilities":{"add":["CHOWN","DAC_OVERRIDE","FOWNER","SETUID","SETGID"]}}}}}'
kubectl --context kind-telco -n kubeflow rollout status deploy/ml-pipeline --timeout=240s
```

Restart the `svc/ml-pipeline` port-forward, submit with `--build-image true`, and remove the
patch afterwards:

```bash
kubectl --context kind-telco -n kubeflow set env deploy/ml-pipeline 'COMPILED_PIPELINE_SPEC_PATCH={}'
```

The patch applies to **every** task of runs submitted while it is set, not only kaniko. The
other tasks run as non-root, so the added capabilities stay in their bounding set and are not
effective. This is acceptable on a local demonstration cluster; a shared cluster would use a
remote builder or a dedicated build namespace instead.

## Known gaps and unverified assumptions

- Verified by individual runs on a local kind cluster (2026-12-03 and 2026-12-04, listed at the top of this page); not a continuously operated or production cluster.
- The component image runs as root.
- `promote compare` emits `Decision: PROMOTE` or `Decision: REJECT`. Only `REJECT` blocks packaging
  by default; if no decision is parsed, packaging is skipped unless `package_rejected` is true.
- Pods need outbound access to DagsHub and PyPI (during `bentoml build` and the optional image
  build). The optional build also needs Docker Hub for base images and GHCR (`ghcr.io`) to pull
  the Kaniko component image.
- The compiled pipeline uses KFP SDK 2.18.1 (`requirements-kfp.txt`); it ran successfully on the
  2.18.3 server.
- `tune` is limited to 3 GB of memory; its real peak has not been measured.
- The Airflow-to-KFP path depends on a host port-forward (setup step 4), which stops when its
  terminal closes or the API pod restarts. A production setup would use an in-cluster or
  ingress endpoint with authentication.
- On a 16 GB laptop, KFP, kind and Airflow together leave little free memory; the control plane
  restarted several times during the work.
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
