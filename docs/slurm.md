# Running NeMo User Sim on Slurm

NeMo User Sim runs on Slurm through [NeMo Data Designer](https://github.com/NVIDIA-NeMo/DataDesigner)'s optional `data-designer[slurm]` extension. The simulator (`conversation-simulator`) and evaluator (`trajectory-evaluator`) are standard Data Designer column-generator plugins, so they run on Slurm with Data Designer's local vLLM serving, hosted model providers, durable attempt tracking, and result collection.

You can run both:

- **Mixed local and hosted runs:** serve `assistant_model` locally on GPU nodes with vLLM (one or more replicas, single-node or multi-node) while `user_model`, `judge_model`, and `evaluator_model` call hosted endpoints.
- **Hosted-only CPU runs:** set `deployments: []` and target a CPU partition when every model alias uses a hosted provider.

## Prerequisites

- Python 3.11 or later on a shared filesystem visible at the same absolute path from the submit host and compute nodes.
- Slurm CLI tools on the submit host (`sbatch`, `squeue`, `sacct`, `scancel`, `scontrol`, `sinfo`) and on compute nodes (`srun`, `scancel`, `scontrol`).
- Enroot 3.5 or later on compute nodes when serving models locally with vLLM (not required for hosted-only CPU runs).
- Nemotron-Personas datasets downloaded into a shared `managed-assets/datasets/` directory (see [Personas](personas.md)).

## 1. Create a shared non-editable Python environment

Data Designer Slurm records the exact Python executable and installed package inventory at submit time and verifies them on the compute node. It requires `pip` in the environment, matching versions across all four `data-designer*` packages, and **no editable or directory installs**.

Create the environment on shared storage and install `usersim` from PyPI or a built wheel alongside `data-designer[slurm]`:

```bash
export DD_SLURM_WORKSPACE=/path/to/shared/usersim-slurm
mkdir -p "$DD_SLURM_WORKSPACE/config" "$DD_SLURM_WORKSPACE/envs"

python3 -m venv "$DD_SLURM_WORKSPACE/envs/control"
source "$DD_SLURM_WORKSPACE/envs/control/bin/activate"
python -m pip install --upgrade pip
python -m pip install usersim "data-designer[slurm]"
```

When testing a local checkout of `usersim`, build a wheel (`uv build --wheel -o dist`) and install the `.whl` file into the shared environment instead of using `pip install -e .` or `uv sync`.

Verify the install offline:

```bash
usersim smoke
data-designer slurm --help
```

## 2. Configure the cluster profile and serving image

Initialize and validate a cluster profile catalog:

```bash
export DATA_DESIGNER_SLURM_PROFILE_FILE="$DD_SLURM_WORKSPACE/config/slurm-profiles.yml"

data-designer slurm profile init \
  --profile-file "$DATA_DESIGNER_SLURM_PROFILE_FILE" \
  --cluster primary \
  --workspace-root "$DD_SLURM_WORKSPACE" \
  --image-build-partition cpu \
  --account your-account \
  --partition gpu

data-designer slurm profile validate
```

If local vLLM deployments load model weights from a shared filesystem path, add that path under `container_mounts` in `slurm-profiles.yml` (making sure targets do not overlap `/run/data-designer-slurm`).

For local vLLM serving, register a serving image once per workspace (either an official versioned vLLM tag or an existing `.sqsh` path):

```bash
data-designer slurm image add /path/to/vllm-openai.sqsh --kind serving --name vllm
```

## 3. Place personas and hosted provider settings

### Shared persona datasets

On compute nodes, Data Designer Slurm isolates `DATA_DESIGNER_HOME` inside allocation-local scratch. Download the persona datasets you need into a shared directory and pass it as `invocation.input_bindings.managed_assets_path` in your Slurm config:

```bash
export DATA_DESIGNER_MANAGED_ASSETS_PATH="$DD_SLURM_WORKSPACE/managed-assets"
data-designer download personas --locale en_US
```

### Hosted model providers

Every model alias in the run that is not listed under `deployments` is resolved through Data Designer's provider catalog at `$DATA_DESIGNER_HOME/model_providers.yaml` (default: `~/.data-designer/model_providers.yaml`). Built-in providers (`nvidia`, `openai`, `openrouter`) are available automatically; declare any custom OpenAI-compatible provider there using the environment variable name in `api_key`:

```yaml
providers:
  - name: my-hosted-provider
    endpoint: https://models.example/v1
    provider_type: openai
    api_key: MY_PROVIDER_API_KEY
```

Export the referenced key (`export MY_PROVIDER_API_KEY=...`) in the submit shell before submitting. Credentials are forwarded only at runtime and are never written to persisted plans or scripts.

## 4. Run `usersim simulate` with `--backend slurm`

Create a portable Slurm template (see [`docs/examples/slurm/slurm_local_vllm.yaml`](examples/slurm/slurm_local_vllm.yaml) for a full example):

```yaml
schema_version: 1
name: usersim-identity
invocation:
  model_concurrency:
    assistant_model: 8
    user_model: 8
    judge_model: 8
  input_bindings:
    managed_assets_path: /path/to/shared/usersim-slurm/managed-assets
client:
  cpus: 8
deployments:
  - model_alias: assistant_model
    model: /path/to/shared/models/my-model
    served_model_name: nvidia/nemotron-3.5-lightning-30b-a3b
    server:
      type: vllm
      image:
        name: vllm
      startup_timeout: 15m
      distributed_init_timeout: 10m
      extra_args:
        - --trust-remote-code
        - --max-model-len
        - "16384"
    resources:
      nodes: 1
    topology:
      tensor_parallel: 4
      nodes_per_replica: 1
submission:
  job_name: usersim-identity
  time_limit: "01:00:00"
```

Preview the compiled plan and rendered `#SBATCH` directives without submitting:

```bash
usersim simulate \
  --locale en_US --num-rows 30 --max-turns 3 \
  --probe-mix identity_disclosure=1.0 \
  --models docs/examples/slurm/models.toml \
  --backend slurm \
  --slurm-config docs/examples/slurm/slurm_local_vllm.yaml \
  --out output/trajectories \
  --dry-run
```

Submit and wait for completion (polling status and importing canonical shard winners into `output/trajectories/run=<id>/` automatically):

```bash
usersim simulate \
  --locale en_US --num-rows 30 --max-turns 3 \
  --probe-mix identity_disclosure=1.0 \
  --models docs/examples/slurm/models.toml \
  --backend slurm \
  --slurm-config docs/examples/slurm/slurm_local_vllm.yaml \
  --out output/trajectories \
  --wait
```

Omit `--wait` to return immediately after submission. `usersim simulate` writes a batch manifest under `output/trajectories/.slurm_batches/` and prints the managed run IDs, `data-designer slurm status` commands, and the single `--import-slurm` command to run once the jobs finish:

```bash
data-designer slurm status <slurm-run-id>
usersim simulate --import-slurm output/trajectories/.slurm_batches/<batch-id>.json \
  --models docs/examples/slurm/models.toml \
  --out output/trajectories
```

`--import-slurm` accepts a batch manifest `.json`, a managed Data Designer Slurm run directory, a `merge-output/` directory, or a single `.parquet` file. It reads Data Designer Slurm's canonical `merge-output/*.parquet` (when present) or follows each shard's `winner.json` -> `output-manifest.json` chain, writes Hive-partitioned trajectories under `output/trajectories/run=<id>/`, and records `_manifest.json` with `source.kind = "slurm"`. If any shard is incomplete, `--import-slurm` fails closed and prints the `status` and `retry` commands for every unfinished shard.

The same `--backend slurm` and `--import-slurm` workflow also supports stored rows (`usersim simulate --inputs rows.jsonl --backend slurm ...`), preserving `input_id`, setup-fingerprinted `trajectory_id`, and stored-run resume semantics.

### Scaling with `array_tasks`

Add Data Designer Slurm's standard `array_tasks` block to your `--slurm-config` to split a large run across multiple Slurm allocations and cap concurrent jobs:

```yaml
array_tasks:
  count: 10
  max_concurrent: 4
```

- When the installed `data-designer[slurm]` release supports plugin columns in native Slurm arrays (`array_tasks.shardable_plugin_column_types`) and the run does not use a shuffled seed table, `SlurmBackend` delegates directly to one native Slurm array job.
- On `data-designer[slurm]` releases without native plugin-array support (and for probes with shuffled seed tables such as `tool_calling`), `SlurmBackend` transparently fans out into `count` independent single-shard runs (slicing ordered seed tables for `--inputs` and `eval`) and enforces `max_concurrent` inside Slurm via `afterany` lane dependencies, so you can disconnect immediately after submission.
- For large shards that may approach your partition's wall-time limit, set `invocation.resume: if_possible` and a smaller `invocation.run_config.buffer_size` (for example `64` or `128`, rather than Data Designer Slurm's default `16384`) so completed batches checkpoint regularly and `data-designer slurm retry` resumes from the last completed batch.

### Batching many locales into fewer Slurm jobs

With `--locale` or `--panel`, User Sim submits one Data Designer Slurm run per locale because Data Designer's persona sampler binds a single locale per builder config. When running many locales against a locally served vLLM model, amortize vLLM startup by materializing the episodes once offline and submitting them through `--inputs`:

```bash
# Offline (no model calls): sample all locales once, sharing dataset reads across variants
usersim simulate \
  --locale en_US --locale de_DE --locale ja_JP --locale ko_KR \
  --num-rows 50 --max-turns 3 \
  --probe-mix identity_disclosure=1.0 \
  --models docs/examples/slurm/models.toml \
  --materialize-inputs --out multi_locale_inputs.jsonl

# Live: pack all locales round-robin across array_tasks shards (e.g. count: 8, max_concurrent: 4)
usersim simulate \
  --inputs multi_locale_inputs.jsonl \
  --models docs/examples/slurm/models.toml \
  --backend slurm \
  --slurm-config docs/examples/slurm/slurm_local_vllm.yaml \
  --out output/trajectories
```

User Sim interleaves all locales round-robin into one seed table, partitions it evenly across `array_tasks.count` shards, honors each row's stored locale inside the shared vLLM workers, and lets you replay the exact same `multi_locale_inputs.jsonl` file across checkpoints for controlled A/B comparisons.

## 5. Evaluate and render the report

Once trajectories are imported, score them locally or on Slurm and render the dashboard:

```bash
# Score locally (or add --backend slurm --slurm-config docs/examples/slurm/slurm_hosted_cpu.yaml --wait)
usersim eval \
  --trajectories output/trajectories \
  --models docs/examples/slurm/models.toml \
  --scorers identity_disclosure \
  --out output/evaluations

# Render the capability dashboard
usersim report \
  --trajectories output/trajectories \
  --evaluations output/evaluations \
  --out output/report
```

## Standalone `data-designer slurm` workflow

When you want to drive `data-designer slurm` directly (for example to run `data-designer slurm benchmark run` or `data-designer slurm retry`), export a standalone builder config containing only the model aliases the run uses:

```bash
usersim simulate \
  --locale en_US --max-turns 3 \
  --probe-mix identity_disclosure=1.0 \
  --models docs/examples/slurm/models.toml \
  --export-builder builder.yaml

# Reference builder.yaml from run.yaml, then submit through Data Designer directly:
data-designer slurm execute run.yaml --dry-run
data-designer slurm execute run.yaml
data-designer slurm status <slurm-run-id>
data-designer slurm merge <slurm-run-id>

# Import the completed run into User Sim's trajectory store:
usersim simulate --import-slurm "$DD_SLURM_WORKSPACE/runs/<slurm-run-id>" \
  --models docs/examples/slurm/models.toml \
  --out output/trajectories
```

`usersim eval` exposes the same `--export-builder` and `--import-slurm` flags.

## Notes for User Sim probes on Slurm

- **Plugin columns and `array_tasks`:** Use `array_tasks: {count, max_concurrent}` in `--slurm-config` with `--backend slurm`; User Sim automatically uses native Slurm arrays when the installed `data-designer[slurm]` supports plugin array opt-in (for non-shuffled seeds) and otherwise fans out into independent single-shard runs with Slurm `afterany` lane dependencies. When invoking `data-designer slurm execute` directly on a release without plugin-array opt-in, keep `array_tasks.count: 1`.
- **Model alias scoping:** `ConversationSimulatorConfig.get_model_aliases()` requires `api_response_model` only when a probe in the run's mix declares `requires_api_response_model = True` (such as `tool_calling`). Exported and Slurm-submitted builders include only the aliases that the selected probes or evaluator judges actually use, so unrelated aliases in `models.toml` do not require providers or keys.
- **Compute-node environment isolation:** Data Designer Slurm forwards only Slurm runtime variables and declared provider/MCP secrets to client steps; `USERSIM_*` variables such as `USERSIM_ASSET_PATH` and `USERSIM_IDENTITY_DISCLOSURE_SPEC` do not cross into compute allocations. To supply custom assets or an extending `identity_disclosure/spec.yaml` layer on Slurm, place them under a shared directory and pass `--assets-dir /path/to/shared/assets` (`ConversationSimulatorConfig.assets_dir`).
- **`identity_disclosure` and local checkpoints:** On a local vLLM deployment, Data Designer rewrites the assistant model's name to `served_model_name` (or `model` if unset). Set `served_model_name` to a model identifier matching the expected developer family, or declare the exact `served_model_name` in an extending `identity_disclosure/spec.yaml` under `--assets-dir`.
