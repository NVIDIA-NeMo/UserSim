# Slurm example: `identity_disclosure`

This example runs the `identity_disclosure` probe end-to-end on Slurm (simulation, evaluation, and reporting) with every model served locally via vLLM through Data Designer's `data-designer[slurm]` extension and zero hosted API calls or external API keys. See [`docs/slurm.md`](../../slurm.md) for environment, profile, and image setup.

## Files

- [`models.toml`](models.toml): minimal model configuration for `identity_disclosure` (`user_model`, `assistant_model`, `judge_model`, `evaluator_model`; `summary_model` omitted so it reuses `user_model`, and no `api_response_model` required).
- [`slurm_collocated_vllm.yaml`](slurm_collocated_vllm.yaml): all-collocated single-node Slurm template serving `assistant_model`, `user_model`, and `judge_model` locally via vLLM (`shared_node`) for `usersim simulate`.
- [`slurm_eval_vllm.yaml`](slurm_eval_vllm.yaml): single-node Slurm template serving `evaluator_model` locally via vLLM (4 TP=1 replicas on a 4-GPU node) for `usersim eval`.
- [`run_identity_disclosure.py`](run_identity_disclosure.py): programmatic Python example building an all-collocated `DataDesignerSlurmConfig` from `usersim.cli._pipeline.build_simulator_builder`.

## Quick start (CLI, all-collocated on Slurm)

1. Update the placeholder paths in `slurm_collocated_vllm.yaml` and `slurm_eval_vllm.yaml` (`managed_assets_path`, `model`, `image.name`, and `submission` fields) to match your cluster profile. Passing `--slurm-config` selects `--backend slurm` automatically, and no hosted API key is required because every active alias is listed under `deployments`.
2. Validate offline with a dry run (no job submitted, no model calls):

```bash
# Offline dry run
usersim simulate \
  --locale en_US --num-rows 8 --max-turns 2 \
  --probe-mix identity_disclosure=1.0 \
  --models docs/examples/slurm/models.toml \
  --slurm-config docs/examples/slurm/slurm_collocated_vllm.yaml \
  --out output/trajectories \
  --dry-run
```

3. Submit a live Slurm job, wait, and import into `output/trajectories` (omit `--wait` to return immediately and import later with `usersim simulate --import-slurm output/trajectories/.slurm_batches/<batch-id>.json --models docs/examples/slurm/models.toml --out output/trajectories`; add `array_tasks: {count, max_concurrent}` to `slurm_collocated_vllm.yaml` to shard large runs horizontally):

```bash
# Live Slurm simulation
usersim simulate \
  --locale en_US --num-rows 8 --max-turns 2 \
  --probe-mix identity_disclosure=1.0 \
  --models docs/examples/slurm/models.toml \
  --slurm-config docs/examples/slurm/slurm_collocated_vllm.yaml \
  --out output/trajectories \
  --wait
```

4. Score on Slurm (live local vLLM calls, zero API keys) and render the capability dashboard (offline):

```bash
# Live Slurm evaluation
usersim eval \
  --trajectories output/trajectories \
  --models docs/examples/slurm/models.toml \
  --scorers identity_disclosure \
  --slurm-config docs/examples/slurm/slurm_eval_vllm.yaml \
  --out output/evaluations \
  --wait

# Offline report rendering
usersim report \
  --trajectories output/trajectories \
  --evaluations output/evaluations \
  --out output/report
```

## Using hosted or non-local models

To call a hosted endpoint for one or more roles instead of serving it locally (for example, a hosted `judge_model` or `evaluator_model`), remove that alias from `deployments` in your Slurm YAML, configure its provider in `$DATA_DESIGNER_HOME/model_providers.yaml`, and export its API key in the submit shell. To run hosted-only workloads on a CPU partition, set `deployments: []` and target your CPU partition under `submission`.
