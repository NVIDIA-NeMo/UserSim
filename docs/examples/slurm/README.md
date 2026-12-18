# Slurm example: `identity_disclosure`

This example runs the `identity_disclosure` probe on Slurm through Data Designer's `data-designer[slurm]` extension. See [`docs/slurm.md`](../../slurm.md) for environment, profile, and image setup.

## Files

- [`models.toml`](models.toml): minimal model configuration for `identity_disclosure` (`user_model`, `assistant_model`, `judge_model`, `evaluator_model`; `summary_model` omitted so it reuses `user_model`, and no `api_response_model` required).
- [`slurm_collocated_vllm.yaml`](slurm_collocated_vllm.yaml): **recommended** all-collocated Slurm template serving `assistant_model`, `user_model`, and `judge_model` locally via vLLM on the same node (`shared_node`), with zero hosted API calls or API keys.
- [`slurm_local_vllm.yaml`](slurm_local_vllm.yaml): mixed local and hosted template serving `assistant_model` locally on GPUs via vLLM while calling a hosted provider for `user_model` and `judge_model`.
- [`slurm_hosted_cpu.yaml`](slurm_hosted_cpu.yaml): hosted-only CPU template (`deployments: []`) suitable for hosted simulation or post-hoc `usersim eval`.
- [`run_identity_disclosure.py`](run_identity_disclosure.py): programmatic Python example building a standalone `DataDesignerSlurmConfig` from `usersim.cli._pipeline.build_simulator_builder`.

## Quick start (CLI, all-collocated on Slurm)

1. Update the placeholder paths in `slurm_collocated_vllm.yaml` (`managed_assets_path`, `model`, `image.name`, and `submission` fields) to match your cluster profile. Because every simulator alias is listed under `deployments`, no hosted API key is required.
2. Validate offline with a dry run (no job submitted, no model calls):

```bash
# Offline dry run
usersim simulate \
  --locale en_US --num-rows 8 --max-turns 2 \
  --probe-mix identity_disclosure=1.0 \
  --models docs/examples/slurm/models.toml \
  --backend slurm \
  --slurm-config docs/examples/slurm/slurm_collocated_vllm.yaml \
  --out output/trajectories \
  --dry-run
```

3. Submit a live Slurm job, wait, and import into `output/trajectories` (omit `--wait` to return immediately and import later with `usersim simulate --import-slurm output/trajectories/.slurm_batches/<batch-id>.json --models docs/examples/slurm/models.toml --out output/trajectories`; add `array_tasks: {count, max_concurrent}` to `slurm_collocated_vllm.yaml` to shard large runs horizontally):

```bash
# Live Slurm run
usersim simulate \
  --locale en_US --num-rows 8 --max-turns 2 \
  --probe-mix identity_disclosure=1.0 \
  --models docs/examples/slurm/models.toml \
  --backend slurm \
  --slurm-config docs/examples/slurm/slurm_collocated_vllm.yaml \
  --out output/trajectories \
  --wait
```

4. Score (live model calls) and render the capability dashboard (offline). Pass `--backend slurm` with a single-deployment `evaluator_model` template to run evaluation locally on GPUs too, or use `slurm_hosted_cpu.yaml` / local execution with a hosted provider:

```bash
# Live evaluation
usersim eval \
  --trajectories output/trajectories \
  --models docs/examples/slurm/models.toml \
  --scorers identity_disclosure \
  --out output/evaluations

# Offline report rendering
usersim report \
  --trajectories output/trajectories \
  --evaluations output/evaluations \
  --out output/report
```
