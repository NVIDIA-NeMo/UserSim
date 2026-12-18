# Slurm example: `identity_disclosure`

This example runs the `identity_disclosure` probe on Slurm through Data Designer's `data-designer[slurm]` extension. See [`docs/slurm.md`](../../slurm.md) for environment, profile, and image setup.

## Files

- [`models.toml`](models.toml): minimal model configuration for `identity_disclosure` (`user_model`, `assistant_model`, `judge_model`, `evaluator_model`; no `api_response_model` required).
- [`slurm_local_vllm.yaml`](slurm_local_vllm.yaml): Slurm template serving `assistant_model` locally on GPUs via vLLM while keeping `user_model` and `judge_model` on a hosted provider.
- [`slurm_hosted_cpu.yaml`](slurm_hosted_cpu.yaml): hosted-only CPU template (`deployments: []`) suitable for hosted simulation or post-hoc `usersim eval`.
- [`run_identity_disclosure.py`](run_identity_disclosure.py): programmatic Python example building a standalone `DataDesignerSlurmConfig` from `usersim.cli._pipeline.build_simulator_builder`.

## Quick start (CLI)

1. Update the placeholder paths in `slurm_local_vllm.yaml` (`managed_assets_path`, `model`, `image.name`, and `submission` fields) to match your cluster profile.
2. Export your hosted provider API key (for `models.toml`, `NVIDIA_API_KEY`).
3. Validate with a dry run:

```bash
usersim simulate \
  --locale en_US --num-rows 8 --max-turns 2 \
  --probe-mix identity_disclosure=1.0 \
  --models docs/examples/slurm/models.toml \
  --backend slurm \
  --slurm-config docs/examples/slurm/slurm_local_vllm.yaml \
  --out output/trajectories \
  --dry-run
```

4. Submit, wait, and import into `output/trajectories` (omit `--wait` to return immediately and import later with `usersim simulate --import-slurm output/trajectories/.slurm_batches/<batch-id>.json --models docs/examples/slurm/models.toml --out output/trajectories`; add `array_tasks: {count, max_concurrent}` to `slurm_local_vllm.yaml` to shard large runs horizontally):

```bash
usersim simulate \
  --locale en_US --num-rows 8 --max-turns 2 \
  --probe-mix identity_disclosure=1.0 \
  --models docs/examples/slurm/models.toml \
  --backend slurm \
  --slurm-config docs/examples/slurm/slurm_local_vllm.yaml \
  --out output/trajectories \
  --wait
```

5. Score and render the capability dashboard:

```bash
usersim eval \
  --trajectories output/trajectories \
  --models docs/examples/slurm/models.toml \
  --scorers identity_disclosure \
  --out output/evaluations

usersim report \
  --trajectories output/trajectories \
  --evaluations output/evaluations \
  --out output/report
```
