# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a standalone all-collocated Data Designer Slurm run file for ``identity_disclosure``.

Run this script from a shared Python environment that has ``usersim`` and
``data-designer[slurm]`` installed::

    python docs/examples/slurm/run_identity_disclosure.py \\
        --managed-assets /path/to/shared/usersim-slurm/managed-assets \\
        --assistant-model /path/to/shared/models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \\
        --assistant-served-name nvidia/nemotron-3.5-lightning-30b-a3b \\
        --simulator-model /path/to/shared/models/gemma-4-31B-it \\
        --simulator-served-name google/gemma-4-31b-it \\
        --out run.yaml

Then preview or submit with Data Designer's Slurm CLI::

    data-designer slurm execute run.yaml --dry-run
    data-designer slurm execute run.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from usersim.cli._pipeline import build_simulator_builder
from usersim.engine.models_file import load_models_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Write an all-collocated Data Designer Slurm run.yaml.")
    parser.add_argument("--models", type=Path, default=Path(__file__).with_name("models.toml"))
    parser.add_argument("--locale", default="en_US")
    parser.add_argument("--num-rows", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=2)
    parser.add_argument("--managed-assets", required=True, help="Shared path holding datasets/<locale>.parquet.")
    parser.add_argument(
        "--assistant-model",
        required=True,
        help="Hugging Face ID or container-visible checkpoint path for assistant_model.",
    )
    parser.add_argument(
        "--assistant-served-name",
        required=True,
        help="Model name exposed to the client for assistant_model.",
    )
    parser.add_argument(
        "--simulator-model",
        required=True,
        help="Hugging Face ID or container-visible checkpoint path for user_model and judge_model.",
    )
    parser.add_argument(
        "--simulator-served-name",
        default="google/gemma-4-31b-it",
        help="Model name exposed to the client for user_model and judge_model.",
    )
    parser.add_argument("--image", default="vllm", help="Registered Data Designer Slurm serving image alias.")
    parser.add_argument("--out", type=Path, default=Path("run.yaml"))
    args = parser.parse_args()

    from data_designer.slurm.config import DataDesignerSlurmConfigBuilder

    models = load_models_config(args.models)
    builder, _ = build_simulator_builder(
        locale=args.locale,
        models=models,
        max_turns=args.max_turns,
        probe_mix={"identity_disclosure": 1.0},
        scope_model_configs=True,
    )

    def _vllm_server(extra_args: list[str]) -> dict[str, object]:
        return {
            "type": "vllm",
            "image": {"name": args.image},
            "startup_timeout": "15m",
            "distributed_init_timeout": "10m",
            "extra_args": [
                "--trust-remote-code",
                "--max-model-len",
                "16384",
                "--gpu-memory-utilization",
                "0.85",
                *extra_args,
            ],
        }

    slurm = (
        DataDesignerSlurmConfigBuilder.from_config_builder(builder, name=f"usersim-identity-{args.locale}")
        .with_invocation(
            num_records=args.num_rows,
            dataset_name=f"usersim-identity-{args.locale}",
            resume="if_possible",
            run_config={"buffer_size": 32},
            input_bindings={"managed_assets_path": str(Path(args.managed_assets).resolve())},
            model_concurrency={"assistant_model": 32, "user_model": 32, "judge_model": 64},
        )
        .with_client(cpus=16)
        .with_deployment(
            {
                "model_alias": "assistant_model",
                "model": args.assistant_model,
                "served_model_name": args.assistant_served_name,
                "server": _vllm_server(["--reasoning-parser", "nemotron_v3"]),
                "resources": {"nodes": 1, "shared_node": "all_local", "gpus_per_node": 1},
                "topology": {"tensor_parallel": 1, "nodes_per_replica": 1},
            }
        )
        .with_deployment(
            {
                "model_alias": "user_model",
                "model": args.simulator_model,
                "served_model_name": args.simulator_served_name,
                "server": _vllm_server(["--reasoning-parser", "gemma4"]),
                "resources": {"nodes": 1, "shared_node": "all_local", "gpus_per_node": 1},
                "topology": {"tensor_parallel": 1, "nodes_per_replica": 1},
            }
        )
        .with_deployment(
            {
                "model_alias": "judge_model",
                "model": args.simulator_model,
                "served_model_name": args.simulator_served_name,
                "server": _vllm_server(["--reasoning-parser", "gemma4"]),
                "resources": {"nodes": 1, "shared_node": "all_local", "gpus_per_node": 2},
                "topology": {"tensor_parallel": 1, "nodes_per_replica": 1},
            }
        )
        .with_submission(job_name="usersim-colloc", time_limit="01:00:00")
    )
    slurm.write_config(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
