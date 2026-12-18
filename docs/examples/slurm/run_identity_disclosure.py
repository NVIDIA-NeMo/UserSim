# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a standalone Data Designer Slurm run file for ``identity_disclosure``.

Run this script from a shared Python environment that has ``usersim`` and
``data-designer[slurm]`` installed::

    python docs/examples/slurm/run_identity_disclosure.py \\
        --managed-assets /path/to/shared/usersim-slurm/managed-assets \\
        --model /path/to/shared/models/my-model \\
        --served-model-name nvidia/nemotron-3.5-lightning-30b-a3b \\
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
    parser = argparse.ArgumentParser(description="Write a Data Designer Slurm run.yaml for identity_disclosure.")
    parser.add_argument("--models", type=Path, default=Path(__file__).with_name("models.toml"))
    parser.add_argument("--locale", default="en_US")
    parser.add_argument("--num-rows", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=2)
    parser.add_argument("--managed-assets", required=True, help="Shared path holding datasets/<locale>.parquet.")
    parser.add_argument("--model", required=True, help="Hugging Face ID or container-visible checkpoint path.")
    parser.add_argument("--served-model-name", required=True, help="Model name exposed to the client.")
    parser.add_argument("--image", default="vllm", help="Registered Data Designer Slurm serving image alias.")
    parser.add_argument("--tensor-parallel", type=int, default=4)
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

    slurm = (
        DataDesignerSlurmConfigBuilder.from_config_builder(builder, name=f"usersim-identity-{args.locale}")
        .with_invocation(
            num_records=args.num_rows,
            dataset_name=f"usersim-identity-{args.locale}",
            input_bindings={"managed_assets_path": str(Path(args.managed_assets).resolve())},
            model_concurrency={"assistant_model": 8, "user_model": 8, "judge_model": 8},
        )
        .with_client(cpus=8)
        .with_deployment(
            {
                "model_alias": "assistant_model",
                "model": args.model,
                "served_model_name": args.served_model_name,
                "server": {
                    "type": "vllm",
                    "image": {"name": args.image},
                    "startup_timeout": "15m",
                    "distributed_init_timeout": "10m",
                    "extra_args": ["--trust-remote-code", "--max-model-len", "16384"],
                },
                "resources": {"nodes": 1},
                "topology": {"tensor_parallel": args.tensor_parallel, "nodes_per_replica": 1},
            }
        )
        .with_submission(job_name="usersim-identity", time_limit="01:00:00")
    )
    slurm.write_config(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
