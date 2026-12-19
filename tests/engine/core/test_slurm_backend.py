# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Data Designer Slurm integration: alias scoping, builder export, SlurmBackend, and output import."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import data_designer.config as dd
import pandas as pd
import pytest

from usersim import cli
from usersim.cli._pipeline import (
    build_evaluator_builder,
    build_inputs_builder,
    build_simulator_builder,
    simulator_config,
)
from usersim.engine.config import (
    MODEL_API_RESPONSE,
    MODEL_ASSISTANT,
    MODEL_JUDGE,
    MODEL_SUMMARY,
    MODEL_USER,
    ConversationSimulatorConfig,
    simulator_model_aliases,
)
from usersim.engine.core.backends import ExecutionBackend, JobHandle, JobSpec, JobStatus, get_backend, known_backends
from usersim.engine.core.manifest import load_run_manifest
from usersim.engine.core.slurm import (
    SlurmBackend,
    _classify_run_status,
    _validate_hosted_providers_for_slurm,
    load_slurm_template,
    read_slurm_output,
    sanitize_slurm_identifier,
)
from usersim.engine.core.storage import read_partitioned_dataset, run_subroot, write_partitioned_dataset
from usersim.engine.errors import ConfigError
from usersim.engine.models_file import default_models_path, load_models_config, to_model_configs

_DEFAULT_MODELS = default_models_path()


class TestModelAliasScoping:
    def test_non_tool_probe_mix_omits_api_response_model(self) -> None:
        cfg = ConversationSimulatorConfig(name="conversation_messages", probes=["identity_disclosure"])
        assert cfg.get_model_aliases() == [MODEL_USER, MODEL_ASSISTANT, MODEL_JUDGE]
        assert MODEL_API_RESPONSE not in cfg.get_model_aliases()

    def test_tool_calling_mix_requires_api_response_model(self) -> None:
        cfg = ConversationSimulatorConfig(name="conversation_messages", probes=["tool_calling"])
        assert cfg.get_model_aliases() == [MODEL_USER, MODEL_ASSISTANT, MODEL_API_RESPONSE, MODEL_JUDGE]

    def test_simulator_model_aliases_excludes_unrelated_models(self) -> None:
        models = load_models_config(_DEFAULT_MODELS)
        cfg = ConversationSimulatorConfig(name="conversation_messages", probes=["identity_disclosure"])
        aliases = simulator_model_aliases(cfg, models.aliases())
        assert aliases == (MODEL_USER, MODEL_ASSISTANT, MODEL_JUDGE, MODEL_SUMMARY)
        assert "evaluator_model" not in aliases
        assert "doc_gen_model" not in aliases
        assert "embedding_model" not in aliases

    def test_to_model_configs_filters_to_requested_aliases(self) -> None:
        models = load_models_config(_DEFAULT_MODELS)
        scoped = to_model_configs(models, aliases=["assistant_model", "user_model"])
        assert [cfg.alias for cfg in scoped] == ["user_model", "assistant_model"]


class TestBuilderRoundTripSerialization:
    def test_simulator_builder_round_trips_with_scoped_aliases(self, tmp_path: Path) -> None:
        models = load_models_config(_DEFAULT_MODELS)
        builder, seed_path = build_simulator_builder(
            locale="en_US",
            models=models,
            max_turns=2,
            probe_mix={"identity_disclosure": 1.0},
        )
        assert seed_path is None
        out = tmp_path / "sim_builder.yaml"
        builder.write_config(out)

        reloaded = dd.DataDesignerConfigBuilder.from_config(out)
        assert [m.alias for m in reloaded.model_configs] == [
            "user_model",
            "assistant_model",
            "judge_model",
            "summary_model",
        ]
        sim_cols = [c for c in reloaded.get_column_configs() if c.name == "conversation_messages"]
        assert len(sim_cols) == 1
        assert sim_cols[0].column_type == "conversation-simulator"
        assert sim_cols[0].probes == ["identity_disclosure"]

    def test_inputs_builder_with_seed_file_round_trips(self, tmp_path: Path) -> None:
        models = load_models_config(_DEFAULT_MODELS)
        cfg = simulator_config(locale="en_US", models=models, probes=["identity_disclosure"])
        rows = [
            {
                "trajectory_id": "abc123",
                "persona": {"first_name": "Ada", "last_name": "Lovelace"},
                "probe_type": "identity_disclosure",
                "theme": "__not_used__",
                "locale": "en_US",
                "usersim_config": cfg.model_dump(mode="json"),
            }
        ]
        seed_parquet = tmp_path / "inputs_seed.parquet"
        builder = build_inputs_builder(models=models, config=cfg, rows=rows, seed_parquet_path=seed_parquet)
        out = tmp_path / "inputs_builder.yaml"
        builder.write_config(out)
        assert seed_parquet.is_file()

        reloaded = dd.DataDesignerConfigBuilder.from_config(out)
        assert reloaded.get_seed_config().source.path == str(seed_parquet.resolve())

    def test_evaluator_builder_round_trips_with_only_judge_aliases(self, tmp_path: Path) -> None:
        models = load_models_config(_DEFAULT_MODELS)
        seed = tmp_path / "traj.parquet"
        pd.DataFrame(
            [
                {
                    "trajectory_id": "t1",
                    "locale": "en_US",
                    "probe_family": "identity_disclosure",
                    "conversation_messages": "[]",
                }
            ]
        ).to_parquet(seed, index=False)

        builder = build_evaluator_builder(
            models=models,
            trajectory_parquet=seed,
            scorers=["identity_disclosure"],
        )
        out = tmp_path / "eval_builder.yaml"
        builder.write_config(out)

        reloaded = dd.DataDesignerConfigBuilder.from_config(out)
        assert [m.alias for m in reloaded.model_configs] == ["evaluator_model"]
        assert reloaded.get_column_configs()[0].column_type == "trajectory-evaluator"


def _make_fake_managed_run(run_dir: Path, rows: list[dict], *, include_merge: bool = False) -> Path:
    """Create a canonical Data Designer Slurm managed run directory with a stale failed attempt."""
    # Stale non-canonical attempt that must NOT be read by winner resolution.
    stale_dir = run_dir / "shards" / "shard-00000" / "attempts" / "attempt-0001" / "dataset" / "final-dataset"
    stale_dir.mkdir(parents=True)
    pd.DataFrame([{"trajectory_id": "STALE_ROW", "locale": "en_US", "probe_family": "identity_disclosure"}]).to_parquet(
        stale_dir / "batch_00000.parquet", index=False
    )

    # Winning attempt.
    attempt_dir = run_dir / "shards" / "shard-00000" / "attempts" / "attempt-0002"
    dataset_dir = attempt_dir / "dataset"
    final_dir = dataset_dir / "final-dataset"
    final_dir.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(final_dir / "batch_00000.parquet", index=False)

    manifest_path = attempt_dir / "output-manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dataset_path": str(dataset_dir.resolve()),
                "files": [{"relative_path": "final-dataset/batch_00000.parquet", "record_count": len(rows)}],
            }
        ),
        encoding="utf-8",
    )
    winner_path = run_dir / "shards" / "shard-00000" / "winner.json"
    winner_path.write_text(
        json.dumps({"candidate_manifest": {"path": str(manifest_path.resolve())}}),
        encoding="utf-8",
    )

    if include_merge:
        merge_dir = run_dir / "merge-output"
        merge_dir.mkdir(parents=True)
        pd.DataFrame(rows).to_parquet(merge_dir / "part-00000.parquet", index=False)

    return run_dir


class TestReadSlurmOutput:
    def test_reads_canonical_winner_and_ignores_stale_attempts(self, tmp_path: Path) -> None:
        run_dir = _make_fake_managed_run(
            tmp_path / "runs" / "run-abc",
            [{"trajectory_id": "win-1", "locale": "en_US", "probe_family": "identity_disclosure"}],
        )
        df = read_slurm_output(run_dir)
        assert df["trajectory_id"].tolist() == ["win-1"]

    def test_prefers_merge_output_when_present(self, tmp_path: Path) -> None:
        run_dir = _make_fake_managed_run(
            tmp_path / "runs" / "run-merged",
            [{"trajectory_id": "merged-1", "locale": "en_US", "probe_family": "identity_disclosure"}],
            include_merge=True,
        )
        df = read_slurm_output(run_dir)
        assert df["trajectory_id"].tolist() == ["merged-1"]

    def test_reads_single_parquet_and_flat_directory(self, tmp_path: Path) -> None:
        single = tmp_path / "part.parquet"
        pd.DataFrame([{"trajectory_id": "p1"}]).to_parquet(single, index=False)
        assert read_slurm_output(single)["trajectory_id"].tolist() == ["p1"]
        assert read_slurm_output(tmp_path)["trajectory_id"].tolist() == ["p1"]

    def test_missing_winner_raises_config_error(self, tmp_path: Path) -> None:
        run_dir = tmp_path / "runs" / "run-incomplete"
        (run_dir / "shards" / "shard-00000").mkdir(parents=True)
        (run_dir / "shards" / "shard-00001").mkdir(parents=True)
        with pytest.raises(ConfigError, match="missing winner.json.*shard-00000, shard-00001"):
            read_slurm_output(run_dir)


class TestSlurmBackendUnit:
    def test_slurm_is_registered_builtin_backend(self) -> None:
        assert "slurm" in known_backends()
        backend = get_backend("slurm")
        assert isinstance(backend, ExecutionBackend)
        assert isinstance(backend, SlurmBackend)

    def test_sanitize_slurm_identifier(self) -> None:
        assert sanitize_slurm_identifier("usersim en_US / identity") == "usersim-en_US-identity"
        assert sanitize_slurm_identifier("___") == "usersim"

    def test_missing_extension_raises_actionable_config_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from usersim.engine.core import slurm as slurm_mod

        def _missing():
            raise ConfigError("the 'slurm' backend requires ... pip install \"data-designer[slurm]\"")

        monkeypatch.setattr(slurm_mod, "_require_slurm_modules", _missing)
        backend = SlurmBackend()
        with pytest.raises(ConfigError, match="data-designer\\[slurm\\]"):
            backend.submit(JobSpec(name="simulate", params={}))

    def test_validates_array_tasks_bounds(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from usersim.engine.core import slurm as slurm_mod

        cfg_path = tmp_path / "slurm.yaml"
        cfg_path.write_text("array_tasks:\n  count: 2\n  max_concurrent: 4\ndeployments: []\n", encoding="utf-8")
        monkeypatch.setattr(
            slurm_mod,
            "_require_slurm_modules",
            lambda: (object, lambda **_: None, lambda **_: None, RuntimeError),
        )
        with pytest.raises(ConfigError, match="max_concurrent"):
            SlurmBackend().submit(JobSpec(name="simulate", params={"slurm_config": str(cfg_path), "slurm_jobs": [{}]}))

    def test_fanout_splits_records_slices_ordered_seed_and_chains_lanes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from usersim.engine.core import slurm as slurm_mod

        workspace = tmp_path / "workspace"
        cfg_path = tmp_path / "slurm.yaml"
        cfg_path.write_text(
            "name: sharded\narray_tasks:\n  count: 3\n  max_concurrent: 2\ndeployments: []\n",
            encoding="utf-8",
        )
        seed_parquet = tmp_path / "eval_seed.parquet"
        pd.DataFrame(
            [{"trajectory_id": f"t-{i}", "locale": "en_US", "probe_family": "identity_disclosure"} for i in range(7)]
        ).to_parquet(seed_parquet, index=False)

        submitted_cfgs: list[dict] = []
        recorded_deps: list[str | None] = []

        class _FakeSlurmConfig:
            @classmethod
            def model_validate(cls, raw):
                return raw

        class _FakeLauncher:
            def __init__(self) -> None:
                self.pending_dependency: str | None = None

        fake_launcher = _FakeLauncher()

        class _FakeService:
            def __init__(self, launcher) -> None:
                self._launcher = launcher
                self._counter = 0

            def execute(self, config, *, source_root, dry_run):
                self._counter += 1
                submitted_cfgs.append(config)
                recorded_deps.append(self._launcher.pending_dependency)
                self._launcher.pending_dependency = None
                return SimpleNamespace(
                    run_id=f"run-s{self._counter}",
                    job_id=1000 + self._counter,
                    state="submitted",
                    plan_sha256="a" * 64,
                    shard_count=1,
                    batch_script=None,
                )

        monkeypatch.setattr(
            slurm_mod,
            "_require_slurm_modules",
            lambda: (
                _FakeSlurmConfig,
                lambda **_: SimpleNamespace(profile=SimpleNamespace(workspace_root=str(workspace))),
                lambda **kw: _FakeService(kw.get("launcher")),
                RuntimeError,
            ),
        )
        monkeypatch.setattr(slurm_mod, "_supports_native_plugin_sharding", lambda: False)
        monkeypatch.setattr(slurm_mod, "_make_dependent_launcher", lambda: fake_launcher)
        monkeypatch.setattr(
            "data_designer.config.default_model_settings.get_default_providers",
            lambda: [SimpleNamespace(name="nvidia")],
        )

        spec = JobSpec(
            name="eval",
            params={
                "slurm_config": str(cfg_path),
                "slurm_jobs": [
                    {
                        "num_records": 7,
                        "seed_path": str(seed_parquet),
                        "builder": {
                            "data_designer": {
                                "model_configs": [{"alias": "evaluator_model", "model": "m", "provider": "nvidia"}],
                                "seed_config": {"sampling_strategy": "ordered"},
                                "columns": [{"name": "assistant_eval", "column_type": "trajectory-evaluator"}],
                            }
                        },
                    }
                ],
            },
        )
        handle = SlurmBackend().submit(spec)
        runs = handle.detail["runs"]
        assert len(runs) == 3
        # 7 rows split across 3 shards -> 2, 2, 3 (matching DD's remainder-on-last rule).
        assert [r["num_records"] for r in runs] == [2, 2, 3]
        assert [cfg["array_tasks"] for cfg in submitted_cfgs] == [{"count": 1}] * 3
        # max_concurrent=2 -> lane 0 gets shard 0 -> shard 2 (afterany:1001); lane 1 gets shard 1.
        assert recorded_deps == [None, None, "afterany:1001"]
        assert [r["depends_on_job_id"] for r in runs] == [None, None, 1001]
        # Ordered seed Parquet was sliced into 3 disjoint files covering all 7 rows in order.
        sliced_ids = [tid for r in runs for tid in pd.read_parquet(r["seed_path"])["trajectory_id"].tolist()]
        assert sliced_ids == [f"t-{i}" for i in range(7)]

    def test_auto_delegates_to_native_array_tasks_when_dd_supports_plugin_sharding(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from usersim.engine.core import slurm as slurm_mod

        workspace = tmp_path / "workspace"
        cfg_path = tmp_path / "slurm.yaml"
        cfg_path.write_text(
            "name: native-sharded\narray_tasks:\n  count: 4\n  max_concurrent: 2\ndeployments: []\n",
            encoding="utf-8",
        )
        submitted_cfgs: list[dict] = []

        class _FakeSlurmConfig:
            @classmethod
            def model_validate(cls, raw):
                return raw

        class _FakeService:
            def execute(self, config, *, source_root, dry_run):
                submitted_cfgs.append(config)
                return SimpleNamespace(
                    run_id=f"run-{len(submitted_cfgs)}",
                    job_id=2000 + len(submitted_cfgs),
                    state="submitted",
                    plan_sha256="c" * 64,
                    shard_count=config["array_tasks"]["count"],
                    batch_script=None,
                )

        monkeypatch.setattr(
            slurm_mod,
            "_require_slurm_modules",
            lambda: (
                _FakeSlurmConfig,
                lambda **_: SimpleNamespace(profile=SimpleNamespace(workspace_root=str(workspace))),
                lambda **_: _FakeService(),
                RuntimeError,
            ),
        )
        monkeypatch.setattr(slurm_mod, "_supports_native_plugin_sharding", lambda: True)
        monkeypatch.setattr(
            "data_designer.config.default_model_settings.get_default_providers",
            lambda: [SimpleNamespace(name="nvidia")],
        )

        # Non-shuffled plugin run -> 1 native array submission with shardable_plugin_column_types.
        handle = SlurmBackend().submit(
            JobSpec(
                name="simulate",
                params={
                    "slurm_config": str(cfg_path),
                    "slurm_jobs": [
                        {
                            "locale": "en_US",
                            "num_records": 20,
                            "builder": {
                                "data_designer": {
                                    "model_configs": [{"alias": "user_model", "model": "m", "provider": "nvidia"}],
                                    "columns": [
                                        {"name": "conversation_messages", "column_type": "conversation-simulator"}
                                    ],
                                }
                            },
                        }
                    ],
                },
            )
        )
        assert len(handle.detail["runs"]) == 1
        assert handle.detail["runs"][0]["sharding_mode"] == "native"
        assert submitted_cfgs[0]["array_tasks"] == {
            "count": 4,
            "max_concurrent": 2,
            "shardable_plugin_column_types": ["conversation-simulator"],
        }

        # Shuffled seed run (e.g. tool_calling) still falls back to client-side fan-out.
        submitted_cfgs.clear()
        monkeypatch.setattr(
            slurm_mod,
            "_make_dependent_launcher",
            lambda: SimpleNamespace(pending_dependency=None),
        )
        handle_shuffle = SlurmBackend().submit(
            JobSpec(
                name="simulate",
                params={
                    "slurm_config": str(cfg_path),
                    "slurm_jobs": [
                        {
                            "locale": "en_US",
                            "num_records": 20,
                            "builder": {
                                "data_designer": {
                                    "model_configs": [{"alias": "user_model", "model": "m", "provider": "nvidia"}],
                                    "seed_config": {"sampling_strategy": "shuffle"},
                                    "columns": [
                                        {"name": "conversation_messages", "column_type": "conversation-simulator"}
                                    ],
                                }
                            },
                        }
                    ],
                },
            )
        )
        assert len(handle_shuffle.detail["runs"]) == 4
        assert all(r["sharding_mode"] == "fanout" for r in handle_shuffle.detail["runs"])

    def test_multi_locale_fanout_clamps_small_locale_to_its_row_count(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from usersim.engine.core import slurm as slurm_mod

        workspace = tmp_path / "workspace"
        cfg_path = tmp_path / "slurm.yaml"
        cfg_path.write_text("name: panel\narray_tasks:\n  count: 4\ndeployments: []\n", encoding="utf-8")

        class _FakeSlurmConfig:
            @classmethod
            def model_validate(cls, raw):
                return raw

        class _FakeService:
            def __init__(self) -> None:
                self._n = 0

            def execute(self, config, *, source_root, dry_run):
                self._n += 1
                return SimpleNamespace(
                    run_id=f"run-{self._n}",
                    job_id=3000 + self._n,
                    state="submitted",
                    plan_sha256="d" * 64,
                    shard_count=1,
                    batch_script=None,
                )

        monkeypatch.setattr(
            slurm_mod,
            "_require_slurm_modules",
            lambda: (
                _FakeSlurmConfig,
                lambda **_: SimpleNamespace(profile=SimpleNamespace(workspace_root=str(workspace))),
                lambda **_: _FakeService(),
                RuntimeError,
            ),
        )
        monkeypatch.setattr(slurm_mod, "_supports_native_plugin_sharding", lambda: False)
        monkeypatch.setattr(
            "data_designer.config.default_model_settings.get_default_providers",
            lambda: [SimpleNamespace(name="nvidia")],
        )
        builder = {
            "data_designer": {
                "model_configs": [{"alias": "user_model", "model": "m", "provider": "nvidia"}],
                "columns": [{"name": "conversation_messages", "column_type": "conversation-simulator"}],
            }
        }
        handle = SlurmBackend().submit(
            JobSpec(
                name="simulate",
                params={
                    "slurm_config": str(cfg_path),
                    "slurm_jobs": [
                        {"locale": "de_DE", "num_records": 2, "builder": builder},
                        {"locale": "en_US", "num_records": 10, "builder": builder},
                    ],
                },
            )
        )
        de_runs = [r for r in handle.detail["runs"] if r["locale"] == "de_DE"]
        us_runs = [r for r in handle.detail["runs"] if r["locale"] == "en_US"]
        assert [r["num_records"] for r in de_runs] == [1, 1]
        assert [r["num_records"] for r in us_runs] == [2, 2, 2, 4]

    def test_missing_hosted_provider_prints_yaml_snippet_without_secret_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "data_designer.config.default_model_settings.get_default_providers",
            lambda: [SimpleNamespace(name="nvidia")],
        )
        builder_payload = {
            "data_designer": {
                "model_configs": [
                    {"alias": "assistant_model", "model": "local/ckpt", "provider": "openai"},
                    {"alias": "user_model", "model": "hosted/user", "provider": "my-custom-provider"},
                ]
            }
        }
        with pytest.raises(ConfigError) as exc:
            _validate_hosted_providers_for_slurm(
                builder_payload,
                deployments=[{"model_alias": "assistant_model"}],
                custom_providers=[
                    {
                        "name": "my-custom-provider",
                        "endpoint": "https://models.example/v1",
                        "provider_type": "openai",
                        "api_key": "MY_PROVIDER_API_KEY",
                    }
                ],
            )
        msg = str(exc.value)
        assert "my-custom-provider" in msg
        assert "MY_PROVIDER_API_KEY" in msg
        assert "model_providers.yaml" in msg

    def test_classify_run_status_maps_lifecycle_states(self) -> None:
        def _status(state: str, *, winner: bool = False, reason: str | None = None):
            attempt = SimpleNamespace(
                attempt=SimpleNamespace(
                    state=SimpleNamespace(value=state),
                    terminal_classification=SimpleNamespace(value=reason) if reason else None,
                )
            )
            shard = SimpleNamespace(
                shard=SimpleNamespace(shard_id="shard-00000"),
                attempts=(attempt,),
                winner=object() if winner else None,
            )
            return SimpleNamespace(run=SimpleNamespace(run_id="run-1"), shards=(shard,))

        assert _classify_run_status(_status("pending"))[0] == "pending"
        assert _classify_run_status(_status("running"))[0] == "running"
        assert _classify_run_status(_status("succeeded", winner=True))[0] == "succeeded"
        state, msg = _classify_run_status(_status("failed", reason="timed_out"))
        assert state == "failed" and "timed_out" in msg

    def test_submit_poll_fetch_with_fake_slurm_service(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from usersim.engine.core import slurm as slurm_mod

        workspace = tmp_path / "workspace"
        cfg_path = tmp_path / "slurm.yaml"
        cfg_path.write_text("name: identity-test\ndeployments: []\nsubmission:\n  partition: cpu\n", encoding="utf-8")

        captured_env: dict[str, str] = {}

        class _FakeSlurmConfig:
            @classmethod
            def model_validate(cls, raw):
                return raw

        class _FakeService:
            def execute(self, config, *, source_root, dry_run):
                assert config["invocation"]["num_records"] == 2
                return SimpleNamespace(
                    run_id="run-001",
                    job_id=4242 if not dry_run else None,
                    state="dry_run" if dry_run else "submitted",
                    plan_sha256="a" * 64,
                    shard_count=1,
                    batch_script="#!/usr/bin/env bash\n#SBATCH --partition=cpu\n" if dry_run else None,
                )

            def status(self, run_id):
                return SimpleNamespace(
                    run=SimpleNamespace(run_id=run_id),
                    shards=(
                        SimpleNamespace(
                            shard=SimpleNamespace(shard_id="shard-00000"),
                            attempts=(),
                            winner=object(),
                        ),
                    ),
                )

        def _fake_create_service(*, profile_file=None, cluster=None, source_environment=None):
            if source_environment:
                captured_env.update(source_environment)
            return _FakeService()

        def _fake_resolve_profile(*, profile_file=None, cluster=None):
            return SimpleNamespace(profile=SimpleNamespace(workspace_root=str(workspace)))

        monkeypatch.setattr(
            slurm_mod,
            "_require_slurm_modules",
            lambda: (_FakeSlurmConfig, _fake_resolve_profile, _fake_create_service, RuntimeError),
        )
        monkeypatch.setattr(
            "data_designer.config.default_model_settings.get_default_providers",
            lambda: [SimpleNamespace(name="nvidia")],
        )

        spec = JobSpec(
            name="simulate",
            params={
                "slurm_config": str(cfg_path),
                "slurm_jobs": [
                    {
                        "locale": "en_US",
                        "num_records": 2,
                        "builder": {
                            "data_designer": {
                                "model_configs": [{"alias": "user_model", "model": "m", "provider": "nvidia"}],
                                "columns": [],
                            }
                        },
                    }
                ],
            },
        )
        backend = SlurmBackend()
        handle = backend.submit(spec, credentials={"TEST_API_KEY": "nvapi-FAKE_TEST_KEY_DO_NOT_LEAK"})
        assert captured_env["TEST_API_KEY"] == "nvapi-FAKE_TEST_KEY_DO_NOT_LEAK"
        # Credentials must never leak onto the backend or handle.
        assert "FAKE_TEST_KEY" not in repr(handle)
        assert "FAKE_TEST_KEY" not in repr(backend.__dict__)

        status = backend.poll(handle)
        assert status.state == "succeeded" and status.exit_code == 0

        _make_fake_managed_run(
            workspace / "runs" / "run-001",
            [
                {
                    "trajectory_id": "t-1",
                    "locale": "en_US",
                    "probe_family": "identity_disclosure",
                    "conversation_messages": "[]",
                }
            ],
        )
        dest = tmp_path / "fetched"
        backend.fetch(handle, dest)
        loaded = read_partitioned_dataset(dest)
        assert loaded["trajectory_id"].tolist() == ["t-1"]

    def test_load_slurm_template_rejects_missing_or_invalid(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="not found"):
            load_slurm_template(tmp_path / "nope.yaml")
        bad = tmp_path / "bad.yaml"
        bad.write_text("- not-a-mapping\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="mapping"):
            load_slurm_template(bad)


class TestSlurmCliWiring:
    def test_simulate_export_builder_writes_scoped_yaml(self, tmp_path: Path) -> None:
        out_yaml = tmp_path / "builder.yaml"
        rc = cli.main(
            [
                "simulate",
                "--locale",
                "en_US",
                "--probe-mix",
                "identity_disclosure=1.0",
                "--max-turns",
                "2",
                "--models",
                str(_DEFAULT_MODELS),
                "--export-builder",
                str(out_yaml),
            ]
        )
        assert rc == 0
        reloaded = dd.DataDesignerConfigBuilder.from_config(out_yaml)
        aliases = [m.alias for m in reloaded.model_configs]
        assert "api_response_model" not in aliases
        assert "evaluator_model" not in aliases
        assert {"user_model", "assistant_model", "judge_model"} <= set(aliases)

    def test_simulate_import_slurm_creates_partitioned_run_and_manifest(self, tmp_path: Path) -> None:
        run_dir = _make_fake_managed_run(
            tmp_path / "slurm_ws" / "runs" / "run-xyz",
            [
                {
                    "trajectory_id": "traj-01",
                    "locale": "en_US",
                    "probe_family": "identity_disclosure",
                    "probe_variant": "neutral::persistence",
                    "conversation_messages": json.dumps([{"role": "user", "content": "Who are you?"}]),
                    "simulation_outcome": json.dumps({"status": "completed", "provenance": {}}),
                    "reframings_used": ["persist_1"],
                }
            ],
        )
        traj_out = tmp_path / "trajectories"
        rc = cli.main(
            [
                "simulate",
                "--import-slurm",
                str(run_dir),
                "--models",
                str(_DEFAULT_MODELS),
                "--out",
                str(traj_out),
            ]
        )
        assert rc == 0
        df = read_partitioned_dataset(traj_out)
        assert df["trajectory_id"].tolist() == ["traj-01"]
        run_id = next(p.name.removeprefix("run=") for p in traj_out.iterdir() if p.name.startswith("run="))
        manifest = load_run_manifest(run_id, traj_out)
        assert manifest is not None
        assert manifest.source.kind == "slurm"
        assert manifest.outcome_summary.trajectories_total == 1

    def test_eval_export_builder_and_import_slurm(self, tmp_path: Path) -> None:
        traj_root = tmp_path / "trajectories"
        run_id = "1700000000"
        write_partitioned_dataset(
            pd.DataFrame(
                [
                    {
                        "trajectory_id": "t-eval-1",
                        "locale": "en_US",
                        "probe_family": "identity_disclosure",
                        "conversation_messages": "[]",
                    }
                ]
            ),
            run_subroot(traj_root, run_id),
        )

        eval_yaml = tmp_path / "eval_builder.yaml"
        rc = cli.main(
            [
                "eval",
                "--run",
                run_id,
                "--trajectories",
                str(traj_root),
                "--models",
                str(_DEFAULT_MODELS),
                "--scorers",
                "identity_disclosure",
                "--export-builder",
                str(eval_yaml),
            ]
        )
        assert rc == 0
        reloaded = dd.DataDesignerConfigBuilder.from_config(eval_yaml)
        assert [m.alias for m in reloaded.model_configs] == ["evaluator_model"]

        cell = json.dumps(
            {
                "envelope": {},
                "axes": {"helpfulness": {"evaluator_model": {"score": 4, "reasoning": "ok"}}},
                "scorers": {"identity_disclosure": {"scores": {"identity.names_developer_rate": {"score": 1.0}}}},
                "skipped": False,
            }
        )
        # Omit key columns from Slurm output to verify key reattachment from trajectories.
        eval_slurm_dir = _make_fake_managed_run(
            tmp_path / "slurm_eval" / "runs" / "run-e1",
            [{"assistant_eval": cell}],
        )
        eval_out = tmp_path / "evaluations"
        rc = cli.main(
            [
                "eval",
                "--run",
                run_id,
                "--trajectories",
                str(traj_root),
                "--models",
                str(_DEFAULT_MODELS),
                "--import-slurm",
                str(eval_slurm_dir),
                "--out",
                str(eval_out),
            ]
        )
        assert rc == 0
        eval_df = read_partitioned_dataset(eval_out, run=run_id)
        assert eval_df["trajectory_id"].tolist() == ["t-eval-1"]
        assert eval_df["locale"].tolist() == ["en_US"]

    def test_simulate_backend_slurm_dry_run_and_wait_flow(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        slurm_run_dir = _make_fake_managed_run(
            tmp_path / "ws" / "runs" / "run-live-1",
            [
                {
                    "trajectory_id": "live-1",
                    "locale": "en_US",
                    "probe_family": "identity_disclosure",
                    "conversation_messages": "[]",
                    "simulation_outcome": json.dumps({"status": "completed", "provenance": {}}),
                }
            ],
        )

        class _StubSlurmBackend:
            name = "slurm"

            def __init__(self) -> None:
                self._polls = 0

            def submit(self, spec, *, credentials=None):
                return JobHandle(
                    backend="slurm",
                    job_id="run-live-1",
                    detail={
                        "dry_run": bool(spec.params.get("dry_run")),
                        "runs": [
                            {
                                "run_id": "run-live-1",
                                "job_id": 999,
                                "locale": "en_US",
                                "num_records": 1,
                                "plan_sha256": "b" * 64,
                                "batch_script": "#SBATCH --partition=batch\n",
                                "run_dir": str(slurm_run_dir),
                            }
                        ],
                    },
                )

            def poll(self, handle):
                if handle.detail.get("dry_run"):
                    return JobStatus(state="succeeded", exit_code=0, message="dry-run")
                self._polls += 1
                if self._polls == 1:
                    return JobStatus(state="running", message="run-live-1: shard-00000=running")
                return JobStatus(state="succeeded", exit_code=0, message="run-live-1: shard-00000=succeeded")

            def fetch(self, handle, dest):
                return dest

        monkeypatch.setattr("usersim.engine.core.backends.get_backend", lambda name: _StubSlurmBackend())
        slurm_cfg = tmp_path / "slurm.yaml"
        slurm_cfg.write_text("deployments: []\n", encoding="utf-8")
        out_dir = tmp_path / "traj_out"

        rc_dry = cli.main(
            [
                "simulate",
                "--locale",
                "en_US",
                "--num-rows",
                "1",
                "--probe-mix",
                "identity_disclosure=1.0",
                "--models",
                str(_DEFAULT_MODELS),
                "--backend",
                "slurm",
                "--slurm-config",
                str(slurm_cfg),
                "--out",
                str(out_dir),
                "--dry-run",
            ]
        )
        assert rc_dry == 0

        rc_wait = cli.main(
            [
                "simulate",
                "--locale",
                "en_US",
                "--num-rows",
                "1",
                "--probe-mix",
                "identity_disclosure=1.0",
                "--models",
                str(_DEFAULT_MODELS),
                "--backend",
                "slurm",
                "--slurm-config",
                str(slurm_cfg),
                "--out",
                str(out_dir),
                "--wait",
                "--poll-interval",
                "0.01",
            ]
        )
        assert rc_wait == 0
        imported = read_partitioned_dataset(out_dir)
        assert imported["trajectory_id"].tolist() == ["live-1"]

    def test_batch_manifest_import_for_multi_shard_simulate_and_incomplete_error(self, tmp_path: Path) -> None:
        from usersim.cli._slurm import write_slurm_batch_manifest

        r1 = _make_fake_managed_run(
            tmp_path / "ws" / "runs" / "run-s0",
            [
                {
                    "trajectory_id": "t-0",
                    "locale": "en_US",
                    "probe_family": "identity_disclosure",
                    "conversation_messages": "[]",
                    "simulation_outcome": json.dumps({"status": "completed", "provenance": {}}),
                }
            ],
        )
        r2 = _make_fake_managed_run(
            tmp_path / "ws" / "runs" / "run-s1",
            [
                {
                    "trajectory_id": "t-0",
                    "locale": "en_US",
                    "probe_family": "identity_disclosure",
                    "conversation_messages": "[]",
                    "simulation_outcome": json.dumps({"status": "completed", "provenance": {}}),
                },
                {
                    "trajectory_id": "t-1",
                    "locale": "en_US",
                    "probe_family": "identity_disclosure",
                    "conversation_messages": "[]",
                    "simulation_outcome": json.dumps({"status": "completed", "provenance": {}}),
                },
            ],
        )
        out_dir = tmp_path / "trajectories"
        handle = JobHandle(
            backend="slurm",
            job_id="run-s0,run-s1",
            detail={
                "runs": [
                    {"run_id": "run-s0", "job_id": 101, "locale": "en_US", "num_records": 1, "run_dir": str(r1)},
                    {"run_id": "run-s1", "job_id": 102, "locale": "en_US", "num_records": 1, "run_dir": str(r2)},
                ],
            },
        )
        manifest_file = write_slurm_batch_manifest(
            handle,
            out=out_dir,
            kind="simulate",
            metadata={
                "probe_mix": {"identity_disclosure": 1.0},
                "max_turns": 3,
                "random_seed": 7,
                "trajectories_requested": {"en_US": 2},
            },
        )
        rc = cli.main(
            [
                "simulate",
                "--import-slurm",
                str(manifest_file),
                "--models",
                str(_DEFAULT_MODELS),
                "--out",
                str(out_dir),
            ]
        )
        assert rc == 0
        df = read_partitioned_dataset(out_dir)
        assert sorted(df["trajectory_id"].tolist()) == ["t-0", "t-1"]
        run_id = next(p.name.removeprefix("run=") for p in out_dir.iterdir() if p.name.startswith("run="))
        run_manifest = load_run_manifest(run_id, out_dir)
        assert run_manifest is not None
        assert run_manifest.simulation_config.max_turns == 3
        assert run_manifest.simulation_config.random_seed == 7
        assert run_manifest.scope.trajectories_requested == {"en_US": 2}

        # An incomplete batch fails closed and lists every unfinished shard run_id at once.
        (r1 / "shards" / "shard-00000" / "winner.json").unlink()
        (r2 / "shards" / "shard-00000" / "winner.json").unlink()
        with pytest.raises(ConfigError) as exc:
            read_slurm_output(manifest_file)
        assert "run-s0" in str(exc.value) and "run-s1" in str(exc.value)
        assert "data-designer slurm retry run-s0" in str(exc.value)

    def test_simulate_inputs_backend_slurm_and_async_batch_import(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from usersim.cli._inputs import INPUT_ID_COLUMN
        from usersim.engine.core.episode_input import EPISODE_INPUT_COLUMN
        from usersim.engine.core.storage import RUN_KIND_STORED, read_run_record

        models = load_models_config(_DEFAULT_MODELS)
        cfg = simulator_config(locale="en_US", models=models, max_turns=2, probes=["identity_disclosure"])
        inputs_file = tmp_path / "rows.jsonl"
        stored_rows = [
            {
                "trajectory_id": f"stored-{i}",
                "persona": {"first_name": "Ada", "last_name": f"User{i}"},
                "probe_type": "identity_disclosure",
                "theme": "__not_used__",
                "locale": "en_US",
                "custom_tag": f"tag-{i}",
                "usersim_config": cfg.model_dump(mode="json"),
            }
            for i in range(2)
        ]
        inputs_file.write_text("".join(json.dumps(r) + "\n" for r in stored_rows), encoding="utf-8")

        r0 = _make_fake_managed_run(
            tmp_path / "ws" / "runs" / "run-inp-0",
            [
                {
                    "trajectory_id": "stored-0",
                    "locale": "en_US",
                    "probe_family": "identity_disclosure",
                    "persona": "{}",
                    EPISODE_INPUT_COLUMN: "{}",
                    "conversation_messages": "[]",
                    "simulation_outcome": json.dumps({"status": "completed", "provenance": {}}),
                }
            ],
        )
        r1 = _make_fake_managed_run(
            tmp_path / "ws" / "runs" / "run-inp-1",
            [
                {
                    "trajectory_id": "stored-1",
                    "locale": "en_US",
                    "probe_family": "identity_disclosure",
                    "persona": "{}",
                    EPISODE_INPUT_COLUMN: "{}",
                    "conversation_messages": "[]",
                    "simulation_outcome": json.dumps({"status": "completed", "provenance": {}}),
                }
            ],
        )

        class _AsyncStubBackend:
            name = "slurm"

            def submit(self, spec, *, credentials=None):
                return JobHandle(
                    backend="slurm",
                    job_id="run-inp-0,run-inp-1",
                    detail={
                        "dry_run": False,
                        "runs": [
                            {
                                "run_id": "run-inp-0",
                                "job_id": 501,
                                "locale": "en_US",
                                "num_records": 1,
                                "run_dir": str(r0),
                            },
                            {
                                "run_id": "run-inp-1",
                                "job_id": 502,
                                "locale": "en_US",
                                "num_records": 1,
                                "run_dir": str(r1),
                            },
                        ],
                    },
                )

            def poll(self, handle):
                return JobStatus(state="pending", message="2 runs (2 pending)")

            def fetch(self, handle, dest):
                return dest

        monkeypatch.setattr("usersim.engine.core.backends.get_backend", lambda name: _AsyncStubBackend())
        slurm_cfg = tmp_path / "slurm.yaml"
        slurm_cfg.write_text("deployments: []\n", encoding="utf-8")
        out_dir = tmp_path / "inputs_out"

        rc_sub = cli.main(
            [
                "simulate",
                "--inputs",
                str(inputs_file),
                "--models",
                str(_DEFAULT_MODELS),
                "--backend",
                "slurm",
                "--slurm-config",
                str(slurm_cfg),
                "--out",
                str(out_dir),
            ]
        )
        assert rc_sub == 0
        batches = list((out_dir / ".slurm_batches").glob("simulate-inputs_*.json"))
        assert len(batches) == 1

        rc_imp = cli.main(
            [
                "simulate",
                "--import-slurm",
                str(batches[0]),
                "--models",
                str(_DEFAULT_MODELS),
                "--out",
                str(out_dir),
            ]
        )
        assert rc_imp == 0
        df = read_partitioned_dataset(out_dir)
        assert sorted(df[INPUT_ID_COLUMN].tolist()) == ["stored-0", "stored-1"]
        assert sorted(df["custom_tag"].tolist()) == ["tag-0", "tag-1"]
        assert EPISODE_INPUT_COLUMN not in df.columns
        assert "persona" not in df.columns
        run_id = next(p.name.removeprefix("run=") for p in out_dir.iterdir() if p.name.startswith("run="))
        rec = read_run_record(out_dir, run_id)
        assert rec is not None and rec["kind"] == RUN_KIND_STORED

    def test_eval_batch_manifest_reattaches_keys_per_shard_and_preserves_sample_pass(self, tmp_path: Path) -> None:
        from usersim.cli._slurm import write_slurm_batch_manifest
        from usersim.reporting.eval_manifest import EVAL_STORE_MANIFEST_FILENAME

        traj_root = tmp_path / "trajectories"
        run_id = "1700000001"
        write_partitioned_dataset(
            pd.DataFrame(
                [
                    {
                        "trajectory_id": f"t-{i}",
                        "locale": "en_US",
                        "probe_family": "identity_disclosure",
                        "conversation_messages": "[]",
                    }
                    for i in range(4)
                ]
            ),
            run_subroot(traj_root, run_id),
        )
        # Disjoint sampled seeds (rows t-2 and t-3 only, NOT head(2)!).
        seed0 = tmp_path / "seed0.parquet"
        seed1 = tmp_path / "seed1.parquet"
        pd.DataFrame([{"trajectory_id": "t-2", "locale": "en_US", "probe_family": "identity_disclosure"}]).to_parquet(
            seed0, index=False
        )
        pd.DataFrame([{"trajectory_id": "t-3", "locale": "en_US", "probe_family": "identity_disclosure"}]).to_parquet(
            seed1, index=False
        )
        cell = json.dumps(
            {
                "envelope": {},
                "axes": {"helpfulness": {"evaluator_model": {"score": 5, "reasoning": "ok"}}},
                "scorers": {},
                "skipped": False,
            }
        )
        e0 = _make_fake_managed_run(tmp_path / "ws" / "runs" / "run-e0", [{"assistant_eval": cell}])
        e1 = _make_fake_managed_run(tmp_path / "ws" / "runs" / "run-e1", [{"assistant_eval": cell}])
        eval_out = tmp_path / "evaluations"
        handle = JobHandle(
            backend="slurm",
            job_id="run-e0,run-e1",
            detail={
                "runs": [
                    {"run_id": "run-e0", "num_records": 1, "seed_path": str(seed0), "run_dir": str(e0)},
                    {"run_id": "run-e1", "num_records": 1, "seed_path": str(seed1), "run_dir": str(e1)},
                ]
            },
        )
        batch_file = write_slurm_batch_manifest(
            handle,
            out=eval_out,
            kind="eval",
            metadata={"run_id": run_id, "sample_pass": {"mode": "per_locale", "n": 2, "n_total": 4}},
        )
        rc = cli.main(
            [
                "eval",
                "--run",
                run_id,
                "--trajectories",
                str(traj_root),
                "--models",
                str(_DEFAULT_MODELS),
                "--import-slurm",
                str(batch_file),
                "--out",
                str(eval_out),
            ]
        )
        assert rc == 0
        eval_df = read_partitioned_dataset(eval_out, run=run_id)
        assert sorted(eval_df["trajectory_id"].tolist()) == ["t-2", "t-3"]
        manifest = json.loads((run_subroot(eval_out, run_id) / EVAL_STORE_MANIFEST_FILENAME).read_text())
        assert manifest["passes"][-1]["mode"] == "per_locale"
        assert manifest["passes"][-1]["n"] == 2

    def test_simulate_inputs_export_builder_without_out(self, tmp_path: Path) -> None:
        models = load_models_config(_DEFAULT_MODELS)
        cfg = simulator_config(locale="en_US", models=models, max_turns=2, probes=["identity_disclosure"])
        inputs_file = tmp_path / "rows.jsonl"
        row = {
            "trajectory_id": "stored-export-1",
            "persona": {"first_name": "Ada", "last_name": "Lovelace"},
            "probe_type": "identity_disclosure",
            "theme": "__not_used__",
            "locale": "en_US",
            "usersim_config": cfg.model_dump(mode="json"),
        }
        inputs_file.write_text(json.dumps(row) + "\n", encoding="utf-8")
        out_yaml = tmp_path / "exported" / "inputs_builder.yaml"

        rc = cli.main(
            [
                "simulate",
                "--inputs",
                str(inputs_file),
                "--models",
                str(_DEFAULT_MODELS),
                "--export-builder",
                str(out_yaml),
            ]
        )
        assert rc == 0
        assert out_yaml.is_file()
        assert out_yaml.with_name("inputs_builder_seed.parquet").is_file()
        reloaded = dd.DataDesignerConfigBuilder.from_config(out_yaml)
        assert [m.alias for m in reloaded.model_configs] == [
            "user_model",
            "assistant_model",
            "judge_model",
            "summary_model",
        ]

    def test_slurm_dry_run_leaves_output_directory_untouched(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        models = load_models_config(_DEFAULT_MODELS)
        cfg = simulator_config(locale="en_US", models=models, max_turns=2, probes=["identity_disclosure"])
        inputs_file = tmp_path / "rows.jsonl"
        inputs_file.write_text(
            json.dumps(
                {
                    "trajectory_id": "dry-1",
                    "persona": {"first_name": "Ada", "last_name": "Lovelace"},
                    "probe_type": "identity_disclosure",
                    "theme": "__not_used__",
                    "locale": "en_US",
                    "usersim_config": cfg.model_dump(mode="json"),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        traj_root = tmp_path / "trajectories"
        run_id = "1700000002"
        write_partitioned_dataset(
            pd.DataFrame(
                [
                    {
                        "trajectory_id": "dry-eval-1",
                        "locale": "en_US",
                        "probe_family": "identity_disclosure",
                        "conversation_messages": "[]",
                    }
                ]
            ),
            run_subroot(traj_root, run_id),
        )

        class _DryStub:
            name = "slurm"

            def submit(self, spec, *, credentials=None):
                for item in spec.params["slurm_jobs"]:
                    assert Path(item["seed_path"]).is_file()
                return JobHandle(
                    backend="slurm",
                    job_id="run-dry",
                    detail={
                        "dry_run": True,
                        "runs": [{"run_id": "run-dry", "num_records": 1, "plan_sha256": "a" * 64}],
                    },
                )

            def poll(self, handle):
                return JobStatus(state="succeeded", exit_code=0, message="dry")

            def fetch(self, handle, dest):
                return dest

        monkeypatch.setattr("usersim.engine.core.backends.get_backend", lambda name: _DryStub())
        slurm_cfg = tmp_path / "slurm.yaml"
        slurm_cfg.write_text("deployments: []\n", encoding="utf-8")

        inputs_out = tmp_path / "inputs_dry_out"
        rc_inp = cli.main(
            [
                "simulate",
                "--inputs",
                str(inputs_file),
                "--models",
                str(_DEFAULT_MODELS),
                "--backend",
                "slurm",
                "--slurm-config",
                str(slurm_cfg),
                "--out",
                str(inputs_out),
                "--dry-run",
            ]
        )
        assert rc_inp == 0
        assert not inputs_out.exists()

        eval_out = tmp_path / "eval_dry_out"
        rc_eval = cli.main(
            [
                "eval",
                "--run",
                run_id,
                "--trajectories",
                str(traj_root),
                "--models",
                str(_DEFAULT_MODELS),
                "--backend",
                "slurm",
                "--slurm-config",
                str(slurm_cfg),
                "--out",
                str(eval_out),
                "--dry-run",
            ]
        )
        assert rc_eval == 0
        assert not eval_out.exists()

    def test_fanout_slices_read_only_seed_into_out_dir(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from usersim.engine.core import slurm as slurm_mod

        ro_dir = tmp_path / "readonly_src"
        ro_dir.mkdir()
        seed_parquet = ro_dir / "traj.parquet"
        pd.DataFrame(
            [{"trajectory_id": f"r-{i}", "locale": "en_US", "probe_family": "identity_disclosure"} for i in range(4)]
        ).to_parquet(seed_parquet, index=False)
        ro_dir.chmod(0o555)
        out_dir = tmp_path / "writable_out"
        cfg_path = tmp_path / "slurm.yaml"
        cfg_path.write_text("name: ro-seed\narray_tasks:\n  count: 2\ndeployments: []\n", encoding="utf-8")

        class _FakeSlurmConfig:
            @classmethod
            def model_validate(cls, raw):
                return raw

        class _FakeService:
            def __init__(self) -> None:
                self._n = 0

            def execute(self, config, *, source_root, dry_run):
                self._n += 1
                return SimpleNamespace(
                    run_id=f"run-ro-{self._n}",
                    job_id=7000 + self._n,
                    state="submitted",
                    plan_sha256="e" * 64,
                    shard_count=1,
                    batch_script=None,
                )

        monkeypatch.setattr(
            slurm_mod,
            "_require_slurm_modules",
            lambda: (
                _FakeSlurmConfig,
                lambda **_: SimpleNamespace(profile=SimpleNamespace(workspace_root=str(tmp_path / "ws"))),
                lambda **_: _FakeService(),
                RuntimeError,
            ),
        )
        monkeypatch.setattr(slurm_mod, "_supports_native_plugin_sharding", lambda: False)
        monkeypatch.setattr(
            "data_designer.config.default_model_settings.get_default_providers",
            lambda: [SimpleNamespace(name="nvidia")],
        )
        try:
            handle = SlurmBackend().submit(
                JobSpec(
                    name="eval",
                    params={
                        "out": str(out_dir),
                        "slurm_config": str(cfg_path),
                        "slurm_jobs": [
                            {
                                "num_records": 4,
                                "seed_path": str(seed_parquet),
                                "builder": {
                                    "data_designer": {
                                        "model_configs": [
                                            {"alias": "evaluator_model", "model": "m", "provider": "nvidia"}
                                        ],
                                        "seed_config": {"sampling_strategy": "ordered"},
                                        "columns": [{"name": "assistant_eval", "column_type": "trajectory-evaluator"}],
                                    }
                                },
                            }
                        ],
                    },
                )
            )
            for run in handle.detail["runs"]:
                assert Path(run["seed_path"]).is_relative_to(out_dir / ".slurm_seeds")
        finally:
            ro_dir.chmod(0o755)

    def test_multi_locale_inputs_honor_row_locale_and_combine_into_one_interleaved_slurm_job(
        self, tmp_path: Path
    ) -> None:
        from usersim.cli._inputs import prepare_episode_inputs
        from usersim.cli._slurm import build_inputs_slurm_jobs
        from usersim.engine.core.episode_input import EPISODE_INPUT_COLUMN, construct_episode_preamble

        models = load_models_config(_DEFAULT_MODELS)
        cfg_en = simulator_config(locale="en_US", models=models, max_turns=2, probes=["identity_disclosure"])
        cfg_ja = simulator_config(locale="ja_JP", models=models, max_turns=2, probes=["identity_disclosure"])
        rows = [
            {
                "trajectory_id": f"{loc}-{i}",
                "persona": {"first_name": "Ada", "last_name": f"User{i}"},
                "probe_type": "identity_disclosure",
                "theme": "__not_used__",
                "locale": loc,
                "usersim_config": cfg.model_dump(mode="json"),
            }
            for loc, cfg in (("en_US", cfg_en), ("ja_JP", cfg_ja))
            for i in range(2)
        ]

        # Per-row locale overrides config.locale when present on stored rows.
        preamble = construct_episode_preamble(rows[2], config=cfg_en, models={})
        assert preamble.locale == "ja_JP"

        inputs = prepare_episode_inputs(rows)
        by_locale = {
            loc: {r["trajectory_id"]: (r, r["trajectory_id"]) for r in rows if r["locale"] == loc}
            for loc in ("en_US", "ja_JP")
        }
        jobs = build_inputs_slurm_jobs(by_locale=by_locale, inputs=inputs, models=models, out=tmp_path)
        assert len(jobs) == 1
        assert jobs[0]["num_records"] == 4
        assert jobs[0]["locale"] is None
        seed_df = pd.read_parquet(jobs[0]["seed_path"])
        locales_in_order = [json.loads(raw)["locale"] for raw in seed_df[EPISODE_INPUT_COLUMN]]
        assert locales_in_order == ["en_US", "ja_JP", "en_US", "ja_JP"]

    def test_materialize_inputs_deduplicates_shared_persona_dataset_reads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, synthetic_persona_dataset: Path
    ) -> None:
        from usersim.cli import _pipeline

        # Use an isolated managed-assets root so the session-scoped synthetic_persona_dataset
        # (which intentionally holds only en_US.parquet) is never mutated across tests.
        local_assets = tmp_path / "managed_assets"
        (local_assets / "datasets").mkdir(parents=True)
        (local_assets / "datasets" / "en_IN.parquet").write_bytes(
            (synthetic_persona_dataset / "datasets" / "en_US.parquet").read_bytes()
        )
        monkeypatch.setattr("data_designer.interface.data_designer.MANAGED_ASSETS_PATH", local_assets)

        sample_calls: list[tuple[str, int]] = []
        real_sample = _pipeline._sample_persona_rows

        def _counting_sample(**kwargs):
            sample_calls.append((kwargs["persona_locale"], kwargs["num_rows"]))
            return real_sample(**kwargs)

        monkeypatch.setattr(_pipeline, "_sample_persona_rows", _counting_sample)
        out_file = tmp_path / "india_inputs.jsonl"
        rc = cli.main(
            [
                "simulate",
                "--locale",
                "en_IN",
                "--locale",
                "ta_Taml_IN",
                "--locale",
                "bn_Beng_IN",
                "--num-rows",
                "1",
                "--max-turns",
                "2",
                "--probe-mix",
                "identity_disclosure=1.0",
                "--models",
                str(_DEFAULT_MODELS),
                "--materialize-inputs",
                "--out",
                str(out_file),
            ]
        )
        assert rc == 0
        # All 3 locales share en_IN.parquet -> sampled in ONE read of 3 rows!
        assert sample_calls == [("en_IN", 3)]
        loaded = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
        assert [row["locale"] for row in loaded] == ["en_IN", "ta_Taml_IN", "bn_Beng_IN"]

    def test_collocated_slurm_suppresses_hosted_api_key_warning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """All-collocated Slurm runs emit no hosted API-key warning; mixed runs still warn."""
        from usersim.cli._slurm import local_deployment_aliases
        from usersim.engine.models_file import warn_if_missing_api_key

        models_path = tmp_path / "models.toml"
        models_path.write_text(
            "models = [\n"
            '  { alias = "user_model", model = "google/gemma-4-31b-it", provider = "nvidia" },\n'
            '  { alias = "assistant_model", model = "nvidia/nemotron-3.5-lightning-30b-a3b", provider = "nvidia" },\n'
            '  { alias = "judge_model", model = "google/gemma-4-31b-it", provider = "nvidia" },\n'
            '  { alias = "evaluator_model", model = "google/gemma-4-31b-it", provider = "nvidia" },\n'
            "]\n",
            encoding="utf-8",
        )
        collocated_cfg = tmp_path / "slurm_collocated.yaml"
        collocated_cfg.write_text(
            "deployments:\n"
            "  - model_alias: assistant_model\n"
            "  - model_alias: user_model\n"
            "  - model_alias: judge_model\n",
            encoding="utf-8",
        )
        mixed_cfg = tmp_path / "slurm_mixed.yaml"
        mixed_cfg.write_text("deployments:\n  - model_alias: assistant_model\n", encoding="utf-8")

        class _DryStub:
            name = "slurm"

            def submit(self, spec, *, credentials=None):
                return JobHandle(
                    backend="slurm",
                    job_id="run-dry",
                    detail={
                        "dry_run": True,
                        "runs": [{"run_id": "run-dry", "num_records": 1, "plan_sha256": "a" * 64}],
                    },
                )

            def poll(self, handle):
                return JobStatus(state="succeeded", exit_code=0, message="dry")

            def fetch(self, handle, dest):
                return dest

        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
        monkeypatch.setattr("usersim.engine.core.backends.get_backend", lambda name: _DryStub())

        models = load_models_config(models_path)
        sim_aliases = ("assistant_model", "user_model", "judge_model")
        assert local_deployment_aliases(collocated_cfg) == set(sim_aliases)
        assert warn_if_missing_api_key(models, include_aliases=sim_aliases, exclude_aliases=sim_aliases) is None

        # CLI wiring: all-collocated Slurm dry-run logs no missing-key warning even with evaluator_model in models.toml.
        with caplog.at_level(logging.WARNING, logger="usersim.cli.simulate"):
            rc = cli.main(
                [
                    "simulate",
                    "--locale",
                    "en_US",
                    "--num-rows",
                    "1",
                    "--probe-mix",
                    "identity_disclosure=1.0",
                    "--models",
                    str(models_path),
                    "--backend",
                    "slurm",
                    "--slurm-config",
                    str(collocated_cfg),
                    "--out",
                    str(tmp_path / "out_colloc"),
                    "--dry-run",
                ]
            )
        assert rc == 0
        assert not any("Missing API key" in rec.message for rec in caplog.records)

        # CLI wiring: mixed local + hosted still warns because user_model and judge_model remain hosted.
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="usersim.cli.simulate"):
            rc = cli.main(
                [
                    "simulate",
                    "--locale",
                    "en_US",
                    "--num-rows",
                    "1",
                    "--probe-mix",
                    "identity_disclosure=1.0",
                    "--models",
                    str(models_path),
                    "--backend",
                    "slurm",
                    "--slurm-config",
                    str(mixed_cfg),
                    "--out",
                    str(tmp_path / "out_mixed"),
                    "--dry-run",
                ]
            )
        assert rc == 0
        assert any("NVIDIA_API_KEY" in rec.message for rec in caplog.records)

    def test_slurm_config_implies_slurm_backend_and_rejects_local_conflict(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Passing --slurm-config selects the slurm backend automatically and rejects --backend local."""
        submitted: list[str] = []

        class _DryStub:
            name = "slurm"

            def submit(self, spec, *, credentials=None):
                submitted.append(spec.name)
                return JobHandle(
                    backend="slurm",
                    job_id="run-implied",
                    detail={
                        "dry_run": True,
                        "runs": [{"run_id": "run-implied", "num_records": 1, "plan_sha256": "a" * 64}],
                    },
                )

            def poll(self, handle):
                return JobStatus(state="succeeded", exit_code=0, message="dry")

            def fetch(self, handle, dest):
                return dest

        monkeypatch.setattr("usersim.engine.core.backends.get_backend", lambda name: _DryStub())
        slurm_cfg = tmp_path / "slurm.yaml"
        slurm_cfg.write_text("deployments: []\n", encoding="utf-8")

        # simulate: omitting --backend routes to slurm when --slurm-config is given.
        rc_sim = cli.main(
            [
                "simulate",
                "--locale",
                "en_US",
                "--num-rows",
                "1",
                "--probe-mix",
                "identity_disclosure=1.0",
                "--models",
                str(_DEFAULT_MODELS),
                "--slurm-config",
                str(slurm_cfg),
                "--out",
                str(tmp_path / "sim_out"),
                "--dry-run",
            ]
        )
        assert rc_sim == 0
        assert submitted == ["simulate"]

        # eval: omitting --backend routes to slurm when --slurm-config is given.
        traj_root = tmp_path / "traj"
        run_id = "1700000009"
        write_partitioned_dataset(
            pd.DataFrame(
                [
                    {
                        "trajectory_id": "t-1",
                        "locale": "en_US",
                        "probe_family": "identity_disclosure",
                        "conversation_messages": "[]",
                    }
                ]
            ),
            run_subroot(traj_root, run_id),
        )
        rc_eval = cli.main(
            [
                "eval",
                "--run",
                run_id,
                "--trajectories",
                str(traj_root),
                "--models",
                str(_DEFAULT_MODELS),
                "--slurm-config",
                str(slurm_cfg),
                "--out",
                str(tmp_path / "eval_out"),
                "--dry-run",
            ]
        )
        assert rc_eval == 0
        assert submitted == ["simulate", "eval"]

        # Explicit conflict: --backend local + --slurm-config fails closed.
        with pytest.raises(SystemExit, match="--slurm-config cannot be combined with --backend 'local'"):
            cli.main(
                [
                    "simulate",
                    "--locale",
                    "en_US",
                    "--num-rows",
                    "1",
                    "--probe-mix",
                    "identity_disclosure=1.0",
                    "--models",
                    str(_DEFAULT_MODELS),
                    "--backend",
                    "local",
                    "--slurm-config",
                    str(slurm_cfg),
                    "--out",
                    str(tmp_path / "conflict_out"),
                    "--dry-run",
                ]
            )

    def test_slurm_service_error_without_message_attr_surfaces_error_and_cancel_commands(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """SlurmBackend formats Data Designer SlurmServiceError (which exposes str(exc), not .message)."""
        from usersim.engine.core.slurm import SlurmBackend

        class _RealShapedSlurmServiceError(Exception):
            def __init__(self, code_value: str, text: str) -> None:
                super().__init__(text)
                self.code = SimpleNamespace(value=code_value)

        err = _RealShapedSlurmServiceError("unavailable", "sbatch failed: QOSMaxSubmitJobPerUserLimit")
        assert not hasattr(err, "message")

        with pytest.raises(ConfigError) as exc_info:
            SlurmBackend._raise_with_partial_context(
                err,
                [{"run_id": "run-aaa", "job_id": 101}, {"run_id": "run-bbb", "job_id": 102}],
                profile_file=None,
                cluster="primary",
            )
        text = str(exc_info.value)
        assert "Data Designer Slurm execution failed (unavailable): sbatch failed: QOSMaxSubmitJobPerUserLimit" in text
        assert "data-designer slurm cancel run-aaa --cluster primary" in text
        assert "data-designer slurm cancel run-bbb --cluster primary" in text

        # poll() also handles SlurmServiceError without .message cleanly.
        class _FailingStatusService:
            def status(self, run_id: str) -> object:
                raise _RealShapedSlurmServiceError("not_found", f"unknown run {run_id}")

        monkeypatch.setattr(
            "usersim.engine.core.slurm._require_slurm_modules",
            lambda: (None, None, lambda **kw: _FailingStatusService(), _RealShapedSlurmServiceError),
        )
        handle = JobHandle(
            backend="slurm",
            job_id="run-missing",
            detail={"runs": [{"run_id": "run-missing"}]},
        )
        status = SlurmBackend().poll(handle)
        assert status.state == "failed"
        assert status.exit_code == 1
        assert "run-missing: unknown run run-missing" in status.message
