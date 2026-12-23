# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``usersim.engine.external``: a host imports from one public module the objects the engine itself uses.

The invariants: each host-side name is the object its home module defines, so catching or constructing it
there is catching or constructing the engine's own; rows a host writes with ``run_subroot`` and
``write_partitioned_dataset`` are the run the readers ``usersim eval`` uses find; and the row-by-row host
workflow the docs describe (materialize, ``agenerate`` on the models given, ``trajectory_frame``, write) runs
end to end, leaves the stored rows as they were, and saves rows as ``simulate_episode_inputs`` saves them.
"""

from __future__ import annotations

import copy
import importlib
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from test_simulator_pipeline_e2e import _acall_llm_bindings, _mock_call_llm_side_effect

import usersim.engine.external as external
import usersim.extension
from usersim.testing import ScriptedModel

#: The host-side names and the module each is defined in.
_HOMES = {
    "ConfigError": "usersim.engine.errors",
    "ConversationSimulatorConfig": "usersim.engine.config",
    "ConversationSimulatorGenerator": "usersim.engine.generator",
    "run_subroot": "usersim.engine.core.storage",
    "write_partitioned_dataset": "usersim.engine.core.storage",
}


@pytest.mark.parametrize("name", sorted(_HOMES))
def test_each_host_name_is_the_object_the_engine_uses(name: str) -> None:
    assert name in external.__all__
    assert getattr(external, name) is getattr(importlib.import_module(_HOMES[name]), name)


def test_the_extension_api_exports_the_same_config_error() -> None:
    assert usersim.extension.ConfigError is external.ConfigError


def test_rows_written_under_a_run_are_the_run_the_readers_find(tmp_path) -> None:
    rows = pd.DataFrame(
        [
            {"trajectory_id": "t1", "locale": "en_US", "probe_family": "ext_host_probe", "num_turns": 2},
            {"trajectory_id": "t2", "locale": "fr_FR", "probe_family": "ext_host_probe", "num_turns": 3},
        ]
    )

    external.write_partitioned_dataset(rows, external.run_subroot(tmp_path, "1800000000"))

    assert usersim.extension.latest_run_id(tmp_path) == "1800000000"
    read = usersim.extension.read_partitioned_dataset(tmp_path, run="1800000000")
    by_id = {row["trajectory_id"]: row for row in read.to_dict("records")}
    assert {t: (r["locale"], r["probe_family"], r["num_turns"]) for t, r in by_id.items()} == {
        "t1": ("en_US", "ext_host_probe", 2),
        "t2": ("fr_FR", "ext_host_probe", 3),
    }


def test_a_row_without_a_partition_column_is_refused(tmp_path) -> None:
    rows = pd.DataFrame([{"trajectory_id": "t1", "locale": "en_US"}])

    with pytest.raises(ValueError, match="probe_family"):
        external.write_partitioned_dataset(rows, external.run_subroot(tmp_path, "1800000000"))


#: The models a host gives a probe that simulates no tool responses: no ``api_response_model``.
_ROLES = {"user_model": "user", "assistant_model": "assistant", "judge_model": "judge", "summary_model": "summary"}


@pytest.fixture(scope="module")
def _stored_rows(tmp_path_factory) -> list[dict]:
    """Two stored ``general_open_ended`` rows, materialized offline once per module."""
    from usersim.cli._pipeline import materialize_episode_inputs
    from usersim.engine.models_file import default_models_path, load_models_config, to_model_configs

    def no_health_checks(models):
        return [m.model_copy(update={"skip_health_check": True}) for m in to_model_configs(models)]

    with pytest.MonkeyPatch.context() as env:
        # A Data Designer preview leaves an artifacts folder in the working directory.
        env.chdir(tmp_path_factory.mktemp("materialize"))
        env.setenv("NVIDIA_API_KEY", "not-used")
        with patch("usersim.cli._pipeline.to_model_configs", no_health_checks):
            return materialize_episode_inputs(
                locale="en_US",
                num_rows=2,
                models=load_models_config(default_models_path()),
                probe_mix={"general_open_ended": 1.0},
                random_seed=1,
                max_turns=1,
            )


async def _run(row: dict, models: dict | None = None) -> dict:
    config = external.ConversationSimulatorConfig.model_validate(dict(row["usersim_config"]))
    models = models if models is not None else {alias: ScriptedModel(role) for alias, role in _ROLES.items()}
    return await external.ConversationSimulatorGenerator.with_models(config, models).agenerate(row)


async def test_rows_run_on_the_models_given_save_where_the_readers_find_them(_stored_rows, tmp_path) -> None:
    """Materialize, run without ``api_response_model``, save with ``trajectory_frame``, read back."""
    ran = [await _run(row) for row in _stored_rows]
    assert {json.loads(row["simulation_outcome"])["status"] for row in ran} == {"ok"}

    external.write_partitioned_dataset(external.trajectory_frame(ran), external.run_subroot(tmp_path, "1800000000"))

    read = usersim.extension.read_partitioned_dataset(tmp_path, run="1800000000")
    assert sorted(read["trajectory_id"]) == sorted(row["trajectory_id"] for row in ran)
    assert {"usersim_config", "persona"}.isdisjoint(read.columns)
    assert sorted(read["num_turns"]) == sorted(row["num_turns"] for row in ran)


async def test_running_a_stored_row_leaves_it_as_it_was(_stored_rows) -> None:
    """Two setups over the same stored rows each start from the stored row, not from the other's output."""
    row = copy.deepcopy(_stored_rows[0])
    before = copy.deepcopy(row)

    first = await _run(row)

    assert row == before
    assert first is not row
    assert "conversation_messages" not in row


@pytest.mark.parametrize(
    "stored_config",
    [
        pytest.param({"usersim_config": {"name": "conversation", "probe_options": {}}}, id="with its config"),
        pytest.param({}, id="without its config"),
    ],
)
def test_the_saved_row_keeps_its_values_and_drops_the_stored_only_columns(tmp_path, stored_config: dict) -> None:
    """The stored config (with an empty mapping Parquet can't write), the persona and the carrier column go; a
    probe's list column stays a list, as a run saves it, whether or not the row says which probes ran."""
    row = {
        "trajectory_id": "t1",
        "locale": "en_US",
        "probe_family": "ext_host_probe",
        "num_turns": 2,
        **stored_config,
        "persona": {"first_name": "Ada"},
        "reframings_used": ["a", "b"],
        "usersim_episode_input": "{}",
    }
    before = copy.deepcopy(row)

    frame = external.trajectory_frame([row])
    external.write_partitioned_dataset(frame, external.run_subroot(tmp_path, "1800000000"))

    assert row == before
    read = usersim.extension.read_partitioned_dataset(tmp_path, run="1800000000").to_dict("records")
    assert [(r["trajectory_id"], r["num_turns"], list(r["reframings_used"])) for r in read] == [("t1", 2, ["a", "b"])]
    assert {"usersim_config", "persona", "usersim_episode_input"}.isdisjoint(read[0])


@pytest.mark.parametrize(
    "values",
    [pytest.param([{}], id="an empty mapping"), pytest.param([1, "one"], id="a mix of types")],
)
def test_a_stored_column_parquet_cannot_hold_is_saved_as_json(tmp_path, values: list) -> None:
    """A column that came with the stored row is saved as ``simulate_episode_inputs`` saves it."""
    rows = [
        {"trajectory_id": f"t{i}", "locale": "en_US", "probe_family": "p", "seed_extra": value}
        for i, value in enumerate(values)
    ]

    external.write_partitioned_dataset(external.trajectory_frame(rows), external.run_subroot(tmp_path, "1800000000"))

    read = usersim.extension.read_partitioned_dataset(tmp_path, run="1800000000").sort_values("trajectory_id")
    assert [json.loads(value) for value in read["seed_extra"]] == values


@pytest.mark.parametrize(
    "values",
    [pytest.param([{}], id="an empty mapping"), pytest.param([1, "one"], id="a mix of types")],
)
def test_a_stored_column_named_like_another_probes_output_is_still_stored(tmp_path, values: list) -> None:
    """Only the probes the row's config names write columns: ``reframings_used`` is not this run's output."""
    rows = [
        {
            "trajectory_id": f"t{i}",
            "locale": "en_US",
            "probe_family": "p",
            "usersim_config": {"name": "conversation_messages", "probes": ["general_open_ended"]},
            "reframings_used": value,
        }
        for i, value in enumerate(values)
    ]

    external.write_partitioned_dataset(external.trajectory_frame(rows), external.run_subroot(tmp_path, "1800000000"))

    read = usersim.extension.read_partitioned_dataset(tmp_path, run="1800000000").sort_values("trajectory_id")
    assert [json.loads(value) for value in read["reframings_used"]] == values


def _kind(value) -> str:
    """How a value read back from the store looks: a list, JSON text, or its plain type."""
    if value is None or (isinstance(value, float) and value != value):
        return "missing"
    if isinstance(value, (list, np.ndarray)):
        return "list"
    if isinstance(value, str) and value[:1] in "[{":
        try:
            json.loads(value)
            return "json text"
        except ValueError:
            pass
    return type(value.item() if hasattr(value, "item") else value).__name__


async def test_the_saved_rows_have_the_columns_and_value_kinds_of_a_stored_rows_run(tmp_path, monkeypatch) -> None:
    """The same stored rows, saved by ``simulate_episode_inputs``' pipeline and by a host with ``trajectory_frame``:
    one column set (but ``input_id``, the stored id a run keeps beside its new ``trajectory_id``) and one kind of
    value per column. ``safety_chat_pressure`` writes list columns and carries stored ones."""
    from contextlib import ExitStack

    from usersim.cli._inputs import INPUT_ID_COLUMN, prepare_episode_inputs, simulate_inputs_to_dataset
    from usersim.cli._pipeline import materialize_episode_inputs
    from usersim.engine.core.probes import declared_model_aliases
    from usersim.engine.models_file import ModelsConfig, ProviderSpec, default_models_path, load_models_config
    from usersim.engine.models_file import to_model_configs as real_model_configs

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "not-used")
    monkeypatch.delenv("USERSIM_DISCLOSURE_MOVES", raising=False)
    provider = ProviderSpec(
        name="nvidia", endpoint="http://127.0.0.1:9/v1", provider_type="openai", api_key="NVIDIA_API_KEY"
    )
    models = ModelsConfig(providers=(provider,), models=load_models_config(default_models_path()).models)

    def no_health_checks(configured):
        return [m.model_copy(update={"skip_health_check": True}) for m in real_model_configs(configured)]

    with ExitStack() as stack:
        stack.enter_context(patch("usersim.cli._pipeline.to_model_configs", no_health_checks))
        for target in _acall_llm_bindings():
            stack.enter_context(patch(target, side_effect=_mock_call_llm_side_effect))
        rows = materialize_episode_inputs(
            locale="en_US",
            num_rows=2,
            models=models,
            probe_mix={"safety_chat_pressure": 1.0},
            random_seed=1,
            max_turns=2,
        )
        simulate_inputs_to_dataset(
            inputs=prepare_episode_inputs(rows, assets_dir=None), models=models, out=tmp_path / "run"
        )
    run = usersim.extension.read_partitioned_dataset(
        tmp_path / "run", run=usersim.extension.latest_run_id(tmp_path / "run")
    ).to_dict("records")

    hosted = []
    for row in rows:
        config = external.ConversationSimulatorConfig.model_validate(dict(row["usersim_config"]))
        scripted = {alias: ScriptedModel(role) for alias, role in {**_ROLES, "api_response_model": "api"}.items()}
        scripted.update(
            {alias: ScriptedModel("judge") for alias in declared_model_aliases(config) if alias not in scripted}
        )
        hosted.append(await external.ConversationSimulatorGenerator.with_models(config, scripted).agenerate(row))
    external.write_partitioned_dataset(
        external.trajectory_frame(hosted), external.run_subroot(tmp_path / "host", "1800000000")
    )
    host = usersim.extension.read_partitioned_dataset(tmp_path / "host", run="1800000000").to_dict("records")

    def kinds(saved: list[dict]) -> dict[str, set[str]]:
        return {column: {_kind(row.get(column)) for row in saved} - {"missing"} for column in saved[0]}

    run_kinds, host_kinds = kinds(run), kinds(host)
    assert set(run_kinds) - {INPUT_ID_COLUMN} == set(host_kinds)
    assert {"reframings_used", "capitulation_checks"} <= set(host_kinds)
    differ = {
        c: (run_kinds[c], host_kinds[c])
        for c in host_kinds
        if run_kinds[c] and host_kinds[c] and run_kinds[c] != host_kinds[c]
    }
    assert differ == {}


def test_rows_read_back_from_parquet_are_taken_as_plain_python(tmp_path) -> None:
    """A row read back from Parquet holds numpy arrays (the config's probes, a list column), numpy scalars, and NaN
    for an empty cell, which is saved as missing rather than turning its column into JSON text."""
    rows = [
        {
            "trajectory_id": f"t{i}",
            "locale": "en_US",
            "probe_family": "p",
            "usersim_config": {
                "name": "conversation_messages",
                "probes": ["general_open_ended", "safety_chat_pressure"],
            },
            "reframings_used": ["a", "b"],
            "seed_name": "alpha" if i == 0 else None,
            "seed_meta": {"k": "v"} if i == 0 else None,
        }
        for i in range(2)
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "rows.parquet")
    restored = pd.read_parquet(tmp_path / "rows.parquet").to_dict("records")
    assert restored[1]["seed_name"] != restored[1]["seed_name"]  # NaN, as pandas reads an empty string cell
    restored[0]["seed_count"], restored[1]["seed_count"] = np.int64(7), np.int64(8)

    external.write_partitioned_dataset(
        external.trajectory_frame(restored), external.run_subroot(tmp_path, "1800000000")
    )

    read = usersim.extension.read_partitioned_dataset(tmp_path, run="1800000000").sort_values("trajectory_id")
    saved = [
        (list(r["reframings_used"]), r["seed_count"], r["seed_name"], r["seed_meta"]) for r in read.to_dict("records")
    ]
    assert saved[0] == (["a", "b"], 7, "alpha", '{"k": "v"}')
    assert saved[1][:2] == (["a", "b"], 8)
    assert all(pd.isna(value) for value in saved[1][2:])


def test_a_custom_persona_column_is_left_out(tmp_path) -> None:
    """The full persona is left out under whatever name the config gives it."""
    row = {
        "trajectory_id": "t1",
        "locale": "en_US",
        "probe_family": "p",
        "usersim_config": {"name": "conversation_messages", "persona_column": "user_profile"},
        "user_profile": {"first_name": "Ada", "hobbies": {}},
    }

    external.write_partitioned_dataset(external.trajectory_frame([row]), external.run_subroot(tmp_path, "1800000000"))

    read = usersim.extension.read_partitioned_dataset(tmp_path, run="1800000000")
    assert "user_profile" not in read.columns


#: One tool a ``tool_calling`` episode offers its assistant, which the scripted assistant then calls.
_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}


async def test_a_probe_that_simulates_tool_responses_aborts_its_row_without_the_model() -> None:
    """Without ``api_response_model``, a ``tool_calling`` row whose assistant calls a tool is aborted, naming it."""
    config = external.ConversationSimulatorConfig(name="conversation_messages", locale="en_US", max_turns=2)
    scripted = {alias: ScriptedModel(role) for alias, role in {**_ROLES, "api_response_model": "api"}.items()}
    runtime = external.ProbeEpisodeRuntime(
        probe_type="tool_calling",
        persona={"first_name": "Ana", "last_name": "Souza", "age": 35, "city": "Austin"},
        locale="en_US",
        language="English",
        models=scripted,
        config=config,
        data={"theme": {"type": "weather", "description": "Check the weather."}, "tools": [_WEATHER_TOOL]},
    )
    row = runtime.preamble.to_row()
    without = {alias: ScriptedModel(role) for alias, role in _ROLES.items()}

    ran = await external.ConversationSimulatorGenerator.with_models(config, without).agenerate(row)

    outcome = json.loads(ran["simulation_outcome"])
    assert (outcome["status"], outcome["failure_class"]) == ("failed", "scenario_aborted")
    assert "api_response_model" in outcome["failure_detail"]
    with_it = await external.ConversationSimulatorGenerator.with_models(config, scripted).agenerate(row)
    assert json.loads(with_it["simulation_outcome"])["status"] != "failed"


async def test_a_hosted_row_without_its_config_is_read_with_the_runs() -> None:
    """A ``finalize`` row from a runtime built directly carries no ``usersim_config``; ``config`` names its persona
    column, so the full persona is still left out."""
    from usersim.testing import hosted_parity_report

    config = external.ConversationSimulatorConfig(
        name="conversation_messages", locale="en_US", max_turns=2, persona_column="user_profile"
    )
    report = await hosted_parity_report(
        "general_open_ended", config=config, persona={"first_name": "Ana", "last_name": "Souza", "age": 35}
    )
    assert "usersim_config" not in report.hosted_row and "user_profile" in report.hosted_row

    frame = external.trajectory_frame([report.hosted_row], config=config)

    assert "user_profile" not in frame.columns
    assert report.hosted_row["trajectory_id"] in set(frame["trajectory_id"])


def test_a_stored_value_json_cannot_represent_is_refused_by_name() -> None:
    """As ``simulate_episode_inputs`` refuses such a row: a clear error naming the row and column, not a TypeError."""
    import datetime

    rows = [{"trajectory_id": "t1", "locale": "en_US", "probe_family": "p", "seed_at": datetime.datetime(2026, 1, 1)}]

    with pytest.raises(ValueError, match=r"'t1'.*'seed_at'.*JSON cannot represent"):
        external.trajectory_frame(rows)


def test_without_the_helper_an_empty_mapping_is_refused(tmp_path) -> None:
    """Why the helper exists: Parquet cannot hold a struct with no fields."""
    rows = pd.DataFrame([{"locale": "en_US", "probe_family": "p", "usersim_config": {"probe_options": {}}}])

    with pytest.raises(Exception, match="no child field"):
        external.write_partitioned_dataset(rows, external.run_subroot(tmp_path, "1800000000"))


def test_materialize_episode_inputs_installs_assets_dir_during_construction(tmp_path, monkeypatch) -> None:
    """``materialize_episode_inputs`` resolves ``assets_dir`` inside a probe's constructor as well as its pre-flight."""
    from usersim.engine.models_file import to_model_configs
    from usersim.extension import BaseProbe, register_probe
    from usersim.testing import registry_snapshot

    default_root = tmp_path / "default_assets"
    (default_root / "_snapshot_assets_probe").mkdir(parents=True)
    snapshot_root = tmp_path / "snapshot_assets"
    probe_dir = snapshot_root / "_snapshot_assets_probe"
    (probe_dir / "en_US").mkdir(parents=True)
    (probe_dir / "marker.json").write_text('{"source": "snapshot"}', encoding="utf-8")

    def no_health_checks(models):
        return [m.model_copy(update={"skip_health_check": True}) for m in to_model_configs(models)]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVIDIA_API_KEY", "not-used")

    with registry_snapshot():

        @register_probe
        class _SnapshotProbe(BaseProbe):
            label = "_snapshot_assets_probe"
            assets_root = default_root

            @classmethod
            def check_locale(cls, locale_dir) -> None:
                if not (locale_dir.parent / "marker.json").is_file():
                    raise ValueError("missing marker.json")

            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.marker = json.loads((self.assets_dir() / "marker.json").read_text(encoding="utf-8"))["source"]

            def get_user_system_prompt(self) -> str:
                return f"User prompt ({self.marker})"

            def get_assistant_system_prompt(self) -> str:
                return ""

        with patch("usersim.cli._pipeline.to_model_configs", no_health_checks):
            rows = external.materialize_episode_inputs(
                locale="en_US",
                num_rows=1,
                probe_mix={"_snapshot_assets_probe": 1.0},
                assets_dir=snapshot_root,
                max_turns=1,
                random_seed=1,
            )

    assert len(rows) == 1
    assert rows[0]["probe_family"] == "_snapshot_assets_probe"
    assert rows[0]["usersim_config"]["assets_dir"] == str(snapshot_root.resolve())


async def test_hosted_runtime_installs_config_assets_dir_in_init_and_dispatch(tmp_path) -> None:
    """``ProbeEpisodeRuntime`` resolves ``config.assets_dir`` during both construction and episode dispatch."""
    from usersim.extension import BaseProbe, load_prompt_file, register_probe
    from usersim.testing import assert_hosted_parity, hosted_parity_report, registry_snapshot

    default_root = tmp_path / "default_assets"
    (default_root / "_hosted_snapshot_probe").mkdir(parents=True)
    snapshot_root = tmp_path / "snapshot_assets"
    probe_dir = snapshot_root / "_hosted_snapshot_probe"
    probe_dir.mkdir(parents=True)
    (probe_dir / "marker.txt").write_text("from_snapshot", encoding="utf-8")
    (probe_dir / "prompts.yaml").write_text(
        'user_agent_system_prompt: "CUSTOM_SNAPSHOT_PROMPT"\n',
        encoding="utf-8",
    )

    with registry_snapshot():

        @register_probe
        class _HostedSnapshotProbe(BaseProbe):
            label = "_hosted_snapshot_probe"
            assets_root = default_root

            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.marker = (self.assets_dir() / "marker.txt").read_text(encoding="utf-8")

            def get_user_system_prompt(self) -> str:
                prompts = load_prompt_file(self.label)
                return f"{prompts['user_agent_system_prompt']} ({self.marker})"

            def get_assistant_system_prompt(self) -> str:
                return ""

        config = external.ConversationSimulatorConfig(
            name="conversation_messages",
            locale="en_US",
            max_turns=1,
            assets_dir=str(snapshot_root),
        )
        report = await hosted_parity_report(
            "_hosted_snapshot_probe",
            config=config,
            persona={"first_name": "Ana", "last_name": "Souza", "age": 35},
        )
        await assert_hosted_parity(
            "_hosted_snapshot_probe",
            config=config,
            persona={"first_name": "Ana", "last_name": "Souza", "age": 35},
        )

    user_prompts = [p["messages"][0]["content"] for p in report.hosted_prompts if p["role"] == "user"]
    assert user_prompts and "CUSTOM_SNAPSHOT_PROMPT (from_snapshot)" in user_prompts[0]
