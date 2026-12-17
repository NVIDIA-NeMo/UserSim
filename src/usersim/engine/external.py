# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Supported model-free episode materialization, hosted-runtime and configured-model API."""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from usersim.engine.config import ConversationSimulatorConfig
from usersim.engine.core.episode_input import (
    ConstructedEpisode,
    EpisodePreamble,
    construct_episode_preamble,
    construct_probe_episode,
)
from usersim.engine.core.episode_runtime import (
    ActivationRequest,
    ActivationResult,
    ActivationUsage,
    EpisodeContractError,
    EpisodeLifecycleComplete,
    ExecutedToolCall,
    HostRoleModel,
    ProbeEpisodeRuntime,
    ProbeRuntimeDescriptor,
)
from usersim.engine.core.storage import run_subroot, write_partitioned_dataset
from usersim.engine.errors import ConfigError
from usersim.engine.generator import ConversationSimulatorGenerator

logger = logging.getLogger("usersim.engine")

__all__ = [
    "ActivationRequest",
    "ActivationResult",
    "ActivationUsage",
    "ConfigError",
    "ConstructedEpisode",
    "ConversationSimulatorConfig",
    "ConversationSimulatorGenerator",
    "EpisodeContractError",
    "EpisodeLifecycleComplete",
    "EpisodePreamble",
    "ExecutedToolCall",
    "HostRoleModel",
    "ProbeEpisodeRuntime",
    "ProbeRuntimeDescriptor",
    "construct_episode_preamble",
    "construct_probe_episode",
    "materialize_episode_inputs",
    "model_facades",
    "replays_assistant_reasoning",
    "run_subroot",
    "simulate_episode_inputs",
    "trajectory_frame",
    "write_partitioned_dataset",
]


def materialize_episode_inputs(
    *,
    locale: str,
    num_rows: int,
    probe_mix: dict[str, float],
    random_seed: int | None = None,
    models_path: Path | None = None,
    assets_dir: Path | None = None,
    seed_dataset_path: Path | None = None,
    match_persona_language: bool = False,
    max_turns: int = 5,
    max_assistant_attempts: int = 1,
    assistant_judge: bool = True,
    store_reasoning: bool = True,
    probe_options: Mapping[str, Mapping[str, object]] | None = None,
) -> list[dict[str, object]]:
    """Materialize canonical, fully resolved episode rows without model calls.

    Model configuration is read only for stable trajectory identities and Data
    Designer configuration; this function never invokes a configured model.
    Before sampling, it checks each probe's bank as ``usersim simulate`` does,
    and raises ``ValueError`` when a probe in ``probe_mix`` has no usable bank
    for ``locale`` under ``assets_dir``, or when ``probe_options``, each probe's
    settings by label, name a probe or a setting that does not take them.
    """
    from usersim.cli._pipeline import materialize_episode_inputs as _materialize
    from usersim.cli._pipeline import verify_probe_assets, verify_probe_options
    from usersim.engine.models_file import default_models_path, load_models_config

    verify_probe_options(probe_options)
    resolved_assets_dir = assets_dir.resolve() if assets_dir is not None else None
    verify_probe_assets(probe_mix, [locale], resolved_assets_dir)
    return _materialize(
        locale=locale,
        num_rows=num_rows,
        models=load_models_config(models_path or default_models_path()),
        assets_dir=resolved_assets_dir,
        probe_mix=probe_mix,
        random_seed=random_seed,
        seed_dataset_path=seed_dataset_path,
        match_persona_language=match_persona_language,
        max_turns=max_turns,
        max_assistant_attempts=max_assistant_attempts,
        assistant_judge=assistant_judge,
        store_reasoning=store_reasoning,
        probe_options=probe_options,
    )


def simulate_episode_inputs(
    rows: list[dict[str, object]],
    *,
    out: Path,
    models_path: Path | None = None,
    assets_dir: Path | None = None,
    skip_existing: bool = True,
):
    """Run stored rows with the configured models and save them as a run under ``out``.

    The library form of ``usersim simulate --inputs``. ``rows`` are what
    :func:`materialize_episode_inputs` returns, or the same rows read back
    from storage. Each row runs exactly as stored, and is saved where
    ``usersim eval`` reads it, with a ``trajectory_id`` of its own and the
    stored id as ``input_id``.

    Each setup (models, settings, assets) gets its own run under ``out``.
    Calling again with the same setup resumes that run and skips the rows it
    already holds, so a caller can run a large set in batches (a stored field
    that two batches save differently does not read back exactly; see
    "Running stored rows" in ``docs/engine/EXTERNAL_PROBE_RUNTIME.md``). Raises
    ``ValueError`` for rows that cannot run, before any model call (a probe
    whose bank for a row's locale is missing among them), and for a
    stored row that the run already holds with different contents: before any
    model call when it is found up front, and when the rows are saved when
    another writer saved it meanwhile, where the write lock is shared. Where
    ``out`` is on a filesystem without file locks, the rows are written
    without a lock shared between processes, with a warning. Two calls at
    once with one setup can then each start a run, and resuming one run from
    two places at once can save a row twice, or both versions of a changed
    row. Returns an ``InputsRun`` with the run id and the number of rows
    written and skipped.
    """
    from usersim.cli._inputs import prepare_episode_inputs, simulate_inputs_to_dataset
    from usersim.cli._pipeline import verify_probe_locales, verify_probe_options
    from usersim.engine.models_file import (
        REQUIRED_SIMULATOR_ALIASES,
        default_models_path,
        load_models_config,
        require_aliases,
    )

    path = models_path or default_models_path()
    models = load_models_config(path)
    require_aliases(models, required=REQUIRED_SIMULATOR_ALIASES, context="simulate_episode_inputs")
    inputs = prepare_episode_inputs(rows, assets_dir=assets_dir)
    verify_probe_locales(inputs.probe_locales, inputs.assets_dir)
    verify_probe_options(inputs.config.get("probe_options"))
    return simulate_inputs_to_dataset(
        inputs=inputs,
        models=models,
        out=out,
        models_path=path,
        skip_existing=skip_existing,
    )


def trajectory_frame(rows: Sequence[Mapping[str, Any]], *, config: ConversationSimulatorConfig | None = None):
    """The rows a host ran, saved as ``simulate_episode_inputs`` saves them, for ``write_partitioned_dataset``.

    ``rows`` are what ``ConversationSimulatorGenerator.agenerate`` or
    ``ProbeEpisodeRuntime.finalize`` returned. Each row is first taken as plain
    Python, as ``simulate_episode_inputs`` takes it: a row read back from
    Parquet holds numpy values, and NaN or ``pd.NA`` for an empty cell, which
    becomes None. ``usersim_config``, the full persona (``persona``, or the
    config's ``persona_column``) and the stored-episode column are left out,
    as a run leaves them out of its trajectories. The columns the simulator
    writes (the core columns, the configured column and the ``output_columns``
    of the probes the row's ``usersim_config`` names, or of every registered
    probe for a row without one) keep their values as they are, so a probe's
    list columns stay lists. Any other column came with the stored row, and is
    saved as JSON text when its values are not all of one plain type (``str``,
    ``bool``, ``float``, or an ``int`` within 64 bits), as
    ``simulate_episode_inputs`` saves a stored column: Parquet cannot hold an
    empty mapping or a mix of types. Returns a pandas ``DataFrame``; the rows
    themselves are not changed.

    A row without its ``usersim_config`` (a ``finalize`` row from a runtime
    built directly, say) is read with ``config``, the run's
    ``ConversationSimulatorConfig``: pass it when the run sets a
    ``persona_column`` other than ``persona`` or a ``probes`` list, or that
    persona is saved and every registered probe's columns are kept as they are.
    Raises ``ValueError`` for a stored column holding a value JSON cannot
    represent (a datetime, ``Decimal`` or bytes), as ``simulate_episode_inputs``
    refuses such a row.
    """
    import json

    import pandas as pd

    from usersim.engine.core.columns import CORE_RESULT_COLUMNS
    from usersim.engine.core.episode_input import EPISODE_INPUT_COLUMN
    from usersim.engine.core.missing import none_for_missing
    from usersim.engine.core.probes import declared_output_columns
    from usersim.engine.core.storage import json_text_columns, plain_values

    # Plain Python first, as a run of stored rows takes them: a row read back
    # from Parquet holds numpy arrays and scalars, and NaN or pd.NA for an
    # empty cell, which is None here.
    rows = [none_for_missing(plain_values(dict(row))) for row in rows]
    # A row's usersim_config names the probes of its run, as a run declares
    # their columns; a row without one does not say, so every registered
    # probe's columns count for it.
    written = set(CORE_RESULT_COLUMNS)
    left_out = {"usersim_config", "persona", EPISODE_INPUT_COLUMN}
    seen: set[tuple[str, ...] | None] = set()
    fallback = config.model_dump(mode="json") if config is not None else None
    for row in rows:
        settings = row.get("usersim_config")
        if not isinstance(settings, Mapping):
            settings = fallback
        probes = None
        if isinstance(settings, Mapping):
            if isinstance(settings.get("name"), str):
                written.add(settings["name"])
            if isinstance(settings.get("persona_column"), str):
                left_out.add(settings["persona_column"])
            probes = tuple(sorted(settings.get("probes") or ())) or None
        if probes not in seen:
            seen.add(probes)
            written.update(declared_output_columns(probes))
    kept = [{key: value for key, value in row.items() if key not in left_out} for row in rows]
    as_json = json_text_columns([{key: value for key, value in row.items() if key not in written} for row in kept])
    columns = list(dict.fromkeys(key for row in kept for key in row))

    def saved(row: Mapping[str, Any], column: str) -> Any:
        value = row.get(column)
        if column not in as_json or value is None:
            return value
        try:
            return json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"row {row.get('trajectory_id')!r}: column {column!r} holds a value JSON cannot represent: {error}"
            ) from None

    # Object columns keep each value as it is: an int column with a missing
    # value is not turned into floats.
    return pd.DataFrame({column: pd.Series([saved(row, column) for row in kept], dtype=object) for column in columns})


def model_facades(models_path: Path | None = None, *, aliases: Sequence[str] | None = None) -> dict[str, Any]:
    """The models a models file configures, as facades a probe can run on outside a Data Designer pipeline.

    For running episodes yourself: pass the result to
    ``ConversationSimulatorGenerator.with_models`` or ``ProbeEpisodeRuntime``.
    Providers, keys and each alias's inference settings (``max_tokens``,
    ``extra_body``, the catalog defaults) are resolved as ``usersim simulate``
    resolves them, so a request matches the one a run would send. An unset key's
    environment variable is logged as a warning for the whole file, as a run
    checks it, whichever ``aliases`` are built.
    The facades use async clients, as a run's pipeline does. Building them
    calls no model, checks no endpoint and writes nothing under the working
    directory, and the caller's logging configuration is left as it is. Data
    Designer itself seeds its default settings under ``DATA_DESIGNER_HOME``
    (``~/.data-designer``) the first time, as for any Data Designer run.

    ``aliases`` limits the result to those aliases; by default every alias in
    the file is included. Raises ``ConfigError`` for an alias the file does not
    declare.
    """
    import data_designer.config as dd
    from data_designer.engine.models.clients.adapters.http_model_client import ClientConcurrencyMode
    from data_designer.interface import DataDesigner

    from usersim.engine.models_file import (
        default_models_path,
        load_models_config,
        to_data_designer_kwargs,
        to_model_configs,
        warn_if_missing_api_key,
    )

    models = load_models_config(models_path or default_models_path())
    declared = list(models.aliases())
    wanted = list(aliases) if aliases is not None else declared
    unknown = sorted(set(wanted) - set(declared))
    if unknown:
        raise ConfigError(f"models config declares no {unknown}; declared aliases: {sorted(declared)}")
    if (msg := warn_if_missing_api_key(models)) is not None:
        logger.warning(msg)
    builder = dd.DataDesignerConfigBuilder(model_configs=to_model_configs(models))
    # Data Designer's public ``get_models`` builds only its default models, with
    # sync clients; the resource provider is how a pipeline builds a configured
    # set. tests/engine/test_model_facades.py calls it on every build and checks
    # the clients are async, so a Data Designer change to either fails there.
    # The provider's artifact root and managed-assets path go to a temporary
    # folder: the models use neither, the first would otherwise be created as
    # ./artifacts, and the person reader built from the second raises when that
    # path does not exist. Data Designer is told to leave logging alone, so the
    # caller's handlers survive.
    with tempfile.TemporaryDirectory(prefix="usersim-facades-") as scratch:
        designer = DataDesigner(
            scratch, managed_assets_path=scratch, auto_configure_logging=False, **to_data_designer_kwargs(models)
        )
        provider = designer._create_resource_provider(
            "usersim-facades", builder, client_concurrency_mode=ClientConcurrencyMode.ASYNC
        )
        registry = provider.model_registry
        return {alias: registry.get_model(model_alias=alias) for alias in wanted}


def replays_assistant_reasoning(models_path: Path | None = None, *, store_reasoning: bool = True) -> bool:
    """Whether a models file turns on replay of the assistant's own reasoning.

    Set ``ConversationSimulatorConfig.replay_assistant_reasoning`` to this when
    running on :func:`model_facades` from the same file, so a run outside a
    pipeline replays as ``usersim simulate`` would. Raises ``ConfigError`` for
    a setup that cannot replay (the switch on another alias, reasoning not
    stored, or a provider that drops reasoning).
    """
    from usersim.engine.models_file import assistant_replays_reasoning, default_models_path, load_models_config

    models = load_models_config(models_path or default_models_path())
    return assistant_replays_reasoning(models, store_reasoning=store_reasoning)
