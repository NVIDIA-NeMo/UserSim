# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data Designer pipeline builders for simulator + evaluator.

Two pipelines are exposed:

- :func:`build_simulator_config_builder` — assembles a ``ConfigBuilder``
  that produces trajectory rows (``conversation_messages`` + side-effect
  columns including ``simulation_outcome``, ``simulation_traces``,
  ``persona_uuid``, ``trajectory_id``). Its simulator column's config is
  :func:`simulator_config`, which the run's manifest records too.
- :func:`build_evaluator_config_builder` — assembles a ``ConfigBuilder``
  that reads a trajectory parquet and emits a wide evaluator cell
  (per-axis × per-judge scores + scorer outputs) for each row.

Both builders take a ``ModelsConfig`` (loaded by :mod:`usersim.engine.models_file`)
and a small set of pipeline knobs. They are pure factory functions —
they do not call the network or write files; the caller invokes
``DataDesigner.create(builder, num_records=N).load_dataset()`` (or
``.to_parquet()``) to actually run the pipeline.

The notebooks under ``notebooks/`` import these same functions so the
notebook flow matches the CLI flow byte-for-byte.

DD imports are local so ``--help`` works without ``data_designer``
installed (e.g., on doc-build VMs).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from usersim.cli._persona_language import (
    DEFAULT_PERSONA_DATASETS_DIR,
    persona_sampler_params,
)
from usersim.engine.core._assets import probe_assets_dir, reset_runtime_assets_dir, set_runtime_assets_dir
from usersim.engine.core.builtin_packages import builtin_modules
from usersim.engine.core.locale import INDIA_VARIANT_LOCALES, SHIPPED_LOCALES, persona_dataset_locale
from usersim.engine.core.persona import persona_name_template
from usersim.engine.core.probes import (
    NO_THEME,
    SEED_DATASET_SUFFIXES,
    checks_each_locale,
    probe_options_problems,
    resolve_probe,
)
from usersim.engine.core.probes import known_probes as _known_probes
from usersim.engine.errors import ConfigError
from usersim.engine.evaluator.prompts import EVAL_PROMPT_VERSION
from usersim.engine.models_file import (
    ModelsConfig,
    assistant_replays_reasoning,
    to_data_designer_kwargs,
    to_model_configs,
)

if TYPE_CHECKING:
    from usersim.engine.config import ConversationSimulatorConfig
    from usersim.engine.core.probes import BaseProbe

logger = logging.getLogger("usersim.cli.pipeline")

DEFAULT_PROBE_MIX: dict[str, float] = {
    "tool_calling": 1 / 3,
    "general_open_ended": 1 / 3,
    "general_educational": 1 / 3,
}


def _probe_themes(probe: str, locale: str, assets_dir: Path | None) -> list[str]:
    """``probe``'s themes in ``locale``, JSON-encoded for the sampler.

    Read with ``assets_dir`` installed as the run installs it for each row, so
    a probe finds its themes where its rows find their banks. ``None`` reads
    each probe's own assets. ``ensure_ascii``
    is off so non-Latin descriptions stay readable in the stored column.
    """
    token = set_runtime_assets_dir(assets_dir)
    try:
        themes = resolve_probe(probe).themes(locale)
    finally:
        reset_runtime_assets_dir(token)
    if themes is None:
        return [NO_THEME]
    if not themes:
        raise ConfigError(f"{probe} has no themes for {locale}, so none of its rows can be sampled.")
    return [json.dumps(theme, ensure_ascii=False) for theme in themes]


def resolve_seed_dataset_path(
    probe: str,
    assets_dir: Path | str | None = None,
    seed_dataset_path: Path | str | None = None,
) -> Path | None:
    """The seed table ``probe`` reads, or ``None`` if its asset folder holds none.

    ``probe`` must declare a ``seed_dataset``. Two sources:

    - ``seed_dataset_path`` — an explicit file, which wins when given. It
      must exist: you named a path, and a run that silently ignores it is
      worse than one that stops.
    - the probe's asset folder, under ``assets_dir`` when it is given and
      along the asset search path otherwise, holding ``<seed_dataset>.parquet``
      or ``<seed_dataset>.jsonl`` (``SEED_DATASET_SUFFIXES``).

    Raises ``ConfigError`` (a ``ValueError``), never ``SystemExit``, so
    library callers can handle it and ``cli.main`` can present it as a
    message rather than a traceback, when an explicit path is unusable or the
    folder holds both suffixes. That last is a configuration error rather
    than a precedence question, since silently preferring one would make an
    edit to the other look like it had no effect.
    """
    if seed_dataset_path is not None:
        resolved = Path(seed_dataset_path).resolve()
        if not resolved.is_file():
            raise ConfigError(f"seed table not found: {resolved}")
        if resolved.suffix not in SEED_DATASET_SUFFIXES:
            raise ConfigError(
                f"unsupported seed table suffix {resolved.suffix!r}: {resolved}. Expected one of {SEED_DATASET_SUFFIXES}."
            )
        return resolved

    stem = resolve_probe(probe).seed_dataset
    probe_dir = probe_assets_dir(probe, assets_root=Path(assets_dir).resolve() if assets_dir is not None else None)
    present = [probe_dir / f"{stem}{suffix}" for suffix in SEED_DATASET_SUFFIXES]
    present = [path for path in present if path.is_file()]
    if len(present) > 1:
        raise ConfigError(
            f"ambiguous {probe} seed table: "
            + ", ".join(path.name for path in present)
            + f" both exist in {probe_dir}. Keep exactly one."
        )
    return present[0] if present else None


#: Where to ask for a locale of a probe that ships with User Sim.
_FEATURE_REQUEST_URL = "https://github.com/NVIDIA-NeMo/UserSim/issues/new?template=feature-request.yml"


def verify_probe_assets(
    probe_mix: dict[str, float],
    locales: "list[str] | tuple[str, ...]",
    assets_dir: Path | str | None = None,
) -> None:
    """Fail before any model call if a selected probe can't run in a run locale.

    Without this, a missing or unusable bank surfaces from deep inside a loader
    partway through a run -- after the other probes in the mix have already been
    billed for. ``--dry-run`` reports the plan and exits 0, which is worse than
    an unclear error: it says the run is fine.

    Raises ``ConfigError`` naming every problem at once, so a caller fixes one
    thing rather than rediscovering the next on each attempt.
    """
    verify_probe_locales({probe: tuple(locales) for probe in probe_mix}, assets_dir)


def verify_probe_locales(
    probe_locales: Mapping[str, Sequence[str]],
    assets_dir: Path | str | None = None,
) -> None:
    """:func:`verify_probe_assets` for runs whose probes each have their own locales.

    Stored rows pair each probe with the locales it runs in; checking every probe
    against every locale would refuse pairs the rows never ask for.
    """
    root = Path(assets_dir) if assets_dir is not None else None
    problems: list[str] = []
    probes_missing_a_locale: list[type[BaseProbe]] = []

    for probe in sorted(probe_locales):
        probe_dir = probe_assets_dir(probe, assets_root=root)
        if not probe_dir.is_dir():
            problems.append(f"{probe}: no asset directory at {probe_dir}")
            continue
        if not any(probe_dir.rglob("*.yaml")) and not any(probe_dir.rglob("*.json")):
            problems.append(f"{probe}: {probe_dir} contains no bank files")
            continue
        cls = resolve_probe(probe)
        if not checks_each_locale(cls):
            continue
        locale_problems = _locale_bank_problems(cls, probe_dir, probe_locales[probe])
        problems.extend(locale_problems)
        if locale_problems:
            probes_missing_a_locale.append(cls)

    if problems:
        raise ConfigError(
            "probe assets are missing or unusable for this run:\n  - "
            + "\n  - ".join(problems)
            + "\n\n"
            + "\n".join(_remedies(probes_missing_a_locale))
        )


def _remedies(probes_missing_a_locale: Sequence[type[BaseProbe]]) -> list[str]:
    """What to do about a refusal, with links when a probe can't run one of the run's locales."""
    remedies = [
        "Drop the probe from --probe-mix or the locale from the run, or point --assets-dir at a tree that has them."
    ]
    if any(cls.__module__ in builtin_modules("probe") for cls in probes_missing_a_locale):
        remedies.append(f"To ask for a locale, open a feature request: {_FEATURE_REQUEST_URL}")
    remedies.extend(
        f"To build a {cls.label} bank yourself, see {cls.authoring_guide}"
        for cls in probes_missing_a_locale
        if cls.authoring_guide
    )
    return remedies


def _locale_bank_problems(cls: type[BaseProbe], probe_dir: Path, locales: Sequence[str]) -> list[str]:
    """The locales ``cls`` can't run in, as one line naming those that can."""
    probe = cls.label
    errors: dict[Path, str | None] = {}

    def resolve(loc: str) -> str:
        return cls.bank_locale(loc, probe_dir)

    def load_error(locale_dir: Path) -> str | None:
        if locale_dir not in errors:
            try:
                cls.check_locale(locale_dir)
                errors[locale_dir] = None
            except Exception as exc:  # whatever stops the loader stops every row
                errors[locale_dir] = f"{type(exc).__name__}: {exc}"
        return errors[locale_dir]

    def has_bank(loc: str) -> bool:
        return (probe_dir / loc).is_dir()

    failures: list[str] = []
    for loc in dict.fromkeys(locales):
        # A locale without a bank of its own may run on its base locale's.
        bank_locale = resolve(loc)
        via = "" if bank_locale == loc else f" (through {bank_locale})"
        if not has_bank(bank_locale):
            failures.append(f"{loc}{via}: no bank")
        elif (error := load_error(probe_dir / bank_locale)) is not None:
            failures.append(f"{loc}{via}: its bank does not load ({error})")
    if not failures:
        return []
    runnable = sorted(d.name for d in probe_dir.iterdir() if d.is_dir() and load_error(d) is None)
    can_run = _runnable_locales(runnable, resolve)
    return [f"{probe} can't run {'; '.join(failures)}. Locales that can run: {can_run}"]


def _runnable_locales(runnable: Sequence[str], bank_locale: Callable[[str], str]) -> str:
    """``runnable``, plus the shipped locales and India variants that run on one of their banks."""
    if not runnable:
        return "none"
    described = ", ".join(runnable)
    for base in runnable:
        borrowers = sorted(loc for loc in SHIPPED_LOCALES if loc not in runnable and bank_locale(loc) == base)
        if any(loc not in runnable and bank_locale(loc) == base for loc in INDIA_VARIANT_LOCALES):
            borrowers.append("the India language variants")
        if borrowers:
            names = borrowers[0] if len(borrowers) == 1 else f"{', '.join(borrowers[:-1])} and {borrowers[-1]}"
            described += f", plus {names} through {base}"
    return described


def seed_dataset_probe(probe_mix: Mapping[str, float]) -> str | None:
    """The probe in ``probe_mix`` that reads a seed table, or ``None`` when none does.

    A run attaches one seed table, so a mix with two such probes is a
    ``ConfigError``: run them separately.
    """
    readers = [probe for probe in probe_mix if resolve_probe(probe).seed_dataset is not None]
    if len(readers) > 1:
        raise ConfigError(
            f"{', '.join(readers)} each read a seed table, and a run attaches one. Run them in separate runs."
        )
    return readers[0] if readers else None


def resolve_seed_dataset_for_mix(
    probe_mix: Mapping[str, float],
    assets_dir: Path | str | None = None,
    seed_dataset_path: Path | str | None = None,
) -> Path | None:
    """The seed table a run of ``probe_mix`` attaches, or ``None`` when no probe in it reads one.

    A run without such a probe is not blocked by an ambiguous or missing
    table in an otherwise valid asset tree, and its manifest does not claim
    it used a file that never entered the pipeline; an explicit
    ``seed_dataset_path`` for it is refused rather than silently ignored. A
    run with one must resolve a real table.
    """
    probe = seed_dataset_probe(probe_mix)
    if probe is None:
        if seed_dataset_path is not None:
            raise ConfigError(
                "seed_dataset_path was provided, but no probe in probe_mix reads a seed table. "
                "Add the probe it is for, or remove the override."
            )
        return None
    resolved = resolve_seed_dataset_path(probe, assets_dir, seed_dataset_path)
    if resolved is None:
        stem = resolve_probe(probe).seed_dataset
        raise ConfigError(
            f"probe_mix includes {probe}, which reads the seed table {stem}.parquet or {stem}.jsonl, and none is "
            f"available. Pass seed_dataset_path=<path>, point assets_dir at a tree with {probe}/{stem}.parquet or "
            f"{probe}/{stem}.jsonl, or drop {probe} from the mix."
        )
    return resolved


def seed_dataset_columns(seed_path: Path) -> list[str]:
    """The columns of the seed table at ``seed_path``: a parquet file's schema, or every key of a JSONL file."""
    if seed_path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return list(pq.read_schema(seed_path).names)
    columns: dict[str, None] = {}
    with seed_path.open(encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                columns.update(dict.fromkeys(json.loads(line)))
    return list(columns)


def clear_seed_columns_of_other_probes(
    df: Any,
    *,
    probe_mix: Mapping[str, float],
    assets_dir: Path | str | None = None,
    seed_dataset_path: Path | str | None = None,
) -> Any:
    """``df``, rows a run's Data Designer made, with the seed table's columns emptied on every row of another probe.

    Data Designer gives each row of a run the columns of one seed-table row,
    whatever the row's probe, and keeps them in the rows it returns. The
    probe of such a row already saw them empty (``construct_episode_preamble``
    empties them by the config's ``seed_dataset_columns``); without this the
    saved row would still record the seed row it drew: a toolset its
    conversation never offered, say. The table is the one the run attaches,
    resolved from the same arguments, and ``df`` comes back unchanged when no
    probe in the mix reads one. Stored rows from ``materialize_episode_inputs``
    need none of this: they hold the episode's own data.
    """
    seed_path = resolve_seed_dataset_for_mix(probe_mix, assets_dir, seed_dataset_path)
    reader = seed_dataset_probe(probe_mix)
    if seed_path is None or reader is None or "probe_type" not in df.columns:
        return df
    columns = [column for column in seed_dataset_columns(seed_path) if column in df.columns]
    others = df["probe_type"].astype(str) != reader
    if not columns or not others.any():
        return df
    df = df.copy()
    for column in columns:
        # Object dtype keeps the reader's values as they are (an integer stays
        # an integer) when the other rows are emptied.
        df[column] = df[column].astype(object)
        df.loc[others, column] = None
    return df


def _wire_seed_dataset(config_builder: Any, dd: Any, seed_path: Path) -> None:
    """Attach ``seed_path`` as the run's seed dataset, one shuffled row per row the run makes."""
    config_builder.with_seed_dataset(
        dd.LocalFileSeedSource(path=str(seed_path)),
        sampling_strategy=dd.SamplingStrategy.SHUFFLE,
    )


def _set_run_config(data_designer, dd) -> None:
    """Configure the DataDesigner instance with User Sim's local run settings.

    Uses the ``NATIVE`` Jinja2 engine locally; every expression column in
    :func:`_add_persona_expressions` stays within Data Designer's ``SECURE``
    filter allowlist so serialized configs also run under a remote run config.

    Trajectory concurrency is not set here. Trajectories are coroutines
    on the engine's event loop, and how many run at once is governed by
    the scheduler's own admission control. What bounds load on any one
    provider is ``max_parallel_requests``, set per alias in the models
    TOML.

    The metrics endpoint is off. Left on, every run opens a local HTTP
    listener on a fixed port that nothing here reads, and a second run
    sharing the machine cannot bind it -- which surfaces as a traceback
    mid-run. Set ``otel_metrics_port`` on the run config to turn it back
    on for a session that wants to scrape it.
    """
    run_config = dd.RunConfig(
        jinja_rendering_engine=dd.JinjaRenderingEngine.NATIVE,
        otel_metrics_port=None,
    )
    data_designer.set_run_config(run_config)


def known_probes() -> tuple[str, ...]:
    """Return the set of probe_type values the simulator dispatcher
    knows about. Source-of-truth is the plugin's ``_PROBE_REGISTRY``.

    Used by ``cli.simulate`` to validate ``--probe-mix`` keys before
    running.
    """
    return _known_probes()


def _recorded_assets_dir(assets_dir: Path | str | None) -> str | None:
    """The asset root a run's config records: the pinned folder, or ``None`` for each probe's own."""
    return str(Path(assets_dir).resolve()) if assets_dir is not None else None


#: The column the simulator writes each row's conversation to.
SIMULATOR_COLUMN = "conversation_messages"


def simulator_config(
    *,
    locale: str,
    models: ModelsConfig,
    assets_dir: Path | None = None,
    max_turns: int = 5,
    max_assistant_attempts: int = 1,
    assistant_judge: bool = True,
    store_reasoning: bool = True,
    verbosity: int = 1,
    random_seed: int | None = None,
    probe_options: Mapping[str, Mapping[str, Any]] | None = None,
    probes: Sequence[str] = (),
    seed_dataset_columns: Sequence[str] = (),
) -> ConversationSimulatorConfig:
    """The simulator column's config for one locale of a run.

    A run's rows are made with it, stored rows carry it, and the run's
    manifest records it: pass a run's manifest the config this function
    gives for the same settings the rows were made with.
    """
    from usersim.engine.config import ConversationSimulatorConfig

    return ConversationSimulatorConfig(
        name=SIMULATOR_COLUMN,
        locale=locale,
        assets_dir=_recorded_assets_dir(assets_dir),
        max_turns=max_turns,
        max_assistant_attempts=max_assistant_attempts,
        assistant_judge=assistant_judge,
        store_reasoning=store_reasoning,
        replay_assistant_reasoning=assistant_replays_reasoning(models, store_reasoning=store_reasoning),
        verbosity=verbosity,
        random_seed=random_seed,
        probe_options=probe_options or {},
        probes=list(probes),
        seed_dataset_columns=list(seed_dataset_columns),
    )


def build_simulator_builder(
    *,
    locale: str,
    models: ModelsConfig,
    assets_dir: Path | None = None,
    max_turns: int = 5,
    max_assistant_attempts: int = 1,
    assistant_judge: bool = True,
    store_reasoning: bool = True,
    probe_mix: dict[str, float] | None = None,
    seed_dataset_path: Path | None = None,
    match_persona_language: bool = False,
    verbosity: int = 1,
    random_seed: int | None = None,
    probe_options: Mapping[str, Mapping[str, Any]] | None = None,
    scope_model_configs: bool = True,
):
    """Build a standalone ``DataDesignerConfigBuilder`` for the simulator.

    Returns ``(config_builder, seed_path)`` without constructing a live
    ``DataDesigner`` instance, suitable for writing ``builder.yaml`` or
    handing off to ``data-designer[slurm]``. When ``scope_model_configs`` is
    True, only the aliases this simulator configuration uses are included in
    ``model_configs``, keeping unrelated aliases out of remote submissions.
    """
    import data_designer.config as dd

    from usersim.engine.config import simulator_model_aliases

    probe_mix = probe_mix or DEFAULT_PROBE_MIX
    unknown = [key for key in probe_mix if key not in set(known_probes())]
    if unknown:
        raise ConfigError(f"Unknown probe_type(s) in probe_mix: {unknown}. Registered: {sorted(known_probes())}.")
    seed_path = resolve_seed_dataset_for_mix(probe_mix, assets_dir, seed_dataset_path)
    sim_cfg = simulator_config(
        locale=locale,
        models=models,
        assets_dir=assets_dir,
        max_turns=max_turns,
        max_assistant_attempts=max_assistant_attempts,
        assistant_judge=assistant_judge,
        store_reasoning=store_reasoning,
        verbosity=verbosity,
        random_seed=random_seed,
        probe_options=probe_options,
        probes=list(probe_mix),
        seed_dataset_columns=seed_dataset_columns(seed_path) if seed_path is not None else (),
    )
    aliases = simulator_model_aliases(sim_cfg, models.aliases()) if scope_model_configs else None
    model_configs = to_model_configs(models) if aliases is None else to_model_configs(models, aliases=aliases)
    config_builder = dd.DataDesignerConfigBuilder(model_configs=model_configs)
    _add_episode_input_columns(
        config_builder,
        dd,
        locale=locale,
        assets_dir=assets_dir,
        probe_mix=probe_mix,
        seed_dataset_path=seed_dataset_path,
        match_persona_language=match_persona_language,
        drop_persona=True,
    )
    config_builder.add_column(sim_cfg)
    return config_builder, seed_path


def build_simulator_config_builder(
    *,
    locale: str,
    models: ModelsConfig,
    assets_dir: Path | None = None,
    max_turns: int = 5,
    max_assistant_attempts: int = 1,
    assistant_judge: bool = True,
    store_reasoning: bool = True,
    probe_mix: dict[str, float] | None = None,
    seed_dataset_path: Path | None = None,
    match_persona_language: bool = False,
    verbosity: int = 1,
    random_seed: int | None = None,
    probe_options: Mapping[str, Mapping[str, Any]] | None = None,
):
    """Build a Data Designer ConfigBuilder for the conversation simulator.

    Returns ``(data_designer, config_builder)`` so the caller can
    invoke ``data_designer.create(config_builder, num_records=N)``. The
    simulator column's config is :func:`simulator_config` of the same
    settings; ``random_seed`` makes tool sampling reproducible per run.
    """
    import data_designer.config as dd
    from data_designer.interface import DataDesigner

    dd_kwargs = to_data_designer_kwargs(models)
    data_designer = DataDesigner(**dd_kwargs)
    _set_run_config(data_designer, dd)
    config_builder, _ = build_simulator_builder(
        locale=locale,
        models=models,
        assets_dir=assets_dir,
        max_turns=max_turns,
        max_assistant_attempts=max_assistant_attempts,
        assistant_judge=assistant_judge,
        store_reasoning=store_reasoning,
        probe_mix=probe_mix,
        seed_dataset_path=seed_dataset_path,
        match_persona_language=match_persona_language,
        verbosity=verbosity,
        random_seed=random_seed,
        probe_options=probe_options,
        scope_model_configs=False,
    )

    return data_designer, config_builder


def verify_probe_options(probe_options: Mapping[str, Mapping[str, Any]] | None) -> None:
    """Fail before any model call if a run's ``probe_options`` name a probe or a setting that does not take them."""
    problems = probe_options_problems(dict(probe_options or {}))
    if problems:
        raise ConfigError("probe options this run cannot use:\n  - " + "\n  - ".join(problems))


def _add_episode_input_columns(
    config_builder: Any,
    dd: Any,
    *,
    locale: str,
    assets_dir: Path | None,
    probe_mix: dict[str, float],
    seed_dataset_path: Path | None,
    match_persona_language: bool,
    drop_persona: bool,
) -> Path | None:
    """Install the one canonical persona, probe, theme and seed-table sampler graph.

    Returns the seed table it attaches, or ``None`` when no probe in the mix reads one.
    """
    persona_locale = persona_dataset_locale(locale, datasets_dir=DEFAULT_PERSONA_DATASETS_DIR)
    unknown = [key for key in probe_mix if key not in set(known_probes())]
    if unknown:
        raise ConfigError(f"Unknown probe_type(s) in probe_mix: {unknown}. Registered: {sorted(known_probes())}.")
    seed_path = resolve_seed_dataset_for_mix(probe_mix, assets_dir, seed_dataset_path)
    config_builder.add_column(
        dd.SamplerColumnConfig(
            name="persona",
            drop=drop_persona,
            sampler_type=dd.SamplerType.PERSON,
            params=persona_sampler_params(
                dd,
                persona_locale,
                locale,
                match_language=match_persona_language,
            ),
        )
    )
    _add_persona_expressions(config_builder, dd, persona_locale)
    config_builder.add_column(
        dd.SamplerColumnConfig(
            name="probe_type",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(values=list(probe_mix), weights=list(probe_mix.values())),
        )
    )
    themes = {probe: _probe_themes(probe, locale, assets_dir) for probe in probe_mix}
    if seed_path is not None:
        _wire_seed_dataset(config_builder, dd, seed_path)
    config_builder.add_column(
        dd.SamplerColumnConfig(
            name="theme",
            sampler_type=dd.SamplerType.SUBCATEGORY,
            params=dd.SubcategorySamplerParams(category="probe_type", values=themes),
        )
    )
    return seed_path


def _sample_persona_rows(
    *,
    persona_locale: str,
    conversation_locale: str,
    num_rows: int,
    models: ModelsConfig,
    match_persona_language: bool = False,
):
    """Sample ``num_rows`` persona + expression rows once for a ``(persona_locale, filter)`` group."""
    import data_designer.config as dd
    from data_designer.interface import DataDesigner

    designer = DataDesigner(**to_data_designer_kwargs(models))
    _set_run_config(designer, dd)
    builder = dd.DataDesignerConfigBuilder()
    builder.add_column(
        dd.SamplerColumnConfig(
            name="persona",
            drop=False,
            sampler_type=dd.SamplerType.PERSON,
            params=persona_sampler_params(
                dd,
                persona_locale,
                conversation_locale,
                match_language=match_persona_language,
            ),
        )
    )
    _add_persona_expressions(builder, dd, persona_locale)
    return designer.preview(builder, num_records=num_rows).dataset


def materialize_episode_inputs(
    *,
    locale: str,
    num_rows: int,
    models: ModelsConfig,
    probe_mix: dict[str, float],
    assets_dir: Path | None = None,
    random_seed: int | None = None,
    seed_dataset_path: Path | None = None,
    match_persona_language: bool = False,
    max_turns: int = 5,
    max_assistant_attempts: int = 1,
    assistant_judge: bool = True,
    store_reasoning: bool = True,
    probe_options: Mapping[str, Mapping[str, Any]] | None = None,
    sampled_personas: Any = None,
) -> list[dict[str, Any]]:
    """Materialize fully resolved simulator rows without model calls.

    When ``sampled_personas`` is provided (a DataFrame holding ``persona`` and
    projected ``persona_*`` columns from :func:`_sample_persona_rows`), skips
    re-opening the persona Parquet dataset and samples only probe, theme, and
    optional seed-table columns before constructing each episode.
    """
    import data_designer.config as dd
    import pandas as pd
    from data_designer.interface import DataDesigner

    from usersim.engine.core.episode_input import construct_probe_episode

    designer = DataDesigner(**to_data_designer_kwargs(models))
    _set_run_config(designer, dd)
    builder = dd.DataDesignerConfigBuilder()
    if sampled_personas is None:
        seed_path = _add_episode_input_columns(
            builder,
            dd,
            locale=locale,
            assets_dir=assets_dir,
            probe_mix=probe_mix,
            seed_dataset_path=seed_dataset_path,
            match_persona_language=match_persona_language,
            drop_persona=False,
        )
        sampled = designer.preview(builder, num_records=num_rows).dataset
    else:
        unknown = [key for key in probe_mix if key not in set(known_probes())]
        if unknown:
            raise ConfigError(f"Unknown probe_type(s) in probe_mix: {unknown}. Registered: {sorted(known_probes())}.")
        seed_path = resolve_seed_dataset_for_mix(probe_mix, assets_dir, seed_dataset_path)
        builder.add_column(
            dd.SamplerColumnConfig(
                name="probe_type",
                sampler_type=dd.SamplerType.CATEGORY,
                params=dd.CategorySamplerParams(values=list(probe_mix), weights=list(probe_mix.values())),
            )
        )
        themes = {probe: _probe_themes(probe, locale, assets_dir) for probe in probe_mix}
        if seed_path is not None:
            _wire_seed_dataset(builder, dd, seed_path)
        builder.add_column(
            dd.SamplerColumnConfig(
                name="theme",
                sampler_type=dd.SamplerType.SUBCATEGORY,
                params=dd.SubcategorySamplerParams(category="probe_type", values=themes),
            )
        )
        probe_sampled = designer.preview(builder, num_records=num_rows).dataset
        if probe_sampled is None:
            sampled = None
        else:
            sampled = pd.concat(
                [sampled_personas.reset_index(drop=True), probe_sampled.reset_index(drop=True)],
                axis=1,
            )
    config = simulator_config(
        locale=locale,
        models=models,
        assets_dir=assets_dir,
        max_turns=max_turns,
        max_assistant_attempts=max_assistant_attempts,
        assistant_judge=assistant_judge,
        store_reasoning=store_reasoning,
        random_seed=random_seed,
        probe_options=probe_options,
        probes=list(probe_mix),
        seed_dataset_columns=seed_dataset_columns(seed_path) if seed_path is not None else (),
    )
    model_identities = {spec.alias: SimpleNamespace(model_name=spec.model) for spec in models.models}
    if sampled is None:
        return []
    # ``usersim_config`` rides on the materialized row only. It is what lets a
    # host restore the episode with ProbeEpisodeRuntime.from_resolved_row; the
    # simulator's own trajectory rows do not repeat it.
    config_snapshot = config.model_dump(mode="json")
    # Parquet cannot hold an empty mapping or list, and the config's defaults
    # restore them.
    for key in ("probe_options", "seed_dataset_columns"):
        if not config_snapshot[key]:
            del config_snapshot[key]
    rows: list[dict[str, Any]] = []
    for row in sampled.to_dict(orient="records"):
        resolved = construct_probe_episode(row, config=config, models=model_identities).preamble.to_row()
        resolved["usersim_config"] = deepcopy(config_snapshot)
        rows.append(resolved)
    return rows


def build_inputs_builder(
    *,
    models: ModelsConfig,
    config: Any,
    rows: list[dict[str, Any]],
    seed_parquet_path: Path | None = None,
    scope_model_configs: bool = True,
):
    """Build a standalone ``DataDesignerConfigBuilder`` for stored episode rows.

    When ``seed_parquet_path`` is provided, writes the prepared seed table to
    that path and attaches a serializable ``LocalFileSeedSource`` (required for
    ``write_config`` and Data Designer Slurm). Otherwise uses an in-memory
    ``DataFrameSeedSource``.
    """
    import data_designer.config as dd
    import pandas as pd

    from usersim.engine.config import simulator_model_aliases
    from usersim.engine.core.episode_input import EPISODE_INPUT_COLUMN
    from usersim.engine.core.storage import write_parquet_file

    def _text(value: Any) -> str:
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)

    seed = pd.DataFrame(
        [
            {
                config.persona_column: _text(row[config.persona_column]),
                config.probe_type_column: str(row[config.probe_type_column]),
                config.theme_column: _text(row.get(config.theme_column, "")),
                EPISODE_INPUT_COLUMN: json.dumps(
                    {key: value for key, value in row.items() if key != "usersim_config"}, ensure_ascii=False
                ),
            }
            for row in rows
        ]
    )
    aliases = simulator_model_aliases(config, models.aliases()) if scope_model_configs else None
    model_configs = to_model_configs(models) if aliases is None else to_model_configs(models, aliases=aliases)
    config_builder = dd.DataDesignerConfigBuilder(model_configs=model_configs)
    if seed_parquet_path is not None:
        resolved_seed = Path(seed_parquet_path).resolve()
        resolved_seed.parent.mkdir(parents=True, exist_ok=True)
        write_parquet_file(seed, resolved_seed)
        config_builder.with_seed_dataset(
            dd.LocalFileSeedSource(path=str(resolved_seed)),
            sampling_strategy=dd.SamplingStrategy.ORDERED,
        )
    else:
        config_builder.with_seed_dataset(dd.DataFrameSeedSource(df=seed))
    config_builder.add_column(config)
    return config_builder


def build_inputs_config_builder(
    *,
    models: ModelsConfig,
    config: Any,
    rows: list[dict[str, Any]],
):
    """Build a Data Designer pipeline that runs stored episode rows as they are.

    Each row becomes one seed row: the columns the simulator column requires
    (``persona``, ``probe_type``, ``theme``), plus the whole stored row as JSON
    in ``EPISODE_INPUT_COLUMN``, which the generator unpacks before the probe
    is built, so every value keeps the type it was stored with. ``config`` is
    the simulator column, restored from the rows' ``usersim_config``.

    Returns ``(data_designer, config_builder)``, like
    :func:`build_simulator_config_builder`.
    """
    import data_designer.config as dd
    from data_designer.interface import DataDesigner

    data_designer = DataDesigner(**to_data_designer_kwargs(models))
    _set_run_config(data_designer, dd)
    config_builder = build_inputs_builder(
        models=models,
        config=config,
        rows=rows,
        scope_model_configs=False,
    )
    return data_designer, config_builder


def build_evaluator_builder(
    *,
    models: ModelsConfig,
    trajectory_parquet: Path,
    judges: list[dict[str, Any]] | None = None,
    axes: list[str] | None = None,
    scorers: list[str] | None = None,
    skip_if_existing: bool = True,
    output_column: str = "assistant_eval",
    prompt_version: str = EVAL_PROMPT_VERSION,
    scope_model_configs: bool = True,
):
    """Build a standalone ``DataDesignerConfigBuilder`` for the trajectory evaluator.

    Suitable for exporting ``builder.yaml`` or submitting to Data Designer Slurm.
    When ``scope_model_configs`` is True, includes only the judge aliases declared
    on the evaluator column.
    """
    if judges is None:
        judges = [{"alias": "evaluator_model"}]
    import data_designer.config as dd

    from usersim.engine.evaluator.config import (
        JudgeSpecConfig,
        TrajectoryEvaluatorConfig,
    )

    judge_specs = [JudgeSpecConfig(**j) for j in judges]
    eval_cfg = TrajectoryEvaluatorConfig(
        name=output_column,
        judges=judge_specs,
        axes=axes,
        scorers=scorers or [],
        skip_if_existing=skip_if_existing,
        prompt_version=prompt_version,
    )
    aliases = eval_cfg.get_model_aliases() if scope_model_configs else None
    model_configs = to_model_configs(models) if aliases is None else to_model_configs(models, aliases=aliases)
    config_builder = dd.DataDesignerConfigBuilder(model_configs=model_configs)
    config_builder.with_seed_dataset(
        dd.LocalFileSeedSource(path=str(Path(trajectory_parquet).resolve())),
        sampling_strategy=dd.SamplingStrategy.ORDERED,
    )
    _warn_on_undispatched_scorers(scorers or [])
    config_builder.add_column(eval_cfg)
    return config_builder


def build_evaluator_config_builder(
    *,
    models: ModelsConfig,
    trajectory_parquet: Path,
    judges: list[dict[str, Any]] | None = None,
    axes: list[str] | None = None,
    scorers: list[str] | None = None,
    skip_if_existing: bool = True,
    output_column: str = "assistant_eval",
    prompt_version: str = EVAL_PROMPT_VERSION,
):
    """Build a Data Designer ConfigBuilder for the trajectory evaluator.

    The trajectory parquet feeds in as the seed dataset; the evaluator
    plugin reads ``conversation_messages`` + ``simulation_outcome`` per
    row and emits a single wide JSON cell named ``output_column``.

    ``judges`` is a list of dicts shaped like::

        [{"alias": "evaluator_model"}, {"alias": "evaluator_secondary", "family": "anthropic"}]

    matching ``JudgeSpecConfig``. Defaults to a single-judge ensemble
    keyed on the ``evaluator_model`` alias — which is what
    ``REQUIRED_EVALUATOR_ALIASES`` guarantees is present in the
    ``ModelsConfig``. Pass an explicit list for a multi-judge ensemble;
    it must span at least two model families. ``axes`` defaults to the
    universal set; ``scorers`` defaults to the empty list (opt in per probe).
    """
    if judges is None:
        judges = [{"alias": "evaluator_model"}]
    import data_designer.config as dd
    from data_designer.interface import DataDesigner

    from usersim.engine.evaluator.config import (
        JudgeSpecConfig,
        TrajectoryEvaluatorConfig,
    )

    dd_kwargs = to_data_designer_kwargs(models)
    data_designer = DataDesigner(**dd_kwargs)
    _set_run_config(data_designer, dd)
    config_builder = dd.DataDesignerConfigBuilder(model_configs=to_model_configs(models))

    config_builder.with_seed_dataset(
        dd.LocalFileSeedSource(path=str(Path(trajectory_parquet).resolve())),
        sampling_strategy=dd.SamplingStrategy.ORDERED,
    )

    judge_specs = [JudgeSpecConfig(**j) for j in judges]
    _warn_on_undispatched_scorers(scorers or [])

    config_builder.add_column(
        TrajectoryEvaluatorConfig(
            name=output_column,
            judges=judge_specs,
            axes=axes,
            scorers=scorers or [],
            skip_if_existing=skip_if_existing,
            prompt_version=prompt_version,
        )
    )

    return data_designer, config_builder


def _warn_on_undispatched_scorers(scorers: list[str]) -> None:
    """Say so when the run cannot possibly score some capability.

    The evaluator dispatches exactly the scorers it is handed and keys off nothing
    else -- not the probe, not the row. A capability whose scorer is absent finds no
    evidence, which is indistinguishable from "the model was never tested": the cell
    reads Untested with n=0. That is how the 11 financial_services capabilities came
    back empty across a 13-locale run while the scorer sat registered and correct.
    Warn rather than raise, because scoring a subset on purpose is legitimate.
    """
    try:
        from usersim.taxonomy.capabilities import capabilities_missing_scorer
    except ImportError:  # reporting is not a dependency of the plugin distribution
        return
    missing = capabilities_missing_scorer(scorers)
    if not missing:
        return
    affected = sum(len(ids) for ids in missing.values())
    if not scorers:
        # Dispatching nothing is unambiguous, so say it once instead of once per
        # scorer -- a warning that fires ten times on a deliberate choice is noise
        # people learn to scroll past, which is how the real one gets missed.
        logger.warning(
            "no scorers dispatched, so all %d capabilit%s needing one will render as Untested (n=0).",
            affected,
            "y" if affected == 1 else "ies",
        )
        return
    for scorer, ids in missing.items():
        shown = ", ".join(ids[:5]) + (f", +{len(ids) - 5} more" if len(ids) > 5 else "")
        logger.warning(
            "scorer %r is not in this run's scorer list, so %d capabilit%s will "
            "render as Untested (n=0) rather than scored: %s. Add it to --scorers "
            "(notebook: SCORERS) to measure %s.",
            scorer,
            len(ids),
            "y" if len(ids) == 1 else "ies",
            shown,
            "it" if len(ids) == 1 else "them",
        )


def sample_trajectories(
    df,
    *,
    mode: str,
    n: int | None = None,
    seed: int = 42,
):
    """Coverage-aware sampler for the trajectory-evaluator's seed dataset.

    Modes:

    - ``"full"``             — pass-through; return the input df unchanged.
    - ``"per_locale"``       — sample ``min(n, |group|)`` rows per ``locale``.
    - ``"per_locale_probe"`` — sample ``min(n, |group|)`` rows per
      ``(locale, probe_family)`` pair.
    - ``"matched_pair"``     — restrict to the ``sov_ai_multilingual_parity``
      probe and keep the first ``n`` ``query_id`` values (every row sharing
      one of those query_ids comes through, preserving cross-locale matched
      pairs for the parity scorer).

    ``n=None`` (the default) means "no cap": ``per_locale`` /
    ``per_locale_probe`` return every row in each group (functionally
    equivalent to ``mode="full"``); ``matched_pair`` keeps every
    ``query_id`` in the parity probe.

    Stable across runs at fixed ``seed`` (the per-group ``DataFrame.sample``
    calls are seeded; the ``"matched_pair"`` mode is deterministic by
    sorted-query_id selection).
    """
    import pandas as pd

    def _take(group):
        return group if n is None else group.sample(n=min(n, len(group)), random_state=seed)

    if mode == "full":
        return df
    if mode == "per_locale":
        return pd.concat([_take(g) for _, g in df.groupby("locale", sort=True)]).sort_index()
    if mode == "per_locale_probe":
        return pd.concat([_take(g) for _, g in df.groupby(["locale", "probe_family"], sort=True)]).sort_index()
    if mode == "matched_pair":
        parity = df[df["probe_family"].astype(str) == "sov_ai_multilingual_parity"]
        all_ids = sorted(parity["query_id"].dropna().astype(str).unique())
        query_ids = all_ids if n is None else all_ids[:n]
        return parity[parity["query_id"].astype(str).isin(query_ids)].sort_index()
    raise ValueError(f"Unknown sample mode {mode!r}")


def evaluate_dataframe(
    df,
    *,
    models: ModelsConfig,
    scorers: list[str],
    judges: list[dict[str, Any]] | None = None,
    axes: list[str] | None = None,
    prompt_version: str = EVAL_PROMPT_VERSION,
    eval_column: str = "assistant_eval",
    skip_if_existing: bool = True,
):
    """Run the trajectory evaluator over ``df`` and return a clean DataFrame.

    Encapsulates the temp-parquet seed-source dance that DataDesigner's
    ``LocalFileSeedSource`` requires (it reads from a path, not a
    DataFrame). ``judges`` defaults to a single-judge ensemble keyed on
    the ``evaluator_model`` alias; pass an explicit list for a
    multi-judge ensemble. Three details callers rely on:

    - Temp-parquet prefix ``usersim_eval_seed_`` (so log filtering and
      cleanup hooks that key on this prefix keep working).
    - ``result.load_dataset().reset_index(drop=True)`` — DataDesigner
      returns a non-default index that breaks downstream joins if not
      reset.
    - Backfills ``trajectory_id`` / ``locale`` / ``probe_family`` on rows
      where DataDesigner's output dropped seed columns (some scorer paths
      project away the seed columns; the dashboard's join needs them).
    """
    import tempfile
    from pathlib import Path as _Path

    import pandas as pd  # noqa: F401  -- imported for clarity at the call site

    if judges is None:
        judges = [{"alias": "evaluator_model"}]

    tmp = tempfile.NamedTemporaryFile(suffix=".parquet", delete=False, prefix="usersim_eval_seed_")
    tmp.close()
    seed_path = _Path(tmp.name)
    try:
        df.to_parquet(seed_path, index=False)
        data_designer, builder = build_evaluator_config_builder(
            models=models,
            trajectory_parquet=seed_path,
            judges=judges,
            axes=axes,
            scorers=scorers,
            skip_if_existing=skip_if_existing,
            output_column=eval_column,
            prompt_version=prompt_version,
        )
        result = data_designer.create(builder, num_records=len(df))
        eval_df = result.load_dataset().reset_index(drop=True)
    finally:
        if seed_path.exists():
            seed_path.unlink()

    key_cols = ["trajectory_id", "locale", "probe_family"]
    source = df.reset_index(drop=True)
    for col in key_cols:
        if col not in eval_df.columns and col in source.columns:
            eval_df[col] = source[col]
    return eval_df


def _add_persona_expressions(config_builder, dd, persona_locale: str) -> None:
    """Add the seven persona-* expression columns shared by the notebook.

    ``persona_locale`` is the persona dataset's locale; it sets the name order.
    """
    config_builder.add_column(
        dd.ExpressionColumnConfig(name="persona_name", expr=persona_name_template(persona_locale))
    )
    config_builder.add_column(dd.ExpressionColumnConfig(name="persona_age", expr="{{ persona.age }}"))
    # ``persona_sex`` was added after the original 7-column projection
    # so existing parquets won't have it. The preview defends against
    # that with a None fallback. Coerced to lowercase string so
    # downstream filters / stratifications get a stable vocabulary
    # (Nemotron-Personas already ships ``"female"`` / ``"male"`` but
    # locale extensions may surface other values; lowercase + str()
    # keeps the column predictable). Trailing ``'-'`` fallback is
    # the same defence as ``persona_city`` / ``persona_region``: DD
    # rejects empty-string template renders, so a locale persona
    # missing the ``sex`` field would crash mid-batch otherwise.
    # The preview's ``_format_summary_sex`` treats ``"-"`` like any
    # other string value (no special "missing" rendering).
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="persona_sex",
            expr="{{ ((persona.sex or '-') | string | lower) }}",
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="persona_age_bin",
            expr=(
                "{% if persona.age < 25 %}18-24"
                "{% elif persona.age < 35 %}25-34"
                "{% elif persona.age < 45 %}35-44"
                "{% elif persona.age < 55 %}45-54"
                "{% elif persona.age < 65 %}55-64"
                "{% else %}65+{% endif %}"
            ),
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(name="persona_education_level", expr="{{ persona.education_level }}")
    )
    config_builder.add_column(dd.ExpressionColumnConfig(name="persona_occupation", expr="{{ persona.occupation }}"))
    # Location fields. The Nemotron-Personas dataset has a uniform
    # schema across every shipped locale — ``city`` / ``region`` /
    # ``district`` / ``country`` (verified by inspecting
    # ``~/.data-designer/managed-assets/datasets/<locale>.parquet``).
    # What VARIES is which fields are populated:
    #
    #   - ``en_US``: city + region (state code) + district (county)
    #     + country
    #   - ``en_SG``: district (subzone, e.g. "Bukit Panjang") +
    #     country only — city-state, no city / region
    #   - ``fr_FR``, ``ja_JP``, ``pt_BR``, ``en_IN``,
    #     ``hi_Deva_IN``: district (city-equivalent) + region
    #     (state-equivalent) + country — city always null
    #   - ``en_GB``: district (local authority) + region (English
    #     region, or Scotland / Wales / Northern Ireland) + country
    #   - ``de_DE``: district (Kreis or kreisfreie Stadt) + region
    #     (Land) + country
    #
    # ``persona_location`` projects the four fields in small→large
    # order, deduped + truthy-filtered, producing strings like:
    #
    #   - en_US:      "Aiea, Honolulu County, HI, USA"
    #   - en_SG:      "Bukit Panjang, Singapore"
    #   - fr_FR:      "Iffendic, Ille-et-Vilaine, France"
    #   - ja_JP:      "関東地方, 東京都, 日本"
    #   - en_IN:      "Raipur, Chhattisgarh, India"
    #   - en_GB:      "Wandsworth, London, United Kingdom"
    #   - de_DE:      "Minden-Lübbecke, Nordrhein-Westfalen, Deutschland"
    #
    # ``persona_country`` is a separate single-field projection for
    # downstream stratification (analysis.py / cohort reports) where
    # joining on the full Location string is too granular.
    #
    # The explicit branchy template avoids broader Jinja filters such
    # as ``select`` / ``unique`` / ``join`` so serialized configs can
    # run under a client-controlled Data Designer run config.
    # It still skips missing values and adjacent duplicate location
    # fields, then falls back to ``'-'`` to satisfy DD's no-empty-render
    # constraint.
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="persona_location",
            expr=(
                "{% if persona.city %}{{ persona.city }}{% endif %}"
                "{% if persona.district and persona.district != persona.city %}"
                "{% if persona.city %}, {% endif %}{{ persona.district }}{% endif %}"
                "{% if persona.region and persona.region != persona.city "
                "and persona.region != persona.district %}"
                "{% if persona.city or (persona.district and persona.district != persona.city) %}, {% endif %}"
                "{{ persona.region }}{% endif %}"
                "{% if persona.country and persona.country != persona.city "
                "and persona.country != persona.district and persona.country != persona.region %}"
                "{% if persona.city or (persona.district and persona.district != persona.city) "
                "or (persona.region and persona.region != persona.city and persona.region != persona.district) %}, {% endif %}"
                "{{ persona.country }}{% endif %}"
                "{% if not (persona.city or persona.district or persona.region or persona.country) %}-{% endif %}"
            ),
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="persona_country",
            expr="{{ persona.country or '-' }}",
        )
    )
