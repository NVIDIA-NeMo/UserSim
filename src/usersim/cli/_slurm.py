# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI helpers for Data Designer Slurm export, submission, polling, and import."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import shutil
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from usersim.cli._persona_language import persona_datasets_dir
from usersim.cli._pipeline import (
    build_evaluator_builder,
    build_inputs_builder,
    build_simulator_builder,
    clear_seed_columns_of_other_probes,
    resolve_seed_dataset_for_mix,
    simulator_config,
)
from usersim.engine.core.backends import ExecutionBackend, JobHandle, JobSpec, JobStatus
from usersim.engine.core.manifest import write_simulator_manifest
from usersim.engine.core.slurm import read_slurm_batch, read_slurm_output
from usersim.engine.core.storage import (
    LEGACY_RUN_ID,
    json_text_columns,
    publish_new_run,
    run_started_at,
    run_subroot,
    run_write_lock,
    sampled_run_to_resume,
    save_sampled_rows,
    write_locale_partition,
    write_partitioned_dataset,
)
from usersim.engine.errors import ConfigError

logger = logging.getLogger("usersim.cli.slurm")

#: Dot-prefixed folder under ``--out`` for Slurm batch manifests (ignored by PyArrow/storage).
SLURM_BATCHES_DIR = ".slurm_batches"
#: Dot-prefixed folder under ``--out`` for persistent Slurm seed Parquets.
SLURM_SEEDS_DIR = ".slurm_seeds"


def local_deployment_aliases(slurm_config: Path | None) -> set[str]:
    """Return ``deployments[*].model_alias`` declared in ``slurm_config``, if readable."""
    if slurm_config is None:
        return set()
    try:
        path = Path(slurm_config)
        text = path.read_text(encoding="utf-8")
        raw = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    except Exception:
        return set()
    if not isinstance(raw, Mapping):
        return set()
    deployments = raw.get("deployments")
    if not isinstance(deployments, list):
        return set()
    return {
        str(item["model_alias"])
        for item in deployments
        if isinstance(item, Mapping) and isinstance(item.get("model_alias"), str) and item["model_alias"]
    }


def resolve_backend_name(args: argparse.Namespace) -> str:
    """Resolve the execution backend from CLI flags, failing closed on conflicts."""
    explicit = getattr(args, "backend", None)
    has_slurm_config = getattr(args, "slurm_config", None) is not None
    if explicit is None:
        return "slurm" if has_slurm_config else "local"
    if has_slurm_config and explicit != "slurm":
        raise SystemExit(
            f"--slurm-config cannot be combined with --backend {explicit!r}; omit --backend or pass --backend slurm"
        )
    return str(explicit)


def add_slurm_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_backend: bool = False,
    include_import: bool = True,
) -> None:
    """Register shared Data Designer Slurm and builder export/import flags on ``parser``."""
    if include_backend:
        from usersim.engine.core.backends import known_backends

        parser.add_argument(
            "--backend",
            choices=known_backends(),
            default=None,
            help="Where the run executes (default: slurm when --slurm-config is given, else local).",
        )
    parser.add_argument(
        "--slurm-config",
        type=Path,
        default=None,
        help=(
            "Slurm run template (.yaml or .json); implies --backend slurm. Supplies deployments, "
            "client CPUs, submission settings, array_tasks, and invocation knobs."
        ),
    )
    parser.add_argument(
        "--slurm-profile",
        type=Path,
        default=None,
        help="Path to the Data Designer Slurm profile catalog (overrides DATA_DESIGNER_SLURM_PROFILE_FILE).",
    )
    parser.add_argument(
        "--slurm-cluster",
        type=str,
        default=None,
        help="Cluster name inside the Data Designer Slurm profile catalog.",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="When using a remote execution backend, poll until completion and import outputs into --out.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=15.0,
        help="Seconds between backend status polls when --wait is set (default: 15).",
    )
    parser.add_argument(
        "--export-builder",
        type=Path,
        default=None,
        help=(
            "Write a standalone Data Designer builder config (.yaml or .json) with only the "
            "model aliases this run uses, and exit without calling any model."
        ),
    )
    if include_import:
        parser.add_argument(
            "--import-slurm",
            type=Path,
            default=None,
            help=(
                "Import a completed Data Designer Slurm batch manifest (.json), managed run "
                "directory, merge-output directory, or Parquet file into User Sim's store at --out."
            ),
        )


def _custom_provider_dicts(models: Any) -> list[dict[str, Any]]:
    return [dataclasses.asdict(provider) for provider in getattr(models, "providers", ()) or ()]


def _default_managed_assets_root() -> str | None:
    try:
        datasets = persona_datasets_dir()
    except Exception:
        return None
    root = datasets.parent
    return str(root) if root.is_dir() else None


def write_slurm_batch_manifest(
    handle: JobHandle,
    *,
    out: Path,
    kind: str,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Persist a non-secret batch manifest under ``<out>/.slurm_batches/`` for async import."""
    batches_dir = Path(out).resolve() / SLURM_BATCHES_DIR
    batches_dir.mkdir(parents=True, exist_ok=True)
    batch_id = f"{kind}_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    runs = [{k: v for k, v in item.items() if k != "batch_script"} for item in (handle.detail.get("runs") or ())]
    payload: dict[str, Any] = {
        "schema_version": 1,
        "batch_id": batch_id,
        "kind": kind,
        "profile_file": handle.detail.get("profile_file"),
        "cluster": handle.detail.get("cluster"),
        "max_concurrent": handle.detail.get("max_concurrent"),
        "runs": runs,
        "metadata": dict(metadata or {}),
    }
    manifest_path = batches_dir / f"{batch_id}.json"
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return manifest_path


def export_simulator_builder(
    *,
    export_path: Path,
    locales: Sequence[str],
    models: Any,
    probe_mix: dict[str, float],
    assets_dir: Path | None,
    seed_dataset_path: Path | None,
    match_persona_language: bool,
    max_turns: int,
    max_assistant_attempts: int,
    assistant_judge: bool,
    store_reasoning: bool,
    random_seed: int | None,
    probe_options: Mapping[str, Mapping[str, Any]],
) -> int:
    """Write a standalone Data Designer simulator ``builder.yaml`` / ``builder.json``."""
    if len(locales) != 1:
        raise ConfigError(
            f"--export-builder writes one locale per builder config; got {len(locales)} locales ({list(locales)}). "
            "Pass a single --locale."
        )
    locale = locales[0]
    builder, seed_path = build_simulator_builder(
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
        random_seed=random_seed,
        probe_options=probe_options,
        scope_model_configs=True,
    )
    out = Path(export_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    builder.write_config(out)
    aliases = [cfg.alias for cfg in builder.model_configs]
    print(f"wrote simulator builder config to {out}")
    print(f"  locale:        {locale}")
    print(f"  model aliases: {', '.join(aliases)}")
    if seed_path is not None:
        print(f"  seed dataset:  {seed_path}")
    print(
        f"\nNext step: reference {out.name} from a Data Designer Slurm run.yaml and run\n"
        f"  data-designer slurm execute run.yaml --dry-run"
    )
    return 0


def export_inputs_builder(
    *,
    export_path: Path,
    inputs: Any,
    models: Any,
) -> int:
    """Write a standalone Data Designer ``builder.yaml`` / ``builder.json`` for stored ``--inputs`` rows."""
    from usersim.cli._inputs import _column_config

    locales = sorted({str(row["usersim_config"]["locale"]) for row in inputs.rows})
    out = Path(export_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    seed_parquet = out.with_name(f"{out.stem}_seed.parquet")
    builder = build_inputs_builder(
        models=models,
        config=_column_config(inputs, locales[0], models),
        rows=inputs.rows,
        seed_parquet_path=seed_parquet,
        scope_model_configs=True,
    )
    builder.write_config(out)
    aliases = [cfg.alias for cfg in builder.model_configs]
    print(f"wrote inputs simulator builder config to {out}")
    print(f"  locales:       {', '.join(locales)}")
    print(f"  rows:          {len(inputs.rows)}")
    print(f"  seed parquet:  {seed_parquet}")
    print(f"  model aliases: {', '.join(aliases)}")
    print(
        f"\nNext step: reference {out.name} from a Data Designer Slurm run.yaml and run\n"
        f"  data-designer slurm execute run.yaml --dry-run"
    )
    return 0


def export_evaluator_builder(
    *,
    export_path: Path,
    models: Any,
    trajectory_parquet: Path,
    judges: list[dict[str, Any]],
    axes: list[str] | None,
    scorers: list[str],
    skip_if_existing: bool,
    output_column: str,
    prompt_version: str,
) -> int:
    """Write a standalone Data Designer evaluator ``builder.yaml`` / ``builder.json``."""
    builder = build_evaluator_builder(
        models=models,
        trajectory_parquet=trajectory_parquet,
        judges=judges,
        axes=axes,
        scorers=scorers,
        skip_if_existing=skip_if_existing,
        output_column=output_column,
        prompt_version=prompt_version,
        scope_model_configs=True,
    )
    out = Path(export_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    builder.write_config(out)
    aliases = [cfg.alias for cfg in builder.model_configs]
    print(f"wrote evaluator builder config to {out}")
    print(f"  seed parquet:  {trajectory_parquet.resolve()}")
    print(f"  model aliases: {', '.join(aliases)}")
    print(
        f"\nNext step: reference {out.name} from a Data Designer Slurm run.yaml and run\n"
        f"  data-designer slurm execute run.yaml --dry-run"
    )
    return 0


def _batch_metadata_if_json(source_paths: Sequence[str | Path]) -> dict[str, Any]:
    if len(source_paths) == 1:
        p = Path(source_paths[0])
        if p.is_file() and p.suffix == ".json":
            return dict(read_slurm_batch(p).get("metadata") or {})
    return {}


def import_slurm_trajectories(
    source_paths: Sequence[str | Path],
    *,
    out: Path,
    models: Any,
    models_path: Path | None,
    probe_mix: dict[str, float] | None = None,
    assets_dir: Path | None = None,
    seed_dataset_path: Path | None = None,
    max_turns: int | None = None,
    max_assistant_attempts: int | None = None,
    assistant_judge: bool | None = None,
    store_reasoning: bool | None = None,
    random_seed: int | None = None,
    probe_options: Mapping[str, Mapping[str, Any]] | None = None,
    skip_existing: bool = True,
    panel_path: Path | None = None,
    trajectories_requested: Mapping[str, int] | None = None,
    source_invocation: str | None = None,
) -> tuple[str | None, int, Path | None]:
    """Import one or more Data Designer Slurm outputs into User Sim's trajectory store.

    Reads each source through :func:`~usersim.engine.core.slurm.read_slurm_output`,
    clears unrelated seed-table columns, writes Hive-partitioned trajectory files
    under ``out/run=<id>/``, and records ``_manifest.json`` with ``source.kind="slurm"``.
    When importing a batch manifest ``.json``, non-secret settings recorded at
    submission time populate defaults for any omitted keyword argument.
    """
    import pandas as pd

    meta = _batch_metadata_if_json(source_paths)
    if probe_mix is None and isinstance(meta.get("probe_mix"), Mapping):
        probe_mix = {str(k): float(v) for k, v in meta["probe_mix"].items()}
    if assets_dir is None and meta.get("assets_dir"):
        assets_dir = Path(str(meta["assets_dir"]))
    if seed_dataset_path is None and meta.get("seed_dataset_path"):
        seed_dataset_path = Path(str(meta["seed_dataset_path"]))
    if panel_path is None and meta.get("panel_path"):
        panel_path = Path(str(meta["panel_path"]))
    if trajectories_requested is None and isinstance(meta.get("trajectories_requested"), Mapping):
        trajectories_requested = {str(k): int(v) for k, v in meta["trajectories_requested"].items()}
    if not probe_options and isinstance(meta.get("probe_options"), Mapping):
        probe_options = dict(meta["probe_options"])
    resolved_max_turns = max_turns if max_turns is not None else int(meta.get("max_turns", 5))
    resolved_max_attempts = (
        max_assistant_attempts if max_assistant_attempts is not None else int(meta.get("max_assistant_attempts", 1))
    )
    resolved_assistant_judge = (
        assistant_judge if assistant_judge is not None else bool(meta.get("assistant_judge", True))
    )
    resolved_store_reasoning = (
        store_reasoning if store_reasoning is not None else bool(meta.get("store_reasoning", True))
    )
    resolved_random_seed = random_seed if random_seed is not None else meta.get("random_seed")

    started_at = time.time()
    out_root = Path(out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    frames = [read_slurm_output(path) for path in source_paths]
    df = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True, sort=False)
    if df.empty:
        return None, 0, None

    if "locale" not in df.columns or "probe_family" not in df.columns:
        raise ConfigError(
            "Slurm output is missing required trajectory columns ('locale', 'probe_family'); "
            f"found: {sorted(df.columns)}"
        )
    if "trajectory_id" in df.columns:
        df = df.drop_duplicates(subset=["trajectory_id"], keep="first")

    if probe_mix is None:
        counts = df["probe_family"].dropna().astype(str).value_counts()
        total = int(counts.sum())
        probe_mix = {str(probe): int(count) / total for probe, count in counts.items()} if total else {}

    resolved_seed = None
    if probe_mix:
        try:
            resolved_seed = resolve_seed_dataset_for_mix(probe_mix, assets_dir, seed_dataset_path)
            df = clear_seed_columns_of_other_probes(
                df,
                probe_mix=probe_mix,
                assets_dir=assets_dir,
                seed_dataset_path=resolved_seed,
            )
        except ConfigError:
            if seed_dataset_path is not None:
                raise

    run_id = sampled_run_to_resume(out_root) if skip_existing else None
    locales_seen = sorted({str(val) for val in df["locale"].dropna().unique()})
    total_written = 0
    for locale in locales_seen:
        run_id, written = save_sampled_rows(df, out_root, locale=locale, run_id=run_id, started_at=started_at)
        total_written += written

    if total_written == 0 or run_id is None or run_id == LEGACY_RUN_ID:
        return run_id, total_written, None

    sim_cfg = simulator_config(
        locale=locales_seen[0],
        models=models,
        assets_dir=assets_dir,
        max_turns=resolved_max_turns,
        max_assistant_attempts=resolved_max_attempts,
        assistant_judge=resolved_assistant_judge,
        store_reasoning=resolved_store_reasoning,
        random_seed=resolved_random_seed,
        probe_options=probe_options,
        probes=list(probe_mix),
    )
    manifest_written: Path | None = None
    try:
        manifest_written = write_simulator_manifest(
            run_id=run_id,
            started_at_epoch=run_started_at(out_root, run_id) or int(started_at),
            trajectory_root=out_root,
            models_config=models,
            models_config_path=models_path,
            sim_config=sim_cfg,
            locales_requested=locales_seen,
            probe_mix=probe_mix,
            seed_dataset_path=resolved_seed,
            panel_path=panel_path,
            assets_dir=Path(assets_dir).resolve() if assets_dir is not None else None,
            trajectories_requested=trajectories_requested,
            source_kind="slurm",
            source_invocation=source_invocation or f"import:{', '.join(str(p) for p in source_paths)}",
        )
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("failed to write run manifest after Slurm import: %s", exc)
    return run_id, total_written, manifest_written


def import_slurm_inputs(
    source_path: str | Path,
    *,
    out: Path,
    models: Any,
    models_path: Path | None,
    inputs: Any = None,
    skip_existing: bool | None = None,
    source_invocation: str | None = None,
) -> tuple[str | None, int, Path | None]:
    """Import completed Slurm outputs of a stored ``--inputs`` run into User Sim's trajectory store.

    Preserves the exact ``RUN_KIND_STORED`` contract of ``usersim simulate --inputs``:
    rewrites ``input_id`` and ``trajectory_id`` via :func:`~usersim.cli._inputs._as_saved_rows`,
    drops ``_usersim_episode_input`` and ``persona``, saves under ``run_write_lock``
    with the setup fingerprint record, and writes ``_manifest.json`` with ``source.kind="slurm"``.
    """
    from usersim.cli._inputs import (
        INPUT_ID_COLUMN,
        _as_saved_rows,
        _column_config,
        _matching_run,
        _saved_inputs,
        _unsaved,
        load_episode_inputs,
        plan_inputs_run,
        prepare_episode_inputs,
        replay_trajectory_id,
    )

    source = Path(source_path).resolve()
    batch = read_slurm_batch(source) if (source.is_file() and source.suffix == ".json") else None
    meta = dict(batch.get("metadata") or {}) if batch is not None else {}

    if inputs is None:
        inputs_source = meta.get("inputs_source")
        if not inputs_source:
            raise ConfigError(
                f"Slurm batch manifest {source} has kind='simulate-inputs' but no 'inputs_source' in metadata"
            )
        assets_dir = Path(str(meta["assets_dir"])) if meta.get("assets_dir") else None
        inputs = prepare_episode_inputs(load_episode_inputs(inputs_source), assets_dir=assets_dir, source=inputs_source)

    resolved_skip = skip_existing if skip_existing is not None else bool(meta.get("skip_existing", True))
    started_at = time.time()
    out_root = Path(out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    plan = plan_inputs_run(inputs, models, out_root, skip_existing=resolved_skip)
    fingerprint = plan.fingerprint
    record = {**plan.record, "started_at": started_at}
    stored = {row["trajectory_id"]: (row, replay_trajectory_id(row, fingerprint)) for row in inputs.rows}
    json_columns = json_text_columns(inputs.rows)

    raw_df = read_slurm_output(source)
    if raw_df.empty:
        return plan.matching_run, 0, None

    if "trajectory_id" not in raw_df.columns:
        raise ConfigError(f"Slurm --inputs output at {source} is missing 'trajectory_id'")
    unknown_ids = sorted(set(raw_df["trajectory_id"].astype(str)) - set(stored))
    if unknown_ids:
        raise ConfigError(
            f"Slurm --inputs output contains {len(unknown_ids)} trajectory_id(s) absent from {inputs.source}: "
            f"{unknown_ids[:5]}"
        )

    saved_df = _as_saved_rows(raw_df, stored, json_columns)
    run_id: str | None = plan.matching_run
    written = 0
    requested: Counter[str] = Counter()
    for locale, locale_df in saved_df.groupby("locale", sort=True):
        locale_str = str(locale)
        requested[locale_str] += len(locale_df)
        with run_write_lock(out_root):
            target = run_id or (_matching_run(out_root, fingerprint) if resolved_skip else None)
            if target is not None:
                planned = list(zip(locale_df[INPUT_ID_COLUMN].astype(str), locale_df["trajectory_id"].astype(str)))
                todo, _ = _unsaved(planned, _saved_inputs(out_root, target), target)
                locale_df = locale_df[locale_df[INPUT_ID_COLUMN].astype(str).isin(todo)]
                run_id = target
            if locale_df.empty:
                continue
            if target is None:
                run_id = publish_new_run(locale_df, out_root, locale=locale_str, record=record)
            else:
                write_locale_partition(locale_df, out_root, locale=locale_str, run_id=target)
        written += len(locale_df)

    manifest_written: Path | None = None
    if written and run_id is not None:
        probes = Counter(str(row.get("probe_type")) for row, _ in stored.values())
        try:
            manifest_written = write_simulator_manifest(
                run_id=run_id,
                started_at_epoch=run_started_at(out_root, run_id) or int(started_at),
                trajectory_root=out_root,
                models_config=models,
                models_config_path=models_path,
                sim_config=_column_config(inputs, next(iter(requested)), models),
                locales_requested=sorted(requested),
                probe_mix={probe: count / len(stored) for probe, count in sorted(probes.items())},
                panel_path=inputs.source,
                assets_dir=inputs.assets_dir,
                trajectories_requested=dict(requested),
                source_kind="slurm",
                source_invocation=source_invocation or f"import-inputs:{source}",
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("failed to write run manifest after Slurm --inputs import: %s", exc)
    return run_id, written, manifest_written


def import_slurm_evaluations(
    source_path: str | Path,
    *,
    trajectories: Path,
    run_id: str,
    out: Path,
    output_column: str,
    sample_seed: int,
    key_cols: Sequence[str] = ("trajectory_id", "locale", "probe_family"),
    sample_pass: Mapping[str, Any] | None = None,
    report_verdicts: Callable[[Any], bool] | None = None,
) -> int:
    """Import completed Data Designer Slurm evaluation output into User Sim's eval store.

    Accepts a batch manifest ``.json``, a managed run directory, a
    ``merge-output/`` directory, or a ``.parquet`` file. When a shard's output
    omits trajectory key columns, reattaches them from that shard's exact
    ``seed_path`` (when recorded in the batch manifest) or from ``trajectories``.
    """
    import pandas as pd

    from usersim.engine.core.storage import read_partitioned_dataset
    from usersim.reporting.eval_manifest import EVAL_STORE_MANIFEST_FILENAME, record_eval_sample_pass

    source = Path(source_path).resolve()
    batch = read_slurm_batch(source) if (source.is_file() and source.suffix == ".json") else None
    meta = dict(batch.get("metadata") or {}) if batch is not None else {}

    if batch is not None:
        # Validate every shard is complete upfront via read_slurm_output, then
        # reattach any missing key columns per shard against its exact seed file.
        _ = read_slurm_output(source)
        shard_frames = []
        for entry in batch["runs"]:
            shard_df = read_slurm_output(entry["run_dir"]).reset_index(drop=True)
            if output_column not in shard_df.columns:
                raise ConfigError(
                    f"Slurm evaluation shard {entry.get('run_id')} is missing column {output_column!r}; "
                    f"found: {sorted(shard_df.columns)}"
                )
            missing_keys = [col for col in key_cols if col not in shard_df.columns]
            if missing_keys and entry.get("seed_path") and Path(str(entry["seed_path"])).is_file():
                seed_df = pd.read_parquet(entry["seed_path"], columns=list(key_cols)).reset_index(drop=True)
                if len(shard_df) > len(seed_df):
                    raise ConfigError(
                        f"Slurm evaluator shard row count ({len(shard_df)}) exceeds shard seed count ({len(seed_df)})"
                    )
                seed_df = seed_df.head(len(shard_df)).reset_index(drop=True)
                for col in missing_keys:
                    shard_df[col] = seed_df[col]
            shard_frames.append(shard_df)
        df = shard_frames[0] if len(shard_frames) == 1 else pd.concat(shard_frames, ignore_index=True, sort=False)
    else:
        df = read_slurm_output(source).reset_index(drop=True)
        if output_column not in df.columns:
            raise ConfigError(
                f"Slurm evaluation output at {source} is missing column {output_column!r}; found: {sorted(df.columns)}"
            )

    missing_keys = [col for col in key_cols if col not in df.columns]
    if missing_keys:
        fallback_seed = Path(str(meta["seed_parquet"])) if meta.get("seed_parquet") else None
        if fallback_seed is not None and fallback_seed.is_file():
            traj_df = pd.read_parquet(fallback_seed, columns=list(key_cols)).reset_index(drop=True)
        else:
            traj_df = read_partitioned_dataset(trajectories, run=run_id, columns=list(key_cols)).reset_index(drop=True)
        if len(df) > len(traj_df):
            raise ConfigError(
                f"Slurm evaluator row count ({len(df)}) exceeds trajectory row count ({len(traj_df)}); "
                "cannot reattach trajectory keys."
            )
        traj_df = traj_df.head(len(df)).reset_index(drop=True)
        for col in missing_keys:
            df[col] = traj_df[col]

    resolved_sample_pass = dict(
        sample_pass or meta.get("sample_pass") or {"mode": "full", "n": None, "n_total": len(df)}
    )

    out_root = Path(out).resolve()
    eval_run_root = run_subroot(out_root, run_id)
    if eval_run_root.exists():
        shutil.rmtree(eval_run_root)
    eval_run_root.mkdir(parents=True, exist_ok=True)
    write_partitioned_dataset(df, eval_run_root)
    record_eval_sample_pass(
        eval_run_root / EVAL_STORE_MANIFEST_FILENAME,
        run_id=run_id,
        random_seed=sample_seed,
        eval_locales=None,
        n_selected=len(df),
        trajectory_ids=df["trajectory_id"].astype(str).tolist(),
        fresh=True,
        **resolved_sample_pass,
    )
    print(f"wrote {len(df)} evaluator rows to {out_root}")
    if report_verdicts is not None and not report_verdicts(df[output_column]):
        return 1
    print(
        f"\nNext step: render the report\n"
        f"  usersim report --run {run_id} \\\n"
        f"    --trajectories {trajectories} \\\n"
        f"    --evaluations {out_root} --out output/report"
    )
    return 0


def build_simulate_slurm_jobs(
    *,
    locales: Sequence[str],
    row_counts: Mapping[str, int],
    models: Any,
    probe_mix: dict[str, float],
    assets_dir: Path | None,
    seed_dataset_path: Path | None,
    match_persona_language: bool,
    max_turns: int,
    max_assistant_attempts: int,
    assistant_judge: bool,
    store_reasoning: bool,
    random_seed: int | None,
    probe_options: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build per-locale serialized Data Designer builders for ``SlurmBackend``."""
    managed_assets = _default_managed_assets_root()
    jobs: list[dict[str, Any]] = []
    for locale in locales:
        builder, seed_path = build_simulator_builder(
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
            random_seed=random_seed,
            probe_options=probe_options,
            scope_model_configs=True,
        )
        jobs.append(
            {
                "locale": locale,
                "num_records": int(row_counts[locale]),
                "dataset_name": f"usersim-{locale}",
                "builder": builder.get_builder_config().to_dict(),
                "seed_path": str(seed_path) if seed_path is not None else None,
                "managed_assets_path": managed_assets,
            }
        )
    return jobs


def build_inputs_slurm_jobs(
    *,
    by_locale: Mapping[str, Mapping[str, tuple[dict[str, Any], str]]],
    inputs: Any,
    models: Any,
    out: Path,
    seed_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Build a single combined Data Designer builder for stored ``--inputs`` rows across all locales.

    Each stored row carries its own ``locale`` inside ``_usersim_episode_input``,
    which ``construct_episode_preamble`` honors per row. Combining all pending
    locales into one seed table lets ``array_tasks`` partition a multi-locale
    run evenly across ``count`` Slurm shards instead of paying a cold vLLM
    startup per locale.
    """
    from usersim.cli._inputs import _column_config

    seed_root = (
        Path(seed_dir).resolve()
        if seed_dir is not None
        else Path(out).resolve() / SLURM_SEEDS_DIR / f"inputs_{int(time.time())}_{uuid.uuid4().hex[:8]}"
    )
    seed_root.mkdir(parents=True, exist_ok=True)
    locales = sorted(by_locale)
    # Interleave locales round-robin so every array shard gets a balanced mix.
    locale_queues = [[row for row, _ in by_locale[loc].values()] for loc in locales]
    rows: list[dict[str, Any]] = []
    max_len = max((len(q) for q in locale_queues), default=0)
    for idx in range(max_len):
        for queue in locale_queues:
            if idx < len(queue):
                rows.append(queue[idx])

    seed_parquet = seed_root / "inputs_all.parquet"
    builder = build_inputs_builder(
        models=models,
        config=_column_config(inputs, locales[0], models),
        rows=rows,
        seed_parquet_path=seed_parquet,
        scope_model_configs=True,
    )
    return [
        {
            "locale": locales[0] if len(locales) == 1 else None,
            "num_records": len(rows),
            "dataset_name": f"usersim-inputs-{locales[0]}" if len(locales) == 1 else "usersim-inputs-multilocale",
            "builder": builder.get_builder_config().to_dict(),
            "seed_path": str(seed_parquet.resolve()),
            "managed_assets_path": None,
        }
    ]


def execute_backend_job(
    backend: ExecutionBackend,
    spec: JobSpec,
    *,
    out: Path,
    wait: bool,
    poll_interval: float,
    batch_kind: str | None = None,
    batch_metadata: Mapping[str, Any] | None = None,
    on_complete: Callable[[JobHandle, Path | None], int] | None = None,
    next_import_hint: Callable[[JobHandle, Path | None], str] | None = None,
) -> int:
    """Submit ``spec`` to ``backend``, optionally waiting and materializing outputs."""
    handle = backend.submit(spec)
    status = backend.poll(handle)
    if status.error is not None:
        raise status.error

    if handle.detail.get("dry_run"):
        _print_slurm_dry_run(handle)
        return 0

    batch_manifest: Path | None = None
    if backend.name == "slurm" and batch_kind is not None:
        batch_manifest = write_slurm_batch_manifest(handle, out=out, kind=batch_kind, metadata=batch_metadata)

    if not status.done:
        _print_submitted_handle(handle, status, batch_manifest=batch_manifest)
        if not wait:
            if next_import_hint is not None:
                print(next_import_hint(handle, batch_manifest))
            return 0
        status = wait_for_backend_job(backend, handle, poll_interval=poll_interval)
        if status.error is not None:
            raise status.error

    if status.state == "failed":
        if status.exit_code is None:
            logger.error("%s failed on backend %r: %s", spec.name, backend.name, status.message)
            return 1
        if status.message:
            logger.error("%s failed on backend %r: %s", spec.name, backend.name, status.message)
        return status.exit_code

    if backend.name != "local":
        if on_complete is not None:
            return on_complete(handle, batch_manifest)
        backend.fetch(handle, out)
    return status.exit_code or 0


def wait_for_backend_job(
    backend: ExecutionBackend,
    handle: JobHandle,
    *,
    poll_interval: float = 15.0,
    sleep: Callable[[float], None] = time.sleep,
) -> JobStatus:
    """Poll ``backend`` until ``handle`` reaches a terminal state."""
    interval = max(0.1, float(poll_interval))
    last_message = ""
    while True:
        status = backend.poll(handle)
        if status.message and status.message != last_message:
            print(f"  [{backend.name}] {status.state}: {status.message}", flush=True)
            last_message = status.message
        if status.done:
            return status
        sleep(interval)


def _print_slurm_dry_run(handle: JobHandle) -> None:
    runs = handle.detail.get("runs") or ()
    max_conc = handle.detail.get("max_concurrent")
    conc_note = f", max_concurrent={max_conc} via afterany lanes" if max_conc is not None else ""
    print(f"usersim {handle.backend} — dry run ({len(runs)} run(s){conc_note})")
    for idx, item in enumerate(runs):
        locale_tag = f" locale={item['locale']}" if item.get("locale") else ""
        shard_tag = f" shard={item['shard_index'] + 1}/{item['shard_total']}" if item.get("shard_total", 1) > 1 else ""
        lane_tag = ""
        if item.get("lane") is not None:
            dep = f", after=run[{item['depends_on_index']}]" if item.get("depends_on_index") is not None else ""
            lane_tag = f" lane={item['lane']}{dep}"
        print(f"  [{idx}] run_id:  {item['run_id']}{locale_tag}{shard_tag}{lane_tag}")
        print(f"      records:   {item['num_records']} (mode={item.get('sharding_mode', 'single')})")
        print(f"      plan_sha:  {item['plan_sha256']}")
        if idx == 0:
            script = item.get("batch_script") or ""
            directives = [line for line in script.splitlines() if line.startswith("#SBATCH ")]
            if directives:
                print("      directives (first run):")
                for line in directives:
                    print(f"        {line}")


def _print_submitted_handle(
    handle: JobHandle,
    status: JobStatus,
    *,
    batch_manifest: Path | None = None,
) -> None:
    runs = handle.detail.get("runs") or ()
    print(f"submitted to backend {handle.backend!r}: {len(runs)} run(s) ({status.state})", flush=True)
    if batch_manifest is not None:
        print(f"  batch manifest: {batch_manifest}", flush=True)
    profile_args = ""
    if handle.detail.get("profile_file"):
        profile_args += f" --profile-file {handle.detail['profile_file']}"
    if handle.detail.get("cluster"):
        profile_args += f" --cluster {handle.detail['cluster']}"
    shown = runs[:10]
    for item in shown:
        locale_tag = f" [{item['locale']}]" if item.get("locale") else ""
        shard_tag = f" shard {item['shard_index'] + 1}/{item['shard_total']}" if item.get("shard_total", 1) > 1 else ""
        dep_tag = f", afterany:{item['depends_on_job_id']}" if item.get("depends_on_job_id") is not None else ""
        print(
            f"  slurm run{locale_tag}{shard_tag}: {item['run_id']} (job_id={item.get('job_id')}{dep_tag})",
            flush=True,
        )
        print(f"    status: data-designer slurm status {item['run_id']}{profile_args}", flush=True)
        print(f"    dir:    {item['run_dir']}", flush=True)
    if len(runs) > len(shown):
        print(f"  ... and {len(runs) - len(shown)} more run(s) recorded in {batch_manifest}", flush=True)
