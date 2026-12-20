# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Slurm execution backend powered by Data Designer's optional Slurm extension.

Install ``data-designer[slurm]`` alongside ``usersim`` in a shared non-editable
Python environment visible to both the submit host and compute nodes. Base
``usersim`` installations do not require ``data-designer-slurm``; importing
this module succeeds without it, and invoking the backend raises a
:class:`~usersim.engine.errors.ConfigError` explaining how to install it.

**Credentials are never stored on the backend, job spec, or handle.** Call-time
``credentials`` passed to :meth:`SlurmBackend.submit` are merged only into the
transient environment handed to Data Designer Slurm's run service.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from usersim.engine.core.backends import JobHandle, JobSpec, JobState, JobStatus
from usersim.engine.errors import ConfigError

logger = logging.getLogger("usersim.engine.slurm")

#: Prefix for sanitized Slurm run names derived from User Sim job specs.
_DEFAULT_RUN_NAME = "usersim"
_IDENTIFIER_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")

#: Built-in Data Designer column types; any other ``column_type`` in a builder
#: is a plugin column (such as ``conversation-simulator`` or
#: ``trajectory-evaluator``).
_BUILTIN_COLUMN_TYPES = frozenset(
    {
        "custom",
        "embedding",
        "expression",
        "image",
        "llm-code",
        "llm-judge",
        "llm-structured",
        "llm-text",
        "sampler",
        "seed-dataset",
        "validation",
    }
)


def slurm_extension_available() -> bool:
    """Whether ``data-designer[slurm]`` is importable in this environment."""
    return importlib.util.find_spec("data_designer.slurm") is not None


def _require_slurm_modules() -> tuple[Any, Any, Any, Any]:
    """Lazily import Data Designer Slurm service primitives, or raise ``ConfigError``."""
    try:
        from data_designer.slurm.config import DataDesignerSlurmConfig, resolve_profile
        from data_designer.slurm.services import SlurmServiceError, create_slurm_run_service
    except ImportError as exc:
        raise ConfigError(
            "the 'slurm' backend requires Data Designer's optional Slurm extension. "
            'Install it in a shared non-editable Python environment with: pip install "data-designer[slurm]"'
        ) from exc
    return DataDesignerSlurmConfig, resolve_profile, create_slurm_run_service, SlurmServiceError


def _supports_native_plugin_sharding() -> bool:
    """Whether the installed ``data-designer-slurm`` supports plugin columns in native Slurm arrays."""
    try:
        from data_designer.slurm.config.run import ArrayTasksConfig
    except ImportError:
        return False
    return "shardable_plugin_column_types" in getattr(ArrayTasksConfig, "model_fields", {})


def _builder_plugin_column_types(builder_payload: Mapping[str, Any]) -> list[str]:
    """Return unique plugin ``column_type`` names declared in ``builder_payload``."""
    dd_section = builder_payload.get("data_designer", builder_payload)
    columns = dd_section.get("columns") if isinstance(dd_section, Mapping) else None
    if not isinstance(columns, list):
        return []
    found: dict[str, None] = {}
    for col in columns:
        if isinstance(col, Mapping):
            col_type = col.get("column_type")
            if isinstance(col_type, str) and col_type not in _BUILTIN_COLUMN_TYPES:
                found[col_type] = None
    return list(found)


def _builder_uses_shuffled_seed(builder_payload: Mapping[str, Any]) -> bool:
    """Whether ``builder_payload`` configures a seed dataset with ``sampling_strategy == 'shuffle'``."""
    dd_section = builder_payload.get("data_designer", builder_payload)
    seed_cfg = dd_section.get("seed_config") if isinstance(dd_section, Mapping) else None
    return isinstance(seed_cfg, Mapping) and str(seed_cfg.get("sampling_strategy", "")).lower() == "shuffle"


def sanitize_slurm_identifier(value: str, *, fallback: str = _DEFAULT_RUN_NAME) -> str:
    """Turn ``value`` into a valid Data Designer Slurm identifier."""
    cleaned = _IDENTIFIER_UNSAFE.sub("-", value).strip("._-")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"{fallback}-{cleaned}" if cleaned else fallback
    return cleaned[:128]


def load_slurm_template(path: str | Path) -> dict[str, Any]:
    """Load a User Sim Slurm configuration template from YAML or JSON.

    The template carries cluster-portable Slurm intent: ``deployments``,
    ``client``, ``submission``, optional ``invocation`` settings
    (``model_concurrency``, ``resume``, ``run_config``, ``input_bindings``,
    ``mcp_providers``), and optional ``name`` or ``array_tasks``. The
    ``builder`` and per-locale ``num_records`` are populated by User Sim.
    """
    template_path = Path(path)
    if not template_path.is_file():
        raise ConfigError(f"Slurm config not found: {template_path}")
    text = template_path.read_text(encoding="utf-8")
    try:
        loaded = json.loads(text) if template_path.suffix == ".json" else yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"invalid Slurm config in {template_path}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ConfigError(f"Slurm config {template_path} must be a YAML or JSON mapping")
    return dict(loaded)


def _parse_array_tasks(template: Mapping[str, Any]) -> tuple[int, int | None]:
    """Extract and validate ``(count, max_concurrent)`` from ``template['array_tasks']``."""
    raw = template.get("array_tasks")
    if raw is None:
        return 1, None
    if not isinstance(raw, Mapping):
        raise ConfigError("Slurm config 'array_tasks' must be a mapping")
    count = raw.get("count", 1)
    max_concurrent = raw.get("max_concurrent")
    if type(count) is not int or count < 1:
        raise ConfigError(f"Slurm config array_tasks.count must be a positive integer; got {count!r}")
    if max_concurrent is not None:
        if type(max_concurrent) is not int or max_concurrent < 1:
            raise ConfigError(
                f"Slurm config array_tasks.max_concurrent must be a positive integer; got {max_concurrent!r}"
            )
        if max_concurrent > count:
            raise ConfigError(
                f"Slurm config array_tasks.max_concurrent ({max_concurrent}) must not exceed array_tasks.count ({count})"
            )
    return count, max_concurrent


def _partition_counts(num_records: int, shard_count: int) -> list[int]:
    """Split ``num_records`` across ``shard_count`` shards matching Data Designer Slurm's formula."""
    floor_count = num_records // shard_count
    return [
        num_records - floor_count * (shard_count - 1) if idx == shard_count - 1 else floor_count
        for idx in range(shard_count)
    ]


def _slice_parquet_seed(
    seed_path: Path,
    counts: Sequence[int],
    *,
    output_dir: Path | None = None,
) -> list[Path]:
    """Write ``len(counts)`` disjoint row-range Parquet slices under ``output_dir`` (or beside ``seed_path``)."""
    import pyarrow.parquet as pq

    table = pq.read_table(seed_path)
    total = sum(counts)
    if total > table.num_rows:
        raise ConfigError(
            f"requested {total} rows across {len(counts)} shards, but seed table {seed_path} has only {table.num_rows}"
        )
    base_dir = output_dir if output_dir is not None else seed_path.parent
    shard_dir = base_dir / f".shards_{uuid.uuid4().hex[:10]}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    offset = 0
    for idx, count in enumerate(counts):
        slice_path = shard_dir / f"{seed_path.stem}_shard_{idx:05d}.parquet"
        pq.write_table(table.slice(offset, count), slice_path)
        paths.append(slice_path)
        offset += count
    return paths


def _make_dependent_launcher() -> Any:
    """Build a ``SlurmCommandClient`` that attaches ``Dependency=afterany:<id>`` before releasing a held job.

    Data Designer Slurm submits every job with ``--hold``, persists state, and
    then calls ``launcher.release(job_id)``. Applying ``scontrol update`` inside
    ``release`` before calling ``super().release(job_id)`` prevents any race
    between job submission and dependency enforcement, and lets Data Designer's
    existing ``SlurmLauncherError`` rollback cancel the held job if the update
    fails.
    """
    from data_designer.slurm.launcher.client import SlurmCommandClient

    class _DependentSlurmLauncher(SlurmCommandClient):
        def __init__(self) -> None:
            super().__init__()
            self.pending_dependency: str | None = None

        def release(self, job_id: int) -> None:
            dep = self.pending_dependency
            self.pending_dependency = None
            if dep:
                self._run((self._executables.scontrol, "update", f"JobId={job_id}", f"Dependency={dep}"))
            super().release(job_id)

    return _DependentSlurmLauncher()


def _validate_hosted_providers_for_slurm(
    builder_payload: Mapping[str, Any],
    deployments: Sequence[Mapping[str, Any]],
    *,
    custom_providers: Sequence[Mapping[str, Any]] = (),
) -> None:
    """Check that every external model alias resolves to a Data Designer provider.

    Data Designer Slurm snapshots hosted providers from Data Designer's own
    ``model_providers.yaml`` (under ``$DATA_DESIGNER_HOME`` or
    ``~/.data-designer``), not from User Sim's ``models.toml``. Catching a
    missing provider here yields an actionable snippet instead of an opaque
    submission error.
    """
    from data_designer.config.default_model_settings import get_default_providers

    local_aliases = {
        str(item["model_alias"]) for item in deployments if isinstance(item, Mapping) and item.get("model_alias")
    }
    dd_section = builder_payload.get("data_designer", builder_payload)
    model_configs = dd_section.get("model_configs") if isinstance(dd_section, Mapping) else None
    if not isinstance(model_configs, list):
        return

    needed_providers: dict[str, list[str]] = {}
    for entry in model_configs:
        if not isinstance(entry, Mapping):
            continue
        alias = entry.get("alias")
        provider = entry.get("provider")
        if not isinstance(alias, str) or alias in local_aliases:
            continue
        if isinstance(provider, str) and provider:
            needed_providers.setdefault(provider, []).append(alias)

    if not needed_providers:
        return

    try:
        available = {p.name for p in get_default_providers()}
    except FileNotFoundError:
        available = set()

    missing = sorted(set(needed_providers) - available)
    if not missing:
        return

    custom_by_name = {
        str(p["name"]): p for p in custom_providers if isinstance(p, Mapping) and isinstance(p.get("name"), str)
    }
    dd_home = os.environ.get("DATA_DESIGNER_HOME") or "~/.data-designer"
    snippets: list[str] = []
    for name in missing:
        aliases_str = ", ".join(needed_providers[name])
        spec = custom_by_name.get(name)
        if spec:
            snippets.append(
                f"  - name: {name}  # used by: {aliases_str}\n"
                f"    endpoint: {spec.get('endpoint', 'https://your-endpoint.example/v1')}\n"
                f"    provider_type: {spec.get('provider_type', 'openai')}\n"
                f"    api_key: {spec.get('api_key', 'YOUR_API_KEY_ENV_VAR')}"
            )
        else:
            snippets.append(
                f"  - name: {name}  # used by: {aliases_str}\n"
                f"    endpoint: https://your-endpoint.example/v1\n"
                f"    provider_type: openai\n"
                f"    api_key: YOUR_API_KEY_ENV_VAR"
            )
    raise ConfigError(
        "Data Designer Slurm resolves hosted model providers from "
        f"{dd_home}/model_providers.yaml, which does not define: {', '.join(missing)}.\n"
        "Add them under `providers:` (using the environment variable NAME in `api_key`, never the key value):\n\n"
        "providers:\n" + "\n".join(snippets)
    )


def build_slurm_run_config(
    *,
    template: Mapping[str, Any],
    builder_payload: Mapping[str, Any],
    num_records: int,
    dataset_name: str,
    run_name: str,
    seed_path: str | None = None,
    managed_assets_path: str | None = None,
    array_tasks_override: Mapping[str, Any] | None = None,
) -> Any:
    """Assemble a validated ``DataDesignerSlurmConfig`` from ``template`` and a builder payload."""
    DataDesignerSlurmConfig, _, _, _ = _require_slurm_modules()

    invocation = dict(template.get("invocation") or {})
    input_bindings = dict(invocation.get("input_bindings") or {})
    if seed_path is not None:
        input_bindings["seed_path"] = str(Path(seed_path).resolve())
    if managed_assets_path is not None and "managed_assets_path" not in input_bindings:
        input_bindings["managed_assets_path"] = str(Path(managed_assets_path).resolve())

    invocation["num_records"] = int(num_records)
    invocation["dataset_name"] = sanitize_slurm_identifier(dataset_name, fallback="usersim")
    if input_bindings:
        invocation["input_bindings"] = input_bindings

    # Filter model_concurrency to aliases actually declared in the builder so a
    # shared template can list all roles without failing minimal-alias runs.
    dd_section = builder_payload.get("data_designer", builder_payload)
    declared_aliases = {
        str(entry["alias"])
        for entry in (dd_section.get("model_configs") or [])
        if isinstance(entry, Mapping) and isinstance(entry.get("alias"), str)
    }
    if isinstance(invocation.get("model_concurrency"), Mapping) and declared_aliases:
        invocation["model_concurrency"] = {
            alias: value for alias, value in invocation["model_concurrency"].items() if alias in declared_aliases
        }

    raw: dict[str, Any] = {
        "schema_version": template.get("schema_version", 1),
        "name": sanitize_slurm_identifier(run_name, fallback=_DEFAULT_RUN_NAME),
        "builder": {"inline": dict(builder_payload)},
        "invocation": invocation,
        "deployments": list(template.get("deployments") or []),
    }
    if "client" in template and template["client"] is not None:
        raw["client"] = dict(template["client"])
    if array_tasks_override is not None:
        raw["array_tasks"] = dict(array_tasks_override)
    elif "array_tasks" in template and template["array_tasks"] is not None:
        raw["array_tasks"] = dict(template["array_tasks"])
    if "submission" in template and template["submission"] is not None:
        raw["submission"] = dict(template["submission"])

    try:
        return DataDesignerSlurmConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigError(f"invalid Data Designer Slurm run configuration: {exc}") from exc


def _resolve_winner_parquet_files(run_dir: Path) -> list[Path]:
    """Return canonical Parquet files for a Data Designer Slurm managed run directory.

    Follows Data Designer Slurm's canonical winner chain rather than scanning
    attempt directories:
    ``shards/<shard-id>/winner.json`` -> ``candidate_manifest.path`` ->
    ``output-manifest.json`` -> ``dataset_path / file.relative_path``.
    """
    merge_dir = run_dir / "merge-output"
    if merge_dir.is_dir():
        merged = sorted(merge_dir.glob("*.parquet"))
        if merged:
            return merged

    shards_dir = run_dir / "shards"
    if not shards_dir.is_dir():
        return []

    parquet_files: list[Path] = []
    missing_winners: list[str] = []
    shard_dirs = sorted(entry for entry in shards_dir.iterdir() if entry.is_dir() and entry.name.startswith("shard-"))
    for shard_dir in shard_dirs:
        winner_path = shard_dir / "winner.json"
        if not winner_path.is_file():
            missing_winners.append(shard_dir.name)
            continue
        winner = json.loads(winner_path.read_text(encoding="utf-8"))
        manifest_ref = winner.get("candidate_manifest") or {}
        manifest_path = Path(str(manifest_ref.get("path", "")))
        if not manifest_path.is_file():
            raise ConfigError(
                f"Slurm shard {shard_dir.name} winner references missing output manifest: {manifest_path}"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dataset_path = Path(str(manifest.get("dataset_path", "")))
        files = manifest.get("files") or []
        if not files:
            raise ConfigError(f"Slurm shard {shard_dir.name} output manifest lists no Parquet files: {manifest_path}")
        for entry in files:
            rel = entry.get("relative_path")
            if not isinstance(rel, str) or not rel:
                raise ConfigError(f"malformed output file entry in {manifest_path}: {entry!r}")
            candidate = dataset_path / rel
            if not candidate.is_file():
                raise ConfigError(f"canonical Slurm output file is missing: {candidate}")
            parquet_files.append(candidate)
    if missing_winners:
        joined = ", ".join(missing_winners)
        raise ConfigError(
            f"Slurm run {run_dir.name} under {run_dir} is missing winner.json for shard(s): {joined}; "
            "wait for the run to finish or retry incomplete shards before importing."
        )
    return parquet_files


def read_slurm_batch(path: str | Path) -> dict[str, Any]:
    """Load and validate a User Sim Slurm batch manifest JSON file."""
    manifest_path = Path(path).resolve()
    if not manifest_path.is_file():
        raise ConfigError(f"Slurm batch manifest not found: {manifest_path}")
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"invalid Slurm batch manifest {manifest_path}: {exc}") from exc
    if not isinstance(doc, dict) or not isinstance(doc.get("runs"), list) or not doc["runs"]:
        raise ConfigError(f"Slurm batch manifest {manifest_path} must be a JSON object with a non-empty 'runs' list")
    return doc


def read_slurm_output(path: str | Path) -> Any:
    """Read rows produced by one or more Data Designer Slurm runs into a pandas DataFrame.

    Accepts:

    - a User Sim Slurm batch manifest ``.json`` file (reading every run in order
      and reporting all incomplete runs at once if any shard lacks a winner);
    - a Data Designer Slurm managed run directory (``<workspace_root>/runs/<run-id>``),
      reading ``merge-output/*.parquet`` when present and otherwise following each
      shard's ``winner.json`` -> ``output-manifest.json`` chain;
    - a flat directory of ``*.parquet`` files (such as ``merge-output/``);
    - a single ``.parquet`` file.
    """
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = Path(path).resolve()
    if not source.exists():
        raise ConfigError(f"Slurm output path does not exist: {source}")

    if source.is_file() and source.suffix == ".json":
        batch = read_slurm_batch(source)
        profile_args = ""
        if batch.get("profile_file"):
            profile_args += f" --profile-file {batch['profile_file']}"
        if batch.get("cluster"):
            profile_args += f" --cluster {batch['cluster']}"
        files: list[Path] = []
        incomplete: list[str] = []
        for entry in batch["runs"]:
            run_dir = Path(str(entry["run_dir"])).resolve()
            run_id = str(entry.get("run_id") or run_dir.name)
            try:
                resolved = _resolve_winner_parquet_files(run_dir)
                if not resolved:
                    raise ConfigError(f"no canonical Parquet outputs found under {run_dir}")
                files.extend(resolved)
            except ConfigError as exc:
                incomplete.append(
                    f"  - {run_id}: {exc}\n"
                    f"    status: data-designer slurm status {run_id}{profile_args}\n"
                    f"    retry:  data-designer slurm retry {run_id}{profile_args}"
                )
        if incomplete:
            raise ConfigError(
                f"{len(incomplete)} of {len(batch['runs'])} Slurm run(s) in {source} are not ready to import:\n"
                + "\n".join(incomplete)
            )
    elif source.is_file():
        if source.suffix != ".parquet":
            raise ConfigError(
                f"expected a .parquet file, batch .json manifest, or Slurm output directory, got {source}"
            )
        files = [source]
    elif (source / "shards").is_dir() or (source / "merge-output").is_dir():
        files = _resolve_winner_parquet_files(source)
        if not files:
            raise ConfigError(f"no canonical Parquet outputs found under Slurm run directory {source}")
    else:
        files = sorted(source.glob("*.parquet"))
        if not files:
            raise ConfigError(f"no .parquet files found under {source}")

    tables = [pq.read_table(file_path) for file_path in files]
    combined = tables[0] if len(tables) == 1 else pa.concat_tables(tables, promote_options="default")
    return combined.to_pandas(types_mapper=pd.ArrowDtype)


def _classify_run_status(persisted_status: Any) -> tuple[JobState, str]:
    """Map one Data Designer Slurm ``SlurmPersistedRunStatus`` to ``(JobState, message)``."""
    shards = persisted_status.shards
    if not shards:
        return "pending", f"{persisted_status.run.run_id}: no shards recorded"

    states: list[JobState] = []
    parts: list[str] = []
    for shard_status in shards:
        shard_id = shard_status.shard.shard_id
        if shard_status.winner is not None:
            states.append("succeeded")
            parts.append(f"{shard_id}=succeeded")
            continue
        if not shard_status.attempts:
            states.append("pending")
            parts.append(f"{shard_id}=pending")
            continue
        latest = shard_status.attempts[-1].attempt
        lifecycle = latest.state.value if hasattr(latest.state, "value") else str(latest.state)
        if lifecycle == "succeeded":
            states.append("succeeded")
            parts.append(f"{shard_id}=succeeded")
        elif lifecycle == "failed":
            states.append("failed")
            reason = (
                latest.terminal_classification.value
                if latest.terminal_classification is not None and hasattr(latest.terminal_classification, "value")
                else str(latest.terminal_classification or "failed")
            )
            parts.append(f"{shard_id}=failed({reason})")
        elif lifecycle == "running":
            states.append("running")
            parts.append(f"{shard_id}=running")
        else:
            states.append("pending")
            parts.append(f"{shard_id}={lifecycle}")

    summary = f"{persisted_status.run.run_id}: " + ", ".join(parts)
    if all(state == "succeeded" for state in states):
        return "succeeded", summary
    if any(state == "failed" for state in states) and not any(state in ("pending", "running") for state in states):
        return "failed", summary
    if any(state == "running" for state in states):
        return "running", summary
    if any(state == "pending" for state in states):
        return "pending", summary
    return "failed", summary


class SlurmBackend:
    """Execution backend that submits User Sim runs via ``data-designer[slurm]``.

    Implements :class:`~usersim.engine.core.backends.ExecutionBackend`.
    Credentials are never stored on this object, on :class:`JobSpec`, or on
    :class:`JobHandle`; pass them per call to :meth:`submit` or export them in
    the submit environment.
    """

    name = "slurm"

    def submit(
        self,
        spec: JobSpec,
        *,
        credentials: Mapping[str, str] | None = None,
    ) -> JobHandle:
        """Compile and submit one or more Data Designer Slurm runs for ``spec``.

        Reads ``array_tasks`` (``count`` and optional ``max_concurrent``) from
        the Slurm template:

        - When the installed ``data-designer-slurm`` supports native plugin
          sharding (``array_tasks.shardable_plugin_column_types``) and the
          builder does not use a shuffled seed dataset, delegates directly to
          one native Slurm array run per job entry.
        - Otherwise, transparently fans out ``count > 1`` into ``count``
          independent single-shard Data Designer Slurm runs, slicing ordered
          seed Parquet tables into disjoint ranges and enforcing
          ``max_concurrent`` inside Slurm via ``afterany`` lane dependencies.
        """
        _, resolve_profile, create_slurm_run_service, SlurmServiceError = _require_slurm_modules()
        params = spec.params
        slurm_config_path = params.get("slurm_config")
        if not slurm_config_path:
            raise ConfigError(
                "the 'slurm' backend requires a Slurm run template; pass --slurm-config <path> "
                "(or set params['slurm_config'])."
            )
        template_path = Path(str(slurm_config_path)).resolve()
        template = load_slurm_template(template_path)
        requested_shards, max_concurrent = _parse_array_tasks(template)

        jobs = params.get("slurm_jobs")
        if not isinstance(jobs, Sequence) or not jobs:
            raise ConfigError(
                f"JobSpec {spec.name!r} for the 'slurm' backend must supply non-empty params['slurm_jobs']"
            )

        profile_file = params.get("slurm_profile")
        cluster = params.get("slurm_cluster")
        dry_run = bool(params.get("dry_run", False))
        custom_providers = params.get("custom_providers") or ()
        source_env = dict(os.environ)
        if credentials:
            source_env.update(credentials)

        native_plugin_sharding = _supports_native_plugin_sharding()
        out_param = params.get("out")
        shard_output_dir = Path(str(out_param)).resolve() / ".slurm_seeds" if out_param else None
        planned_submissions = self._expand_jobs(
            jobs=jobs,
            template=template,
            base_name=str(template.get("name") or spec.name or _DEFAULT_RUN_NAME),
            requested_shards=requested_shards,
            max_concurrent=max_concurrent,
            native_plugin_sharding=native_plugin_sharding,
            dry_run=dry_run,
            custom_providers=custom_providers,
            shard_output_dir=shard_output_dir,
        )

        use_lane_chaining = (
            max_concurrent is not None
            and len(planned_submissions) > max_concurrent
            and any(item["mode"] == "fanout" for item in planned_submissions)
        )
        launcher = _make_dependent_launcher() if (use_lane_chaining and not dry_run) else None

        try:
            selected = resolve_profile(profile_file=profile_file, cluster=cluster)
            service_kwargs: dict[str, Any] = {
                "profile_file": profile_file,
                "cluster": cluster,
                "source_environment": source_env,
            }
            if launcher is not None:
                service_kwargs["launcher"] = launcher
            service = create_slurm_run_service(**service_kwargs)
        except Exception as exc:
            raise ConfigError(f"Slurm profile could not be resolved: {exc}") from exc

        submitted_runs: list[dict[str, Any]] = []
        lane_tail_job_id: dict[int, int] = {}
        lane_tail_idx: dict[int, int] = {}
        for idx, item in enumerate(planned_submissions):
            lane = (idx % max_concurrent) if (use_lane_chaining and max_concurrent is not None) else None
            prev_job_id = lane_tail_job_id.get(lane) if lane is not None else None
            prev_idx = lane_tail_idx.get(lane) if lane is not None else None
            if launcher is not None:
                launcher.pending_dependency = f"afterany:{prev_job_id}" if prev_job_id is not None else None
            try:
                execution = service.execute(item["slurm_cfg"], source_root=template_path.parent, dry_run=dry_run)
            except SlurmServiceError as exc:
                self._raise_with_partial_context(exc, submitted_runs, profile_file=profile_file, cluster=cluster)
            if lane is not None:
                lane_tail_idx[lane] = idx
                if execution.job_id is not None:
                    lane_tail_job_id[lane] = execution.job_id
            submitted_runs.append(
                {
                    "run_id": execution.run_id,
                    "job_id": execution.job_id,
                    "state": execution.state,
                    "locale": item["locale"],
                    "shard_index": item["shard_index"],
                    "shard_total": item["shard_total"],
                    "num_records": item["num_records"],
                    "seed_path": item["seed_path"],
                    "lane": lane,
                    "depends_on_job_id": prev_job_id,
                    "depends_on_index": prev_idx,
                    "sharding_mode": item["mode"],
                    "plan_sha256": execution.plan_sha256,
                    "shard_count": execution.shard_count,
                    "batch_script": execution.batch_script,
                    "run_dir": str(Path(selected.profile.workspace_root) / "runs" / execution.run_id),
                }
            )

        composite_id = ",".join(item["run_id"] for item in submitted_runs)
        detail: dict[str, Any] = {
            "runs": submitted_runs,
            "profile_file": str(Path(profile_file).resolve()) if profile_file else None,
            "cluster": cluster,
            "workspace_root": selected.profile.workspace_root,
            "dry_run": dry_run,
            "max_concurrent": max_concurrent if use_lane_chaining else None,
        }
        return JobHandle(backend=self.name, job_id=composite_id, detail=detail)

    @staticmethod
    def _expand_jobs(
        *,
        jobs: Sequence[Any],
        template: Mapping[str, Any],
        base_name: str,
        requested_shards: int,
        max_concurrent: int | None,
        native_plugin_sharding: bool,
        dry_run: bool,
        custom_providers: Sequence[Mapping[str, Any]],
        shard_output_dir: Path | None = None,
    ) -> list[dict[str, Any]]:
        """Build per-submission configs, choosing native arrays or client-side fan-out per job."""
        planned: list[dict[str, Any]] = []
        multi_group = len(jobs) > 1
        for entry in jobs:
            if not isinstance(entry, Mapping):
                raise ConfigError("each item in params['slurm_jobs'] must be a mapping")
            builder_payload = entry.get("builder")
            if not isinstance(builder_payload, Mapping):
                raise ConfigError("each slurm job entry must include a serialized 'builder' mapping")
            num_records = int(entry["num_records"])
            if num_records < 1:
                raise ConfigError(f"num_records must be positive; got {num_records}")
            locale = entry.get("locale")
            run_name = f"{base_name}-{locale}" if locale else base_name
            dataset_name = str(entry.get("dataset_name") or run_name)
            seed_path = entry.get("seed_path")
            managed_assets_path = entry.get("managed_assets_path")

            _validate_hosted_providers_for_slurm(
                builder_payload,
                template.get("deployments") or (),
                custom_providers=custom_providers,
            )

            effective_shards = requested_shards
            if requested_shards > num_records:
                if multi_group:
                    logger.info(
                        "locale=%s has %d record(s) (< array_tasks.count=%d); using %d shard(s)",
                        locale or "all",
                        num_records,
                        requested_shards,
                        num_records,
                    )
                    effective_shards = num_records
                else:
                    raise ConfigError(
                        f"array_tasks.count ({requested_shards}) must not exceed requested records ({num_records})"
                    )
            effective_max_concurrent = min(max_concurrent, effective_shards) if max_concurrent is not None else None

            plugin_types = _builder_plugin_column_types(builder_payload)
            uses_shuffled_seed = _builder_uses_shuffled_seed(builder_payload)
            can_use_native = (
                effective_shards == 1 or (native_plugin_sharding and not uses_shuffled_seed) or not plugin_types
            )

            if can_use_native:
                array_override: dict[str, Any] = {"count": effective_shards}
                if effective_max_concurrent is not None and effective_shards > 1:
                    array_override["max_concurrent"] = effective_max_concurrent
                if effective_shards > 1 and plugin_types and native_plugin_sharding:
                    array_override["shardable_plugin_column_types"] = plugin_types
                slurm_cfg = build_slurm_run_config(
                    template=template,
                    builder_payload=builder_payload,
                    num_records=num_records,
                    dataset_name=dataset_name,
                    run_name=run_name,
                    seed_path=seed_path,
                    managed_assets_path=managed_assets_path,
                    array_tasks_override=array_override,
                )
                planned.append(
                    {
                        "slurm_cfg": slurm_cfg,
                        "locale": locale,
                        "shard_index": 0,
                        "shard_total": 1,
                        "num_records": num_records,
                        "seed_path": str(Path(seed_path).resolve()) if seed_path else None,
                        "mode": "native" if effective_shards > 1 else "single",
                    }
                )
                continue

            # Client-side horizontal fan-out: K independent single-shard runs.
            counts = _partition_counts(num_records, effective_shards)
            if seed_path is not None and not uses_shuffled_seed:
                shard_seeds: list[str | None] = (
                    [str(Path(seed_path).resolve())] * effective_shards
                    if dry_run
                    else [
                        str(p)
                        for p in _slice_parquet_seed(Path(seed_path).resolve(), counts, output_dir=shard_output_dir)
                    ]
                )
            else:
                shard_seeds = [str(Path(seed_path).resolve()) if seed_path else None] * effective_shards

            for shard_idx, (shard_records, shard_seed) in enumerate(zip(counts, shard_seeds, strict=True)):
                shard_run_name = f"{run_name}-s{shard_idx:03d}"
                shard_dataset_name = f"{dataset_name}-s{shard_idx:03d}"
                slurm_cfg = build_slurm_run_config(
                    template=template,
                    builder_payload=builder_payload,
                    num_records=shard_records,
                    dataset_name=shard_dataset_name,
                    run_name=shard_run_name,
                    seed_path=shard_seed,
                    managed_assets_path=managed_assets_path,
                    array_tasks_override={"count": 1},
                )
                planned.append(
                    {
                        "slurm_cfg": slurm_cfg,
                        "locale": locale,
                        "shard_index": shard_idx,
                        "shard_total": effective_shards,
                        "num_records": shard_records,
                        "seed_path": shard_seed,
                        "mode": "fanout",
                    }
                )
        return planned

    @staticmethod
    def _slurm_service_error_text(exc: Any) -> str:
        """Extract caller-safe message text from a ``SlurmServiceError``."""
        return str(getattr(exc, "message", None) or exc)

    @staticmethod
    def _raise_with_partial_context(
        exc: Any,
        submitted_runs: Sequence[Mapping[str, Any]],
        *,
        profile_file: Any,
        cluster: Any,
    ) -> None:
        code = getattr(exc, "code", None)
        code_label = getattr(code, "value", code) or "error"
        base = f"Data Designer Slurm execution failed ({code_label}): {SlurmBackend._slurm_service_error_text(exc)}"
        if not submitted_runs:
            raise ConfigError(base) from exc
        profile_args = ""
        if profile_file:
            profile_args += f" --profile-file {Path(str(profile_file)).resolve()}"
        if cluster:
            profile_args += f" --cluster {cluster}"
        cancel_lines = "\n".join(
            f"  data-designer slurm cancel {item['run_id']}{profile_args}  # job_id={item.get('job_id')}"
            for item in submitted_runs
        )
        raise ConfigError(
            f"{base}\n\n{len(submitted_runs)} earlier shard(s) were already submitted; cancel them if needed:\n"
            f"{cancel_lines}"
        ) from exc

    def poll(self, handle: JobHandle) -> JobStatus:
        """Query Data Designer Slurm for the durable status of every run in ``handle``."""
        runs = handle.detail.get("runs") or ()
        if handle.detail.get("dry_run"):
            return JobStatus(
                state="succeeded",
                exit_code=0,
                message=f"dry-run prepared {len(runs)} Slurm run(s)",
            )
        if not runs:
            return JobStatus(state="failed", exit_code=1, message="Slurm job handle carries no managed runs")

        _, _, create_slurm_run_service, SlurmServiceError = _require_slurm_modules()
        service = create_slurm_run_service(
            profile_file=handle.detail.get("profile_file"),
            cluster=handle.detail.get("cluster"),
        )
        run_states: list[JobState] = []
        messages: list[str] = []
        for item in runs:
            run_id = str(item["run_id"])
            try:
                persisted = service.status(run_id)
            except SlurmServiceError as exc:
                run_states.append("failed")
                messages.append(f"{run_id}: {self._slurm_service_error_text(exc)}")
                continue
            state, msg = _classify_run_status(persisted)
            run_states.append(state)
            messages.append(msg)

        if len(run_states) > 1:
            counts = {
                s: run_states.count(s) for s in ("succeeded", "running", "pending", "failed") if run_states.count(s)
            }
            summary = f"{len(run_states)} runs (" + ", ".join(f"{n} {s}" for s, n in counts.items()) + ")"
            failed_msgs = [m for s, m in zip(run_states, messages, strict=True) if s == "failed"]
            joined = f"{summary}; failed: {'; '.join(failed_msgs)}" if failed_msgs else summary
        else:
            joined = messages[0]

        if all(state == "succeeded" for state in run_states):
            return JobStatus(state="succeeded", exit_code=0, message=joined)
        if any(state == "running" for state in run_states):
            return JobStatus(state="running", message=joined)
        if any(state == "pending" for state in run_states):
            return JobStatus(state="pending", message=joined)
        return JobStatus(state="failed", exit_code=1, message=joined)

    def fetch(self, handle: JobHandle, dest: Path) -> Path:
        """Read canonical shard winners from ``handle`` and write them into ``dest``.

        Each completed managed run's output is read via its canonical
        ``winner.json`` -> ``output-manifest.json`` chain (or ``merge-output/``
        when present) and written into ``dest`` as a Hive-partitioned User Sim
        dataset.
        """
        import pandas as pd

        from usersim.engine.core.storage import write_partitioned_dataset

        runs = handle.detail.get("runs") or ()
        if not runs:
            raise ConfigError("Slurm job handle carries no managed runs to fetch")

        frames = [read_slurm_output(item["run_dir"]) for item in runs]
        combined = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True, sort=False)
        dest_path = Path(dest).resolve()
        write_partitioned_dataset(combined, dest_path)
        return dest_path
