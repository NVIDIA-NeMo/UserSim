# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``usersim simulate`` — run the conversation simulator.

Drives the ``conversation-simulator`` Data Designer plugin over either
a panel parquet or an inline ``--locale`` + ``--num-rows`` sampler.

A panel fixes the *shape* of the run -- which locales, and how many rows
each -- and those are read from the parquet. The personas themselves are
re-sampled per run rather than taken from the panel, so two runs over the
same panel cover the same locales and counts with different people.
Writes a Hive-partitioned trajectory dataset rooted at ``--out``,
with one partition per ``(locale, probe_family)`` pair, that the
evaluator and reporting layers consume downstream.

Per-locale atomic writes: each locale's batch lands as its own set of
partition files immediately after that locale completes. A crash
mid-run leaves earlier locales' partitions intact.

Resuming: by default a run reopens the latest sampled run under ``--out``
(not one made by ``--inputs``) and adds its rows there. Every requested
row is simulated, and a row whose ``trajectory_id`` that run already
holds is dropped when the rows are saved. Personas are sampled afresh
each run, so to run the same rows again, store them with
``--materialize-inputs`` and use ``--inputs``, which plans the run before
any model call and simulates only the rows not yet saved.
``--no-skip-existing`` starts a new run.

``--inputs`` runs stored rows from ``--materialize-inputs`` exactly as
stored instead of sampling, one run per setup; see ``cli/_inputs.py``.
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from usersim.cli._persona_language import persona_dataset_report
from usersim.cli._pipeline import (
    clear_seed_columns_of_other_probes,
    known_probes,
    resolve_seed_dataset_for_mix,
    verify_probe_assets,
    verify_probe_locales,
    verify_probe_options,
)
from usersim.engine.errors import ConfigError

logger = logging.getLogger("usersim.cli.simulate")

#: How a run that pins no asset folder reports where its assets come from.
_OWN_ASSETS = "each probe's own assets"


class _HelpWithProbes(argparse.Action):
    """``-h``/``--help``: prints the help with the registered probes ending ``--probe-mix``'s.

    The registry is read only when the help is asked for, since loading it
    imports every probe module. argparse can expand a help string as soon as
    its option is added (Python 3.14 does), so the list joins the help here.
    """

    def __init__(self, option_strings: list[str], dest: str, help: str | None = None) -> None:
        super().__init__(option_strings, dest=argparse.SUPPRESS, default=argparse.SUPPRESS, nargs=0, help=help)
        #: The ``--probe-mix`` option, set once it is added.
        self.probe_mix: argparse.Action | None = None

    def __call__(self, parser: argparse.ArgumentParser, namespace: object, values: object, option_string=None) -> None:
        if self.probe_mix is not None:
            self.probe_mix.help = f"{self.probe_mix.help} Registered probes: {', '.join(known_probes())}."
        parser.print_help()
        parser.exit()


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "simulate",
        add_help=False,
        help="🗣  Run the conversation simulator and write a trajectory parquet.",
        description=(
            "Run the simulator pipeline against a panel parquet (or an "
            "inline locale + sampler) and write trajectories. By default a "
            "run adds to the latest sampled run under --out and leaves out "
            "rows that run already holds; --no-skip-existing starts a new run."
        ),
    )
    show_help = p.add_argument("-h", "--help", action=_HelpWithProbes, help="show this help message and exit")

    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--panel",
        type=Path,
        help=(
            "Panel parquet from `usersim panel`. Sets the run's locales "
            "and per-locale row counts; personas are re-sampled rather "
            "than read from the panel."
        ),
    )
    src.add_argument(
        "--locale",
        action="append",
        help=("Locale to sample inline (repeatable). Use with --num-rows. Mutually exclusive with --panel."),
    )
    src.add_argument(
        "--inputs",
        type=Path,
        help=(
            "Run the stored rows in this .jsonl or .parquet file (from "
            "--materialize-inputs) exactly as stored, instead of sampling, so "
            "two setups meet the same simulated users. Each row runs with the "
            "settings it was stored with, so a sampling flag (--probe-mix, "
            "--max-turns, --random-seed, ...) set to anything but its default "
            "is refused. Each setup gets its "
            "own run under --out, and each row a trajectory_id of its own; "
            "the stored id is kept as input_id, which pairs two runs."
        ),
    )
    src.add_argument(
        "--import-slurm",
        type=Path,
        help=(
            "Import a completed Data Designer Slurm run directory, merge-output "
            "directory, or Parquet file into User Sim's partitioned trajectory "
            "store at --out."
        ),
    )

    p.add_argument(
        "--num-rows",
        type=int,
        default=None,
        help="Rows per locale when sampling inline (required with --locale).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output trajectory dataset root. Becomes a Hive-partitioned "
            "directory tree: <out>/run=<id>/locale=X/probe_family=Y/part-N.parquet. "
            "Required unless --export-builder is set."
        ),
    )
    p.add_argument(
        "--models",
        type=Path,
        default=None,
        help=(
            "Path to a models TOML. Default: $USERSIM_MODELS_CONFIG, else a "
            "models.local.toml in this directory or a parent, else the bundled "
            "models_default.toml."
        ),
    )
    p.add_argument(
        "--assets-dir",
        type=Path,
        default=None,
        help=(
            "Read every probe's assets from this folder, which holds a <probe>/ folder per probe. "
            "Without it, each probe reads the banks it ships with, after any USERSIM_ASSET_PATH override."
        ),
    )
    p.add_argument(
        "--match-persona-language",
        action="store_true",
        help=(
            "Sample only personas whose first language is the conversation "
            "language. Off by default. Note it shifts the demographic makeup "
            "of the sampled population, not just its language, so two "
            "language-matched locales differ by more than language and a "
            "difference measured between them may not be linguistic. For "
            "en_IN, omit this flag to run in English across the full India "
            "persona corpus; enabling it selects only records whose current "
            "first_language field is recorded as English."
        ),
    )
    p.add_argument(
        "--seed-dataset-path",
        type=Path,
        default=None,
        help=(
            "Seed table (.parquet or .jsonl) for the probe in --probe-mix that "
            "reads one, in place of the table it declares in its assets, with the "
            "columns that probe reads: for tool_calling, its toolset catalog (see the "
            "Schema section of engine/probes/tool_calling/assets/tool_calling/README.md "
            "in the package). Requires a probe in --probe-mix that reads a seed table; "
            "a missing or unsupported explicit file is an error."
        ),
    )
    p.add_argument(
        "--max-turns",
        type=int,
        default=5,
        help="Maximum conversation turns per trajectory.",
    )
    p.add_argument(
        "--no-assistant-judge",
        dest="assistant_judge",
        action="store_false",
        help=(
            "Skip the per-turn assistant judge, saving a judge call per turn, "
            "as for training runs scored only afterwards. The simulated user's "
            "frustration then reacts only to the response-shape check. Cannot "
            "be combined with --max-assistant-attempts above 1."
        ),
    )
    p.add_argument(
        "--max-assistant-attempts",
        type=int,
        default=1,
        help=(
            "Assistant-turn resampling budget. 1 (default) is one "
            "attempt per turn; >1 discards "
            "a judge-rejected assistant candidate and regenerates it "
            "within the budget (for synthetic-data runs). Probes with "
            "side-effectful after_assistant_turn are capped to 1."
        ),
    )
    show_help.probe_mix = p.add_argument(
        "--probe-mix",
        type=str,
        default="tool_calling=0.34,general_open_ended=0.33,general_educational=0.33",
        help=(
            "Comma-separated probe=weight pairs. A weight can be an integer, "
            "a decimal or a fraction (1/3); weights are normalized to sum to "
            "1. The default runs tool_calling and the two general probes. "
            "An unknown name is refused, and a probe that cannot run in a "
            "requested locale stops the run before any model call."
        ),
    )
    p.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help=(
            "Seed for scenario selection: the bank entry each persona gets and "
            "the tools drawn from its toolset. It does not fix persona sampling "
            "or model outputs."
        ),
    )
    p.add_argument(
        "--probe-option",
        action="append",
        default=None,
        metavar="PROBE.SETTING=VALUE",
        help=(
            "A setting for one probe in the mix, such as financial_services.tier_mix=0.3; "
            "repeat it for more. "
            "The value is read as JSON when it parses, else as text. "
            "Each probe lists the settings it takes in its Options; an unknown probe or "
            "setting, or a bad value, stops the run before any model call."
        ),
    )
    p.add_argument(
        "--no-store-reasoning",
        action="store_true",
        help=(
            "Drop the assistant's thinking trace instead of storing it on "
            "the message. Default is to store it when the model emits one "
            "(reasoning must also be enabled model-side -- see the models "
            "TOML). This controls whether the trajectory carries them; a "
            "trace reaches a model again only when the models file sets "
            "replay_reasoning on assistant_model, which needs them stored."
        ),
    )
    p.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Start a new run instead of adding to the latest one under --out.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved plan and exit without invoking the LLM.",
    )
    p.add_argument(
        "--materialize-inputs",
        action="store_true",
        help=(
            "Write fully resolved User Sim episode-input rows to --out and exit "
            "without invoking any model. --out must end in .jsonl or .parquet."
        ),
    )
    # Choices come from the registry rather than a literal list, so an
    # installed backend is offered in --help without editing this file.
    from usersim.cli._slurm import add_slurm_arguments

    add_slurm_arguments(p, include_backend=True, include_import=False)
    p.set_defaults(
        func=run,
        _stored_row_flag_defaults={dest: p.get_default(dest) for dest in _STORED_ROW_FLAGS},
    )


#: Flags that set what ``--inputs`` takes from the stored rows instead, by
#: argparse destination.
_STORED_ROW_FLAGS = {
    "num_rows": "--num-rows",
    "max_turns": "--max-turns",
    "max_assistant_attempts": "--max-assistant-attempts",
    "assistant_judge": "--no-assistant-judge",
    "probe_mix": "--probe-mix",
    "random_seed": "--random-seed",
    "probe_option": "--probe-option",
    "no_store_reasoning": "--no-store-reasoning",
    "seed_dataset_path": "--seed-dataset-path",
    "match_persona_language": "--match-persona-language",
    "materialize_inputs": "--materialize-inputs",
}


def _parse_probe_options(specs: list[str] | None) -> dict[str, dict[str, Any]]:
    """``--probe-option PROBE.SETTING=VALUE`` flags as ``{probe: {setting: value}}``.

    A value that parses as JSON is read as JSON, so ``0.3`` is a number and
    ``true`` a boolean; any other value is text.
    """
    options: dict[str, dict[str, Any]] = {}
    for spec in specs or ():
        name, sep, raw = spec.partition("=")
        probe, dot, setting = name.strip().partition(".")
        if not sep or not dot or not probe or not setting:
            raise SystemExit(f"--probe-option expects PROBE.SETTING=VALUE; got {spec!r}")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        options.setdefault(probe, {})[setting] = value
    return options


def _parse_probe_mix(spec: str) -> dict:
    """Parse + validate ``--probe-mix``.

    Validates keys against the plugin's ``_PROBE_REGISTRY`` so an
    unknown probe fails at argument-parse time with a friendly
    error rather than as an opaque sampler error mid-run.
    """
    out: dict[str, float] = {}
    for pair in spec.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise SystemExit(f"--probe-mix expects k=v pairs; got {pair!r} in {spec!r}")
        k, v = pair.split("=", 1)
        # ``Fraction`` takes "1/3" as well as "0.5" and "2", so an even split
        # can be written the way you would say it. Weights are normalised
        # below, so they need not sum to 1.
        try:
            out[k.strip()] = float(Fraction(v.strip()))
        except (ValueError, ZeroDivisionError):
            raise SystemExit(
                f"--probe-mix weight {v.strip()!r} for {k.strip()!r} is not a number; "
                f"use an integer (1), a decimal (0.5) or a fraction (1/3)"
            ) from None
    if not out:
        raise SystemExit("--probe-mix is empty")
    total = sum(out.values())
    if total <= 0:
        raise SystemExit(f"--probe-mix weights sum to {total}; expected > 0")

    known = set(known_probes())
    unknown = sorted(k for k in out if k not in known)
    if unknown:
        raise SystemExit(
            f"--probe-mix references unknown probe_type(s): {unknown}. Registered probes: {sorted(known)}."
        )

    return {k: v / total for k, v in out.items()}


def run(args: argparse.Namespace) -> int:
    from usersim.engine.models_file import (
        REQUIRED_SIMULATOR_ALIASES,
        assistant_replays_reasoning,
        default_models_path,
        load_models_config,
        require_aliases,
    )

    if not args.assistant_judge and args.max_assistant_attempts > 1:
        raise SystemExit(
            "--no-assistant-judge cannot be combined with --max-assistant-attempts above 1: "
            "resampling acts on the assistant judge's verdicts"
        )
    models_path = args.models or default_models_path()
    models = load_models_config(models_path)
    require_aliases(models, required=REQUIRED_SIMULATOR_ALIASES, context="`usersim simulate`")
    # Refused here, before anything runs, rather than at the first locale.
    replay_reasoning = assistant_replays_reasoning(models, store_reasoning=not args.no_store_reasoning)

    if args.import_slurm is not None:
        if args.out is None:
            raise SystemExit("--import-slurm requires --out")
        from usersim.cli._slurm import import_slurm_inputs, import_slurm_trajectories
        from usersim.engine.core.slurm import read_slurm_batch

        import_path = args.import_slurm
        batch_kind = (
            read_slurm_batch(import_path).get("kind")
            if import_path.is_file() and import_path.suffix == ".json"
            else None
        )
        if batch_kind == "simulate-inputs":
            run_id, written, manifest_path_written = import_slurm_inputs(
                import_path,
                out=args.out,
                models=models,
                models_path=models_path,
                skip_existing=None if not args.no_skip_existing else False,
            )
        else:
            is_batch = import_path.is_file() and import_path.suffix == ".json"
            run_id, written, manifest_path_written = import_slurm_trajectories(
                [import_path],
                out=args.out,
                models=models,
                models_path=models_path,
                probe_mix=None,
                assets_dir=args.assets_dir.resolve() if args.assets_dir is not None else None,
                seed_dataset_path=args.seed_dataset_path,
                max_turns=None if is_batch else args.max_turns,
                max_assistant_attempts=None if is_batch else args.max_assistant_attempts,
                assistant_judge=None if is_batch else args.assistant_judge,
                store_reasoning=None if is_batch else (not args.no_store_reasoning),
                random_seed=args.random_seed,
                probe_options=_parse_probe_options(args.probe_option),
                skip_existing=not args.no_skip_existing,
            )
        if not written:
            print("no new trajectories imported")
            return 0
        print(f"imported {written} trajectories into run={run_id} under {args.out}")
        if manifest_path_written is not None:
            print(f"  manifest:      {manifest_path_written}")
        print(
            f"\nNext step: score them\n  usersim eval --run {run_id} \\\n"
            f"    --trajectories {args.out} --out output/evaluations --scorers auto"
        )
        return 0

    if args.out is None and args.export_builder is None:
        raise SystemExit("--out is required (unless --export-builder is set)")

    if args.inputs is not None:
        return _run_inputs(args, models, models_path)

    probe_mix = _parse_probe_mix(args.probe_mix)
    probe_options = _parse_probe_options(args.probe_option)
    verify_probe_options(probe_options)

    # ``args.assets_dir`` is the folder the user pinned, or None. A pinned run
    # reads every bank there, and a missing one is an error rather than a
    # silent fall-through; otherwise each probe reads its own assets.
    if args.assets_dir is not None:
        args.assets_dir = args.assets_dir.resolve()
    if args.export_builder is not None:
        run_locales = _locales_from_panel(args.panel) if args.panel else list(args.locale or [])
        verify_probe_assets(probe_mix, run_locales, args.assets_dir)
        from usersim.cli._slurm import export_simulator_builder

        return export_simulator_builder(
            export_path=args.export_builder,
            locales=run_locales,
            models=models,
            probe_mix=probe_mix,
            assets_dir=args.assets_dir,
            seed_dataset_path=args.seed_dataset_path,
            match_persona_language=args.match_persona_language,
            max_turns=args.max_turns,
            max_assistant_attempts=args.max_assistant_attempts,
            assistant_judge=args.assistant_judge,
            store_reasoning=not args.no_store_reasoning,
            random_seed=args.random_seed,
            probe_options=probe_options,
        )
    if args.locale and args.num_rows is None:
        raise SystemExit("--locale requires --num-rows")

    if args.materialize_inputs:
        return _materialize_inputs(args, models, probe_mix, probe_options)

    from usersim.cli._slurm import resolve_backend_name

    backend_name = resolve_backend_name(args)
    if args.dry_run and backend_name != "slurm":
        run_locales = (
            _locales_from_panel(args.panel) if args.panel and Path(args.panel).is_file() else list(args.locale or [])
        )
        # Resolved before anything is printed so a bad config fails cleanly
        # instead of interleaving with a half-written plan.
        verify_probe_assets(probe_mix, run_locales, args.assets_dir)
        seed = resolve_seed_dataset_for_mix(
            probe_mix,
            args.assets_dir,
            args.seed_dataset_path,
        )
        # Reported, not refused: the offline check a new install runs comes
        # before the persona download.
        persona_locales = run_locales
        persona_report = persona_dataset_report(persona_locales) if persona_locales else None
        print("usersim simulate — dry run")
        if args.panel:
            print(f"  panel:         {args.panel}")
        else:
            print(f"  locales:       {args.locale}")
            print(f"  per-locale:    {args.num_rows}")
        if persona_locales:
            ready = "ready" if persona_report is None else "not available, so a live run stops before any model call"
            print(f"  personas:      {ready}")
        print(f"  probe mix:     {probe_mix}")
        print(f"  max_turns:     {args.max_turns}")
        print(f"  max_assistant_attempts: {args.max_assistant_attempts}")
        print(f"  assistant_judge: {args.assistant_judge}")
        print(f"  random_seed:   {args.random_seed}")
        print(f"  models config: {models_path}")
        if args.assets_dir is not None:
            print(f"  assets_dir:    {args.assets_dir}")
        else:
            from usersim.engine.core._assets import asset_search_path

            print(f"  asset path:    {', '.join([*map(str, asset_search_path()), _OWN_ASSETS])}")
        print(f"  match_persona_language: {args.match_persona_language}")
        print(f"  seed_dataset_path: {seed or '(not used)'}")
        print(f"  output:        {args.out}")
        print(f"  resumable:     {not args.no_skip_existing}")
        print(f"  store_reasoning: {not args.no_store_reasoning}")
        print(f"  replay_reasoning: {replay_reasoning}")
        if persona_report is not None:
            print(f"\n{persona_report}")
        return 0

    _warn_missing_api_key(
        models=models,
        args=args,
        locale=(args.locale[0] if args.locale else "en_US"),
        assets_dir=args.assets_dir,
        max_turns=args.max_turns,
        max_assistant_attempts=args.max_assistant_attempts,
        assistant_judge=args.assistant_judge,
        probes=tuple(probe_mix),
        probe_options=probe_options,
        store_reasoning=not args.no_store_reasoning,
    )

    call_kwargs = dict(
        models=models,
        models_path=models_path,
        panel=args.panel,
        locales=args.locale or [],
        num_rows=args.num_rows,
        out=args.out,
        assets_dir=args.assets_dir,
        match_persona_language=args.match_persona_language,
        seed_dataset_path=args.seed_dataset_path,
        max_turns=args.max_turns,
        max_assistant_attempts=args.max_assistant_attempts,
        assistant_judge=args.assistant_judge,
        probe_mix=probe_mix,
        random_seed=args.random_seed,
        probe_options=probe_options,
        skip_existing=not args.no_skip_existing,
        store_reasoning=not args.no_store_reasoning,
    )
    # A live models object and Path do not cross a scheduler boundary, so the
    # spec also carries a plain-data description of the same run for a backend
    # that has to rebuild it elsewhere.
    params = {k: (str(v) if isinstance(v, Path) else v) for k, v in call_kwargs.items() if k != "models"}
    params["models_path"] = str(models_path)
    params["dry_run"] = bool(args.dry_run)
    if getattr(args, "slurm_config", None) is not None:
        params["slurm_config"] = str(args.slurm_config.resolve())
    if getattr(args, "slurm_profile", None) is not None:
        params["slurm_profile"] = str(args.slurm_profile.resolve())
    if getattr(args, "slurm_cluster", None) is not None:
        params["slurm_cluster"] = args.slurm_cluster

    if backend_name == "slurm":
        from usersim.cli._slurm import _custom_provider_dicts, build_simulate_slurm_jobs

        run_locales = _locales_from_panel(args.panel) if args.panel else list(args.locale or [])
        verify_probe_assets(probe_mix, run_locales, args.assets_dir)
        row_counts = {
            locale: (_count_rows_for_locale(args.panel, locale) if args.panel else int(args.num_rows))
            for locale in run_locales
        }
        params["slurm_jobs"] = build_simulate_slurm_jobs(
            locales=run_locales,
            row_counts=row_counts,
            models=models,
            probe_mix=probe_mix,
            assets_dir=args.assets_dir,
            seed_dataset_path=args.seed_dataset_path,
            match_persona_language=args.match_persona_language,
            max_turns=args.max_turns,
            max_assistant_attempts=args.max_assistant_attempts,
            assistant_judge=args.assistant_judge,
            store_reasoning=not args.no_store_reasoning,
            random_seed=args.random_seed,
            probe_options=probe_options,
        )
        params["custom_providers"] = _custom_provider_dicts(models)

    # Execution goes through the backend so the local path is the same code
    # a contributed backend replaces, rather than a special case it has to
    # reimplement. Everything above this point is validation and stays here:
    # a bad config must fail the same way regardless of where the run lands.
    from usersim.cli._slurm import execute_backend_job, import_slurm_trajectories
    from usersim.engine.core.backends import JobSpec, get_backend

    backend = get_backend(backend_name)

    def _on_slurm_complete(handle, batch_manifest) -> int:
        sources: list[str | Path] = (
            [batch_manifest]
            if batch_manifest is not None
            else [item["run_dir"] for item in handle.detail.get("runs") or ()]
        )
        requested: Counter[str] = Counter()
        for item in handle.detail.get("runs") or ():
            if item.get("locale"):
                requested[str(item["locale"])] += int(item["num_records"])
        run_id, written, manifest_written = import_slurm_trajectories(
            sources,
            out=args.out,
            models=models,
            models_path=models_path,
            probe_mix=probe_mix,
            assets_dir=args.assets_dir,
            seed_dataset_path=args.seed_dataset_path,
            max_turns=args.max_turns,
            max_assistant_attempts=args.max_assistant_attempts,
            assistant_judge=args.assistant_judge,
            store_reasoning=not args.no_store_reasoning,
            random_seed=args.random_seed,
            probe_options=probe_options,
            skip_existing=not args.no_skip_existing,
            panel_path=Path(args.panel) if args.panel else None,
            trajectories_requested=dict(requested) or None,
            source_invocation=f"data_designer_slurm:{handle.job_id}",
        )
        if not written:
            print("no new trajectories generated")
            return 0
        print(f"imported {written} trajectories into run={run_id} under {args.out}")
        if manifest_written is not None:
            print(f"  manifest:      {manifest_written}")
        print(
            f"\nNext step: score them\n  usersim eval --run {run_id} \\\n"
            f"    --trajectories {args.out} --out output/evaluations --scorers auto"
        )
        return 0

    def _import_hint(handle, batch_manifest) -> str:
        runs = handle.detail.get("runs") or ()
        if not runs:
            return ""
        target = batch_manifest if batch_manifest is not None else runs[0]["run_dir"]
        return (
            f"\nNext step: once finished, import the Slurm output into User Sim\n"
            f"  usersim simulate --import-slurm {target} \\\n"
            f"    --models {models_path} --out {args.out}"
        )

    batch_metadata: dict[str, Any] | None = None
    if backend_name == "slurm":
        run_locales = _locales_from_panel(args.panel) if args.panel else list(args.locale or [])
        requested_map = {
            locale: (_count_rows_for_locale(args.panel, locale) if args.panel else int(args.num_rows))
            for locale in run_locales
        }
        batch_metadata = {
            "probe_mix": probe_mix,
            "max_turns": args.max_turns,
            "max_assistant_attempts": args.max_assistant_attempts,
            "assistant_judge": args.assistant_judge,
            "store_reasoning": not args.no_store_reasoning,
            "random_seed": args.random_seed,
            "probe_options": probe_options,
            "assets_dir": str(args.assets_dir) if args.assets_dir is not None else None,
            "seed_dataset_path": str(args.seed_dataset_path.resolve()) if args.seed_dataset_path is not None else None,
            "panel_path": str(Path(args.panel).resolve()) if args.panel else None,
            "trajectories_requested": requested_map,
        }

    return execute_backend_job(
        backend,
        JobSpec(
            name="simulate",
            params=params,
            callable_=lambda: _simulate_to_parquet(**call_kwargs),
        ),
        out=args.out,
        wait=bool(getattr(args, "wait", False)),
        poll_interval=float(getattr(args, "poll_interval", 15.0)),
        batch_kind="simulate" if backend_name == "slurm" else None,
        batch_metadata=batch_metadata,
        on_complete=_on_slurm_complete if backend_name == "slurm" else None,
        next_import_hint=_import_hint if backend_name == "slurm" else None,
    )


def _materialize_inputs(args, models, probe_mix: dict[str, float], probe_options: dict[str, dict[str, Any]]) -> int:
    """CLI adapter for the public no-model-call materialization seam."""
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd

    from usersim.cli._persona_language import persona_datasets_dir, persona_language_filter
    from usersim.cli._pipeline import _sample_persona_rows, materialize_episode_inputs
    from usersim.engine.core.locale import persona_dataset_locale

    locales = _locales_from_panel(args.panel) if args.panel else list(args.locale or [])
    verify_probe_assets(probe_mix, locales, args.assets_dir)
    if (report := persona_dataset_report(locales)) is not None:
        raise ConfigError(report)

    common_kwargs = dict(
        models=models,
        assets_dir=args.assets_dir,
        probe_mix=probe_mix,
        random_seed=args.random_seed,
        seed_dataset_path=args.seed_dataset_path,
        match_persona_language=args.match_persona_language,
        max_turns=args.max_turns,
        max_assistant_attempts=args.max_assistant_attempts,
        assistant_judge=args.assistant_judge,
        store_reasoning=not args.no_store_reasoning,
        probe_options=probe_options,
    )
    counts = {
        locale: (_count_rows_for_locale(args.panel, locale) if args.panel else args.num_rows) for locale in locales
    }

    if len(locales) <= 1:
        rows = [
            row
            for locale in locales
            for row in materialize_episode_inputs(locale=locale, num_rows=counts[locale], **common_kwargs)
        ]
    else:
        # Group locales that share the same underlying persona Parquet + filter
        # (for example, en_IN and the India language variants) so each dataset
        # is opened once, and sample distinct datasets concurrently.
        datasets_root = persona_datasets_dir()
        groups: dict[tuple[str, str], list[str]] = {}
        for locale in locales:
            p_locale = persona_dataset_locale(locale, datasets_dir=datasets_root)
            flt = persona_language_filter(p_locale, locale, match_language=args.match_persona_language)
            key = (p_locale, json.dumps(flt, sort_keys=True) if flt else "")
            groups.setdefault(key, []).append(locale)

        def _run_group(group_key: tuple[str, str], group_locales: list[str]) -> dict[str, list[dict[str, Any]]]:
            if len(group_locales) == 1:
                loc = group_locales[0]
                return {loc: materialize_episode_inputs(locale=loc, num_rows=counts[loc], **common_kwargs)}
            total = sum(counts[loc] for loc in group_locales)
            persona_df = _sample_persona_rows(
                persona_locale=group_key[0],
                conversation_locale=group_locales[0],
                num_rows=total,
                models=models,
                match_persona_language=args.match_persona_language,
            )
            group_rows: dict[str, list[dict[str, Any]]] = {}
            offset = 0
            for loc in group_locales:
                n = counts[loc]
                slice_df = persona_df.iloc[offset : offset + n] if persona_df is not None else None
                offset += n
                group_rows[loc] = materialize_episode_inputs(
                    locale=loc,
                    num_rows=n,
                    sampled_personas=slice_df,
                    **common_kwargs,
                )
            return group_rows

        by_locale: dict[str, list[dict[str, Any]]] = {}
        workers = min(4, len(groups))
        if workers <= 1:
            for key, group_locales in groups.items():
                by_locale.update(_run_group(key, group_locales))
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_run_group, key, group_locales) for key, group_locales in groups.items()]
                for fut in futures:
                    by_locale.update(fut.result())
        rows = [row for locale in locales for row in by_locale[locale]]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".jsonl":
        out.write_text("".join(json.dumps(row, ensure_ascii=False, default=str) + "\n" for row in rows))
    elif out.suffix == ".parquet":
        pd.DataFrame(rows).to_parquet(out, index=False)
    else:
        raise SystemExit("--materialize-inputs requires --out ending in .jsonl or .parquet")
    print(f"wrote {len(rows)} resolved episode inputs to {out}")
    return 0


def _warn_missing_api_key(
    *,
    models: Any,
    args: argparse.Namespace,
    locale: str,
    assets_dir: Path | None,
    max_turns: int,
    max_assistant_attempts: int,
    assistant_judge: bool,
    probes: Sequence[str],
    probe_options: Mapping[str, Mapping[str, Any]] | None,
    store_reasoning: bool,
) -> None:
    """Warn when any hosted model alias used by this command lacks its API key."""
    from usersim.cli._slurm import local_deployment_aliases, resolve_backend_name
    from usersim.engine.models_file import warn_if_missing_api_key

    if resolve_backend_name(args) == "slurm":
        from usersim.cli._pipeline import simulator_config as _build_sim_cfg
        from usersim.engine.config import simulator_model_aliases

        sim_cfg = _build_sim_cfg(
            locale=locale,
            models=models,
            assets_dir=assets_dir,
            max_turns=max_turns,
            max_assistant_attempts=max_assistant_attempts,
            assistant_judge=assistant_judge,
            probes=probes,
            probe_options=probe_options,
            store_reasoning=store_reasoning,
        )
        msg = warn_if_missing_api_key(
            models,
            include_aliases=simulator_model_aliases(sim_cfg, models.aliases()),
            exclude_aliases=local_deployment_aliases(getattr(args, "slurm_config", None)),
        )
    else:
        msg = warn_if_missing_api_key(models)
    if msg is not None:
        logger.warning(msg)


def _run_inputs(args: argparse.Namespace, models, models_path: Path) -> int:
    """``usersim simulate --inputs``: run stored rows exactly as stored."""
    from usersim.cli._inputs import (
        load_episode_inputs,
        plan_inputs_run,
        prepare_episode_inputs,
        simulate_inputs_to_dataset,
    )

    defaults = args._stored_row_flag_defaults
    given = [flag for dest, flag in _STORED_ROW_FLAGS.items() if getattr(args, dest) != defaults[dest]]
    if given:
        raise SystemExit(
            f"--inputs runs each row with the settings it was stored with; drop {', '.join(given)} "
            "(to change them, materialize the rows again)"
        )
    try:
        inputs = prepare_episode_inputs(
            load_episode_inputs(args.inputs), assets_dir=args.assets_dir, source=args.inputs
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"--inputs {args.inputs}: {error}") from None
    verify_probe_locales(inputs.probe_locales, inputs.assets_dir)
    verify_probe_options(inputs.config.get("probe_options"))

    if args.export_builder is not None:
        from usersim.cli._slurm import export_inputs_builder

        return export_inputs_builder(export_path=args.export_builder, inputs=inputs, models=models)

    try:
        plan = plan_inputs_run(inputs, models, args.out, skip_existing=not args.no_skip_existing)
    except (OSError, ValueError) as error:
        raise SystemExit(f"--inputs {args.inputs}: {error}") from None

    config = inputs.config
    print("usersim simulate --inputs" + (" — dry run" if args.dry_run else ""))
    print(f"  inputs:        {args.inputs} ({len(inputs.rows)} rows)")
    print(f"  locales:       {sorted({row['usersim_config']['locale'] for row in inputs.rows})}")
    print(f"  probes:        {dict(sorted(Counter(str(row['probe_type']) for row in inputs.rows).items()))}")
    print(
        "  stored with:   "
        + ", ".join(
            f"{key}={config.get(key)!r}"
            for key in ("max_turns", "max_assistant_attempts", "assistant_judge", "random_seed", "store_reasoning")
        )
    )
    print(f"  assets_dir:    {inputs.assets_dir or _OWN_ASSETS}")
    print(f"  models config: {models_path}")
    print(f"  setup:         {plan.fingerprint.label}")
    if plan.matching_run is not None:
        print(f"  run_id:        {plan.matching_run} (resume; {plan.saved} of {len(inputs.rows)} rows already saved)")
    else:
        print("  run_id:        new, assigned when the first rows are saved")
    print(f"  output:        {args.out}")
    from usersim.cli._slurm import resolve_backend_name

    backend_name = resolve_backend_name(args)
    if args.dry_run and backend_name != "slurm":
        return 0

    _warn_missing_api_key(
        models=models,
        args=args,
        locale=config.get("locale", "en_US"),
        assets_dir=inputs.assets_dir,
        max_turns=config["max_turns"],
        max_assistant_attempts=config["max_assistant_attempts"],
        assistant_judge=config["assistant_judge"],
        probes=sorted({str(row["probe_type"]) for row in inputs.rows}),
        probe_options=dict(config.get("probe_options") or {}),
        store_reasoning=config["store_reasoning"],
    )

    if backend_name == "slurm":
        from contextlib import ExitStack

        from usersim.cli._inputs import replay_trajectory_id
        from usersim.cli._slurm import (
            _custom_provider_dicts,
            build_inputs_slurm_jobs,
            execute_backend_job,
            import_slurm_inputs,
        )
        from usersim.engine.core.backends import JobSpec, get_backend

        if not plan.pending:
            print("no new trajectories generated")
            return 0

        stored = {row["trajectory_id"]: (row, replay_trajectory_id(row, plan.fingerprint)) for row in inputs.rows}
        by_locale: dict[str, dict[str, tuple[dict[str, Any], str]]] = {}
        for input_id in sorted(plan.pending):
            row, new_id = stored[input_id]
            by_locale.setdefault(row["usersim_config"]["locale"], {})[input_id] = (row, new_id)

        with ExitStack() as stack:
            dry_seed_dir = (
                Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="usersim_inputs_dryrun_")))
                if args.dry_run
                else None
            )
            params: dict[str, Any] = {
                "inputs": str(Path(args.inputs).resolve()),
                "out": str(Path(args.out).resolve()),
                "models_path": str(models_path),
                "assets_dir": str(inputs.assets_dir) if inputs.assets_dir is not None else None,
                "skip_existing": not args.no_skip_existing,
                "dry_run": bool(args.dry_run),
                "custom_providers": _custom_provider_dicts(models),
                "slurm_jobs": build_inputs_slurm_jobs(
                    by_locale=by_locale,
                    inputs=inputs,
                    models=models,
                    out=args.out,
                    seed_dir=dry_seed_dir,
                ),
            }
            if getattr(args, "slurm_config", None) is not None:
                params["slurm_config"] = str(args.slurm_config.resolve())
            if getattr(args, "slurm_profile", None) is not None:
                params["slurm_profile"] = str(args.slurm_profile.resolve())
            if getattr(args, "slurm_cluster", None) is not None:
                params["slurm_cluster"] = args.slurm_cluster

            backend = get_backend(backend_name)
            batch_metadata = {
                "inputs_source": str(Path(args.inputs).resolve()),
                "assets_dir": str(inputs.assets_dir) if inputs.assets_dir is not None else None,
                "skip_existing": not args.no_skip_existing,
            }

            def _on_inputs_complete(handle, batch_manifest) -> int:
                source = batch_manifest if batch_manifest is not None else handle.detail["runs"][0]["run_dir"]
                run_id, written, manifest_written = import_slurm_inputs(
                    source,
                    out=args.out,
                    models=models,
                    models_path=models_path,
                    inputs=inputs,
                    skip_existing=not args.no_skip_existing,
                    source_invocation=f"data_designer_slurm:{handle.job_id}",
                )
                if not written:
                    print("no new trajectories generated")
                    return 0
                print(f"wrote {written} new trajectories to run={run_id} under {args.out}")
                if manifest_written is not None:
                    print(f"  manifest:      {manifest_written}")
                print(
                    f"\nNext step: score them\n  usersim eval --run {run_id} \\\n"
                    f"    --trajectories {args.out} --out output/evaluations"
                )
                return 0

            def _inputs_import_hint(handle, batch_manifest) -> str:
                target = batch_manifest if batch_manifest is not None else handle.detail["runs"][0]["run_dir"]
                return (
                    f"\nNext step: once finished, import the Slurm output into User Sim\n"
                    f"  usersim simulate --import-slurm {target} \\\n"
                    f"    --models {models_path} --out {args.out}"
                )

            return execute_backend_job(
                backend,
                JobSpec(name="simulate-inputs", params=params),
                out=args.out,
                wait=bool(getattr(args, "wait", False)),
                poll_interval=float(getattr(args, "poll_interval", 15.0)),
                batch_kind="simulate-inputs",
                batch_metadata=batch_metadata,
                on_complete=_on_inputs_complete,
                next_import_hint=_inputs_import_hint,
            )

    def job() -> int:
        try:
            result = simulate_inputs_to_dataset(
                inputs=inputs,
                models=models,
                out=args.out,
                models_path=models_path,
                skip_existing=not args.no_skip_existing,
                plan=plan,
            )
        except ValueError as error:
            # Another writer saved one of these rows with different contents
            # while this run was simulating.
            raise SystemExit(f"--inputs {args.inputs}: {error}") from None
        if not result.written:
            print("no new trajectories generated")
            return 0
        print(f"wrote {result.written} new trajectories to run={result.run_id} under {args.out}")
        print(
            f"\nNext step: score them\n  usersim eval --run {result.run_id} \\\n"
            f"    --trajectories {args.out} --out output/evaluations"
        )
        return 0

    from usersim.engine.core.backends import JobSpec, get_backend

    backend = get_backend(backend_name)
    params = {
        "inputs": str(args.inputs),
        "out": str(args.out),
        "models_path": str(models_path),
        "assets_dir": str(inputs.assets_dir) if inputs.assets_dir is not None else None,
        "skip_existing": not args.no_skip_existing,
    }
    handle = backend.submit(JobSpec(name="simulate-inputs", params=params, callable_=job))
    status = backend.poll(handle)
    if status.error is not None:
        raise status.error
    if status.state == "failed" and status.exit_code is None:
        logger.error("simulate --inputs failed on backend %r: %s", backend.name, status.message)
        return 1
    return status.exit_code or 0


def _simulate_to_parquet(
    *,
    models,
    models_path,
    panel,
    locales,
    num_rows,
    out,
    assets_dir,
    max_turns,
    match_persona_language=False,
    seed_dataset_path=None,
    probe_mix,
    random_seed,
    probe_options=None,
    skip_existing,
    max_assistant_attempts=1,
    assistant_judge=True,
    store_reasoning=True,
) -> int:
    from usersim.cli._persona_language import (
        DEFAULT_PERSONA_DATASETS_DIR,
        log_persona_language_population,
        persona_language_filter,
    )
    from usersim.cli._pipeline import build_simulator_config_builder, simulator_config
    from usersim.engine.core.locale import persona_dataset_locale
    from usersim.engine.core.manifest import write_simulator_manifest
    from usersim.engine.core.storage import (
        LEGACY_RUN_ID,
        existing_trajectory_ids,
        run_started_at,
        sampled_run_to_resume,
        save_sampled_rows,
    )

    started_at = time.time()
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # ``--no-skip-existing`` starts a fresh run; the default resumes the
    # latest run this command made. A fresh run is claimed only when its
    # first rows are saved, so a failure before then leaves no empty run.
    run_id = sampled_run_to_resume(out) if skip_existing else None
    logger.info("run_id=%s (%s)", run_id or "new", "resume" if run_id else "fresh")
    print(f"  run_id:        {run_id or 'new, assigned when the first rows are saved'}")

    # Rows already saved in the resumed run are skipped when rows are saved
    # (``save_sampled_rows`` checks again under the lock); this count is only
    # reported. Only this run counts: an id saved in another run is
    # independent of this one.
    already_done = existing_trajectory_ids(out, run=run_id) if run_id else set()
    if already_done:
        logger.info(
            "run=%s already has %d trajectories — will skip",
            run_id,
            len(already_done),
        )

    # Resolve only for a run whose mix reads a seed table. The builder also
    # enforces this for library callers, while doing it here gives the manifest
    # the exact file used and keeps other runs independent of seed tables.
    seed_dataset_path = resolve_seed_dataset_for_mix(
        probe_mix,
        assets_dir,
        seed_dataset_path,
    )

    if panel:
        run_locales = _locales_from_panel(panel)
        seed_source = Path(panel)
    else:
        run_locales = list(locales)
        seed_source = None

    # Fail before any model call rather than from inside a loader mid-run.
    # Checked here, where the run executes, since that host holds the datasets.
    verify_probe_assets(probe_mix, run_locales, assets_dir)
    if (report := persona_dataset_report(run_locales)) is not None:
        raise ConfigError(report)

    # One set of settings makes each locale's simulator column and the
    # manifest's record of it, so the manifest describes the rows.
    run_settings = {
        "models": models,
        "assets_dir": assets_dir,
        "max_turns": max_turns,
        "max_assistant_attempts": max_assistant_attempts,
        "assistant_judge": assistant_judge,
        "store_reasoning": store_reasoning,
        "random_seed": random_seed,
        "probe_options": probe_options,
    }
    total_written = 0
    # What the persona sampler actually narrowed to, per locale. Recorded
    # rather than the flag: the two disagree wherever the corpus has no
    # language column, and the value differs between the Hindi corpora.
    applied_language_filters: dict = {}
    for locale in run_locales:
        logger.info("simulating locale=%s", locale)
        _persona_locale = persona_dataset_locale(
            locale,
            datasets_dir=DEFAULT_PERSONA_DATASETS_DIR,
        )
        _applied = persona_language_filter(
            _persona_locale,
            locale,
            match_language=match_persona_language,
        )
        if _applied:
            applied_language_filters[locale] = _applied
            log_persona_language_population(
                persona_locale=_persona_locale,
                conversation_locale=locale,
                constraint=_applied,
                datasets_dir=DEFAULT_PERSONA_DATASETS_DIR,
            )
        data_designer, builder = build_simulator_config_builder(
            locale=locale,
            probe_mix=probe_mix,
            match_persona_language=match_persona_language,
            seed_dataset_path=seed_dataset_path,
            **run_settings,
        )
        if seed_source is not None:
            n = _count_rows_for_locale(panel, locale)
        else:
            n = num_rows
        # Data Designer names a batch's artifacts by the second it started, so
        # two runs in one directory could share them; each batch gets its own
        # folder, removed once its rows are loaded.
        with tempfile.TemporaryDirectory(prefix="usersim_simulate_") as artifacts:
            df = data_designer.create(builder, num_records=n, artifact_path=artifacts).load_dataset()
        df = clear_seed_columns_of_other_probes(
            df, probe_mix=probe_mix, assets_dir=assets_dir, seed_dataset_path=seed_dataset_path
        )
        # Per-locale atomic write: this locale's partition lands on
        # disk before the next locale starts. A crash mid-run leaves
        # earlier locales' partitions intact and resumable (within
        # the same run id).
        claimed = run_id is None
        run_id, written = save_sampled_rows(df, out, locale=locale, run_id=run_id, started_at=started_at)
        if not written:
            logger.info("locale=%s: no new trajectories", locale)
            continue
        if claimed:
            print(f"  run_id:        {run_id}")
        total_written += written
        logger.info(
            "locale=%s: wrote %d new trajectories",
            locale,
            written,
        )

    if total_written == 0:
        print("no new trajectories generated")
        return 0

    print(f"wrote {total_written} new trajectories to {out}")
    print(
        f"\nNext step: score them\n  usersim eval --run {run_id} \\\n    --trajectories {out} --out output/evaluations"
    )

    if run_id == LEGACY_RUN_ID:
        # The bare layout has no run folder to hold a manifest.
        logger.info("run=%s is the bare legacy layout; no run manifest written", run_id)
        return 0

    # Write the run manifest. ``started_at_epoch`` is when the invocation
    # that made the run started, kept in the run's record. First-writer-wins:
    # a resume into a run that already has a manifest is a noop.
    # ``trajectories_requested`` is the per-locale request count from this
    # invocation; the manifest's ``trajectories_completed`` comes from
    # re-reading the parquet partitions for this run.
    requested_per_locale: dict[str, int] = {l: int(num_rows) for l in run_locales} if num_rows else {}
    try:
        manifest_path_written = write_simulator_manifest(
            run_id=run_id,
            started_at_epoch=run_started_at(out, run_id) or int(started_at),
            trajectory_root=out,
            models_config=models,
            models_config_path=models_path,
            sim_config=simulator_config(locale=run_locales[0], **run_settings),
            locales_requested=run_locales,
            probe_mix=probe_mix,
            seed_dataset_path=seed_dataset_path,
            panel_path=Path(panel) if panel else None,
            assets_dir=Path(assets_dir).resolve() if assets_dir is not None else None,
            trajectories_requested=requested_per_locale,
            persona_language_filters=applied_language_filters,
        )
        print(f"  manifest:      {manifest_path_written}")
    except Exception as e:  # pragma: no cover — defensive: never fail a run on manifest issues
        logger.warning("failed to write run manifest: %s", e)
    return 0


def _locales_from_panel(panel_path: Path) -> list[str]:
    """Read the unique locales from a panel parquet (single-file).

    The panel parquet is intentionally a single file, not a partitioned
    dataset. It records locales and row counts; personas and probe
    assignment are drawn at simulate time.
    """
    import pyarrow.parquet as pq

    table = pq.read_table(panel_path, columns=["locale"])
    column = table.column("locale")
    return sorted({v.as_py() for v in column if v.is_valid and v.as_py() is not None})


def _count_rows_for_locale(panel_path: Path, locale: str) -> int:
    """Count rows in the panel parquet for a given locale."""
    import pyarrow.parquet as pq

    table = pq.read_table(panel_path, columns=["locale"])
    column = table.column("locale")
    return sum(1 for v in column if v.is_valid and str(v.as_py()) == str(locale))
