# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``usersim eval`` — run the trajectory-evaluator over a trajectory parquet.

Drives the ``trajectory-evaluator`` Data Designer plugin. The judge
ensemble is configured via ``--judges`` (a comma-separated list of
DD model aliases, optionally suffixed with a ``:family`` hint to satisfy
the ensemble-diversity validator). Axes default to "all axes applicable
to each row's probe_family"; pass ``--axes`` to restrict.

Re-runs replace the evaluator partition for the selected run id before
writing fresh rows, so stale eval files cannot accumulate alongside
new ones.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable

from usersim.engine.evaluator.prompts import EVAL_PROMPT_VERSION

logger = logging.getLogger("usersim.cli.eval")

#: Seed for ``--num-records-per-locale`` sampling, recorded with each pass.
_SAMPLE_SEED = 42

#: Trajectory columns reattached to every evaluator row for partitioning and joins.
_KEY_COLS = ("trajectory_id", "locale", "probe_family")
#: How many repeated ids the warning names before it only counts the rest.
_REPEATED_IDS_SHOWN = 5


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser(
        "eval",
        help="⚖️  Run the trajectory-evaluator and write an evaluations parquet.",
        description=(
            "Score the assistant under test on a stored trajectory run "
            "with an LLM judge (or an ensemble from at least two model "
            "families, set with --judges) plus any scorers you name with "
            "--scorers. Writes one wide JSON cell per row."
        ),
    )
    p.add_argument(
        "--trajectories",
        type=Path,
        required=True,
        help="Input trajectory parquet (output of `usersim simulate`).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output evaluator dataset root. Becomes a Hive-partitioned "
            "directory tree: "
            "<out>/run=<id>/locale=X/probe_family=Y/part-N.parquet. "
            "The run id is inherited from the trajectory run being "
            "evaluated (so evaluations + reports group naturally by run). "
            "Required unless --export-builder is set."
        ),
    )
    p.add_argument(
        "--run",
        type=str,
        default=None,
        help=(
            "Trajectory run id to evaluate. Defaults to the most-recent "
            "run under --trajectories (the typical 'eval what I just "
            "simulated' case). Pass an explicit Unix-epoch run id "
            "(e.g. 1714074853) to re-evaluate a historical run, or "
            "'latest' as an explicit alias for the default."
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
        "--judges",
        type=str,
        default="evaluator_model",
        help=(
            "Comma-separated model aliases to use as judges, each optionally "
            "suffixed with :family (e.g., evaluator_model,my_second_judge:anthropic). "
            "An ensemble of two or more judges must span at least two model "
            "families."
        ),
    )
    p.add_argument(
        "--axes",
        type=str,
        default=None,
        help=("Comma-separated axis names to score. Default: all axes applicable to each row's probe_family."),
    )
    p.add_argument(
        "--scorers",
        type=str,
        default=None,
        help=(
            "Comma-separated scorer names to run beside the judges, for "
            "example tool_use,language_compliance. Most scorers use an LLM "
            "judge; language_compliance, response_shape and refusal_basics "
            "are rule-based. 'auto' stands for those three plus the "
            "default_scorers of each probe in the run, and combines with "
            "names. Default: none."
        ),
    )
    p.add_argument(
        "--prompt-version",
        type=str,
        default=EVAL_PROMPT_VERSION,
        help="Bump to invalidate prior eval cells with a different version.",
    )
    p.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Force re-judging of all rows (overrides default skip_if_existing).",
    )
    p.add_argument(
        "--num-records",
        type=int,
        default=None,
        help=("Evaluate only the first N ordered trajectory rows. Default: evaluate the full run."),
    )
    p.add_argument(
        "--num-records-per-locale",
        type=int,
        default=None,
        help=(
            "Evaluate up to N sampled trajectory rows per locale. "
            "Default: evaluate the full run. Mutually exclusive with "
            "--num-records."
        ),
    )
    p.add_argument(
        "--output-column",
        type=str,
        default="assistant_eval",
        help="Name of the wide eval cell column (default assistant_eval).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved plan and exit.",
    )
    from usersim.cli._slurm import add_slurm_arguments

    add_slurm_arguments(p, include_backend=True, include_import=True)
    p.set_defaults(func=run)


def _parse_judges(spec: str) -> list[dict]:
    out: list[dict] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" in token:
            alias, family = token.split(":", 1)
            out.append({"alias": alias.strip(), "family": family.strip()})
        else:
            out.append({"alias": token})
    if not out:
        raise SystemExit("--judges is empty")
    return out


def _parse_csv_or_none(spec: str | None) -> list[str] | None:
    if spec is None:
        return None
    items = [x.strip() for x in spec.split(",") if x.strip()]
    return items or None


def _resolve_scorers(requested: list[str], families: Iterable[str]) -> list[str]:
    """``requested`` with ``auto`` replaced by the generic scorers and the ``default_scorers`` of the run's probes.

    ``families`` are the ``probe_family`` values of the rows being evaluated,
    each the label of the probe that wrote the row. Each name appears once,
    where it first occurs. A family that is no installed probe's label adds no
    scorer of its own, and a warning names it. A blank family names no probe,
    so it adds none and goes unnamed.
    """
    from usersim.engine.core.probes import default_scorers_by_probe
    from usersim.engine.evaluator.scorers import AUTO_SCORERS, GENERIC_SCORERS

    if AUTO_SCORERS not in requested:
        return requested
    by_family = default_scorers_by_probe()
    present = {family for family in families if family}
    unclaimed = sorted(present - set(by_family))
    if unclaimed:
        logger.warning(
            "no installed probe stores its rows under probe_family %s, so --scorers %s adds none of "
            "its scorers for those rows.",
            ", ".join(unclaimed),
            AUTO_SCORERS,
        )
    auto = [*GENERIC_SCORERS, *(name for family, names in by_family.items() if family in present for name in names)]
    resolved: dict[str, None] = {}
    for name in requested:
        resolved.update(dict.fromkeys(auto if name == AUTO_SCORERS else (name,)))
    return list(resolved)


def _choose_rows(args: argparse.Namespace, seed_path: Path) -> tuple[Any, Any, int, dict[str, Any]]:
    """The trajectory rows this pass evaluates, and how they were chosen.

    Returns their key columns in seed order, the sampled rows Data Designer
    must be seeded from under ``--num-records-per-locale`` (None when it reads
    ``seed_path`` itself), the row count, and the pass record for the
    eval-sample manifest.
    """
    import pandas as pd

    if args.num_records is not None and args.num_records_per_locale is not None:
        raise ValueError("--num-records and --num-records-per-locale are mutually exclusive")
    if args.num_records_per_locale is None:
        keys = pd.read_parquet(seed_path, columns=list(_KEY_COLS))
        _warn_on_repeated_ids(keys["trajectory_id"])
        total = len(keys)
        num_records = total if args.num_records is None else min(int(args.num_records), total)
        if num_records <= 0:
            raise ValueError("--num-records must be positive when provided")
        if num_records < total:
            return keys, None, num_records, {"mode": "first_n", "n": num_records, "n_total": total}
        return keys, None, num_records, {"mode": "full", "n": None, "n_total": total}

    per_locale = int(args.num_records_per_locale)
    if per_locale <= 0:
        raise ValueError("--num-records-per-locale must be positive when provided")
    full = pd.read_parquet(seed_path)
    _warn_on_repeated_ids(full["trajectory_id"])
    sampled = pd.concat(
        [
            group.sample(n=min(per_locale, len(group)), random_state=_SAMPLE_SEED)
            for _, group in full.groupby("locale", sort=True)
        ]
    ).sort_index()
    record = {"mode": "per_locale", "n": per_locale, "n_total": len(full)}
    return sampled[list(_KEY_COLS)].reset_index(drop=True), sampled, len(sampled), record


def _warn_on_repeated_ids(trajectory_ids: Any) -> None:
    """Warn, naming them, when ids appear more than once among the run's rows.

    One ``trajectory_id`` stands for one conversation. A writer that adds a
    restarted conversation's row beside the earlier one, instead of replacing
    it, gives that conversation two rows, and each is evaluated, so it counts
    twice. The rows are evaluated as they are; the warning says which.
    """
    counts = trajectory_ids.astype(str).value_counts()
    repeated = counts[counts > 1]
    if repeated.empty:
        return
    shown = ", ".join(f"{tid} ({n} rows)" for tid, n in repeated.head(_REPEATED_IDS_SHOWN).items())
    more = f", and {len(repeated) - _REPEATED_IDS_SHOWN} more" if len(repeated) > _REPEATED_IDS_SHOWN else ""
    logger.warning(
        "%d trajectory_id(s) appear more than once in this run: %s%s. Each copy is evaluated as a row of "
        "its own, so such a conversation can count more than once; a restarted conversation's row should "
        "replace the earlier one.",
        len(repeated),
        shown,
        more,
    )


def _report_judge_verdicts(cells: Iterable[Any]) -> bool:
    """Warn about rows with rubric axes that no judge scored; False when no row got a verdict."""
    from usersim.engine.evaluator.generator import JudgeVerdict, judge_verdict

    verdicts = [judge_verdict(cell) for cell in cells]
    missing = verdicts.count(JudgeVerdict.MISSING)
    scored = verdicts.count(JudgeVerdict.SCORED)
    if missing and not scored:
        print(
            f"usersim eval: no judge returned a verdict for any of the {missing} rows with rubric axes. "
            "Every call failed or returned output that did not parse; the warnings above say which. "
            "Check the evaluator model, then rerun the same command.",
            file=sys.stderr,
        )
        return False
    if missing:
        print(
            f"usersim eval: no judge returned a verdict for {missing} of the {missing + scored} rows "
            "with rubric axes; the warnings above say why. Rerun the same command to judge them again.",
            file=sys.stderr,
        )
    return True


def _judges_grading_themselves(judges: list[dict], models: Any, assistant_model: str | None) -> list[str]:
    """The judge aliases that run ``assistant_model``, the model whose replies they would grade."""
    if not assistant_model:
        return []
    return [
        j["alias"] for j in judges if (spec := models.get(j["alias"])) is not None and spec.model == assistant_model
    ]


def _warn_on_self_judging(judges: list[dict], models: Any, traj_root: Path, run_id: str) -> None:
    """Warn when a judge is the model the run's assistant ran, as recorded in its manifest (else the models file)."""
    from usersim.engine.config import MODEL_ASSISTANT
    from usersim.engine.core.manifest import load_run_manifest

    manifest = load_run_manifest(run_id, traj_root) if traj_root.is_dir() else None
    identity = manifest.models.get(MODEL_ASSISTANT) if manifest is not None else None
    spec = models.get(MODEL_ASSISTANT)
    assistant_model = identity.model if identity is not None else (spec.model if spec is not None else None)
    for alias in _judges_grading_themselves(judges, models, assistant_model):
        print(
            f"usersim eval: judge {alias!r} runs {assistant_model}, the model these trajectories' assistant ran, "
            "so it grades its own replies; name a different model with --judges.",
            file=sys.stderr,
        )


def run(args: argparse.Namespace) -> int:
    from usersim.engine.models_file import default_models_path, load_models_config, warn_if_missing_api_key

    models_path = args.models or default_models_path()
    models = load_models_config(models_path)

    judges = _parse_judges(args.judges)
    axes = _parse_csv_or_none(args.axes)
    scorers = _parse_csv_or_none(args.scorers) or []

    # Confirm every requested judge alias is declared in the models config.
    declared = set(models.aliases())
    missing = [j["alias"] for j in judges if j["alias"] not in declared]
    if missing:
        raise SystemExit(f"--judges references aliases not in {models_path}: {missing}; declared: {sorted(declared)}")

    from usersim.cli._slurm import resolve_backend_name

    backend_name = resolve_backend_name(args)
    if args.out is None and args.export_builder is None:
        raise SystemExit("--out is required (unless --export-builder is set)")

    if args.dry_run and backend_name != "slurm":
        print("usersim eval — dry run")
        print(f"  trajectories:  {args.trajectories}")
        print(f"  judges:        {judges}")
        print(f"  axes:          {axes if axes is not None else 'auto (per probe_family)'}")
        print(f"  scorers:       {scorers}")
        print(f"  prompt_ver:    {args.prompt_version}")
        print(f"  skip_existing: {not args.no_skip_existing}")
        print(f"  num_records:   {args.num_records if args.num_records is not None else 'all'}")
        print(f"  per_locale:    {args.num_records_per_locale if args.num_records_per_locale is not None else 'off'}")
        print(f"  output column: {args.output_column}")
        print(f"  models config: {models_path}")
        print(f"  output:        {args.out}")
        return 0

    from usersim.cli._pipeline import build_evaluator_builder, build_evaluator_config_builder
    from usersim.engine.core.storage import (
        is_partitioned_directory,
        materialize_to_temp_file,
        read_partitioned_dataset,
        resolve_run,
        run_subroot,
        write_parquet_file,
        write_partitioned_dataset,
    )
    from usersim.reporting.eval_manifest import EVAL_STORE_MANIFEST_FILENAME, record_eval_sample_pass

    # Resolve the trajectory run we'll evaluate. ``--run`` honours
    # the user's explicit pin; otherwise default to the latest run
    # under ``--trajectories``. Eval output inherits the same run id
    # so each run becomes the unit of "X's trajectories + X's evals
    # + X's reports".
    traj_path = Path(args.trajectories).resolve()
    run_id = resolve_run(traj_path, getattr(args, "run", None))
    if run_id is None:
        raise FileNotFoundError(f"no runs found under {traj_path} — run `usersim simulate` first")
    print(f"  run_id:        {run_id}")

    if args.import_slurm is not None:
        from usersim.cli._slurm import import_slurm_evaluations

        return import_slurm_evaluations(
            args.import_slurm,
            trajectories=traj_path,
            run_id=run_id,
            out=args.out,
            output_column=args.output_column,
            sample_seed=_SAMPLE_SEED,
            key_cols=_KEY_COLS,
            report_verdicts=_report_judge_verdicts,
        )

    if args.export_builder is not None or backend_name == "slurm":
        import tempfile
        from contextlib import ExitStack

        from usersim.cli._slurm import (
            _custom_provider_dicts,
            execute_backend_job,
            export_evaluator_builder,
            import_slurm_evaluations,
        )

        with ExitStack() as stack:
            traj_run_root = run_subroot(traj_path, run_id) if is_partitioned_directory(traj_path) else traj_path
            if args.export_builder is not None:
                seed_dir = args.export_builder.resolve().parent
            elif args.dry_run:
                seed_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="usersim_eval_dryrun_")))
            else:
                seed_dir = Path(args.out).resolve() / ".slurm_seeds"

            if is_partitioned_directory(traj_run_root):
                seed_dir.mkdir(parents=True, exist_ok=True)
                seed_parquet = seed_dir / f"trajectories_run_{run_id}.parquet"
                write_parquet_file(read_partitioned_dataset(traj_run_root), seed_parquet)
            else:
                seed_parquet = traj_run_root

            seed_df, sampled, num_records, sample_pass = _choose_rows(args, seed_parquet)
            if sampled is not None:
                seed_dir.mkdir(parents=True, exist_ok=True)
                sampled_path = seed_dir / f"{seed_parquet.stem}_sampled.parquet"
                write_parquet_file(sampled, sampled_path)
                seed_parquet = sampled_path

            resolved = _resolve_scorers(scorers, seed_df["probe_family"].head(num_records).dropna().astype(str))
            if resolved != scorers:
                print(f"  scorers:       {', '.join(resolved)}")
            scorers = resolved

            if args.export_builder is not None:
                return export_evaluator_builder(
                    export_path=args.export_builder,
                    models=models,
                    trajectory_parquet=seed_parquet,
                    judges=judges,
                    axes=axes,
                    scorers=scorers,
                    skip_if_existing=not args.no_skip_existing,
                    output_column=args.output_column,
                    prompt_version=args.prompt_version,
                )

            _warn_on_self_judging(judges, models, traj_path, run_id)
            builder = build_evaluator_builder(
                models=models,
                trajectory_parquet=seed_parquet,
                judges=judges,
                axes=axes,
                scorers=scorers,
                skip_if_existing=not args.no_skip_existing,
                output_column=args.output_column,
                prompt_version=args.prompt_version,
                scope_model_configs=True,
            )
            from usersim.engine.core.backends import JobSpec, get_backend

            backend = get_backend(backend_name)
            params: dict[str, Any] = {
                "trajectories": str(traj_path),
                "run_id": run_id,
                "out": str(Path(args.out).resolve()),
                "models_path": str(models_path),
                "dry_run": bool(args.dry_run),
                "custom_providers": _custom_provider_dicts(models),
                "slurm_jobs": [
                    {
                        "num_records": num_records,
                        "dataset_name": f"usersim-eval-{run_id}",
                        "builder": builder.get_builder_config().to_dict(),
                        "seed_path": str(seed_parquet.resolve()),
                    }
                ],
            }
            if args.slurm_config is not None:
                params["slurm_config"] = str(args.slurm_config.resolve())
            if args.slurm_profile is not None:
                params["slurm_profile"] = str(args.slurm_profile.resolve())
            if args.slurm_cluster is not None:
                params["slurm_cluster"] = args.slurm_cluster

            def _on_eval_complete(handle, batch_manifest) -> int:
                source = batch_manifest if batch_manifest is not None else handle.detail["runs"][0]["run_dir"]
                return import_slurm_evaluations(
                    source,
                    trajectories=traj_path,
                    run_id=run_id,
                    out=args.out,
                    output_column=args.output_column,
                    sample_seed=_SAMPLE_SEED,
                    key_cols=_KEY_COLS,
                    sample_pass=sample_pass,
                    report_verdicts=_report_judge_verdicts,
                )

            def _eval_import_hint(handle, batch_manifest) -> str:
                runs = handle.detail.get("runs") or ()
                if not runs:
                    return ""
                target = batch_manifest if batch_manifest is not None else runs[0]["run_dir"]
                return (
                    f"\nNext step: once finished, import the Slurm evaluation output\n"
                    f"  usersim eval --run {run_id} --trajectories {traj_path} \\\n"
                    f"    --import-slurm {target} --out {args.out}"
                )

            return execute_backend_job(
                backend,
                JobSpec(name="eval", params=params),
                out=args.out,
                wait=bool(args.wait),
                poll_interval=float(args.poll_interval),
                batch_kind="eval",
                batch_metadata={
                    "run_id": run_id,
                    "seed_parquet": str(seed_parquet.resolve()),
                    "sample_pass": sample_pass,
                },
                on_complete=_on_eval_complete,
                next_import_hint=_eval_import_hint,
            )

    if (msg := warn_if_missing_api_key(models)) is not None:
        logger.warning(msg)

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    _warn_on_self_judging(judges, models, traj_path, run_id)

    # Resolve the trajectory dataset for THIS run only. The
    # underlying read goes through DataDesigner's LocalFileSeedSource
    # which expects a single file; partitioned trees get materialized
    # to a temp parquet first.
    traj_run_root = run_subroot(traj_path, run_id) if is_partitioned_directory(traj_path) else traj_path
    temp_seed: Path | None = None
    temp_sample_seed: Path | None = None
    if is_partitioned_directory(traj_run_root):
        temp_seed = materialize_to_temp_file(traj_run_root)
        seed_source_path = temp_seed
    else:
        seed_source_path = traj_run_root

    try:
        import tempfile

        seed_df, sampled, num_records, sample_pass = _choose_rows(args, seed_source_path)
        if sampled is not None:
            tmp = tempfile.NamedTemporaryFile(suffix=".parquet", delete=False, prefix="usersim_eval_seed_")
            tmp.close()
            temp_sample_seed = seed_source_path = Path(tmp.name)
            sampled.to_parquet(temp_sample_seed, index=False)

        resolved = _resolve_scorers(scorers, seed_df["probe_family"].head(num_records).dropna().astype(str))
        if resolved != scorers:
            print(f"  scorers:       {', '.join(resolved)}")
        scorers = resolved

        data_designer, builder = build_evaluator_config_builder(
            models=models,
            trajectory_parquet=seed_source_path,
            judges=judges,
            axes=axes,
            scorers=scorers,
            skip_if_existing=not args.no_skip_existing,
            output_column=args.output_column,
            prompt_version=args.prompt_version,
        )
        result = data_designer.create(builder, num_records=num_records)
        df = result.load_dataset()

        # Data Designer returns only generated columns for this plugin.
        # Reattach trajectory keys needed for partitioning and downstream
        # joins. The seed source is ordered, so row order is the join
        # contract here.
        if len(df) > len(seed_df):
            raise ValueError(
                f"Evaluator output row count {len(df)} exceeds "
                f"trajectory row count {len(seed_df)}; cannot safely reattach keys."
            )
        seed_df = seed_df.head(len(df)).reset_index(drop=True)
        df = df.reset_index(drop=True)
        for col in _KEY_COLS:
            if col not in df.columns:
                df[col] = seed_df[col]
    finally:
        if temp_sample_seed is not None and temp_sample_seed.exists():
            temp_sample_seed.unlink()
        if temp_seed is not None and temp_seed.exists():
            temp_seed.unlink()

    # Eval output lands under the SAME run id as the source
    # trajectories: ``output/evaluations/run=<id>/locale=<l>/probe_family=<f>/...``.
    eval_run_root = run_subroot(out, run_id)
    if eval_run_root.exists():
        logger.info("removing existing evaluator rows for run=%s: %s", run_id, eval_run_root)
        shutil.rmtree(eval_run_root)
    eval_run_root.mkdir(parents=True, exist_ok=True)
    write_partitioned_dataset(df, eval_run_root)
    # The report labels the run by how it was sampled, so a partial pass
    # cannot be shown as a full one.
    record_eval_sample_pass(
        eval_run_root / EVAL_STORE_MANIFEST_FILENAME,
        run_id=run_id,
        random_seed=_SAMPLE_SEED,
        eval_locales=None,
        n_selected=len(df),
        trajectory_ids=df["trajectory_id"].astype(str).tolist(),
        fresh=True,
        **sample_pass,
    )
    print(f"wrote {len(df)} evaluator rows to {out}")
    if not _report_judge_verdicts(df[args.output_column]):
        return 1
    print(
        f"\nNext step: render the report\n"
        f"  usersim report --run {run_id} \\\n"
        f"    --trajectories {args.trajectories} \\\n"
        f"    --evaluations {out} --out output/report"
    )
    return 0
