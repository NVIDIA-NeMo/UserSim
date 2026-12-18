# CLI

`usersim` is an argparse driver in `usersim.cli`. Every subcommand module
exposes `register(subparsers)` and binds a `run(args)` through
`set_defaults(func=...)`, which is also the contract a contributed command
implements; see [plugins.md](plugins.md).

## Subcommands

| Command | LLM calls | What it does |
|---|:---:|---|
| `panel` | no | Sample personas into a parquet that fixes a run's locales and per-locale row counts |
| `simulate` | yes | Run the conversation simulator, write a partitioned trajectory dataset |
| `eval` | yes | Score trajectories with an LLM judge (or ensemble) and the scorers you name |
| `rescore` | no | Recompute deterministic scorers on an existing evaluation parquet |
| `select` | no | Curate trajectories into an exportable dataset |
| `report` | no | Render the capability dashboard from trajectory + evaluation parquets |
| `gen-assets` | yes | Generate an asset bank for a domain |
| `validate-assets` | no | Vet a generated bank offline |
| `evaluate-assets` | yes | Judge-scored quality scorecard for a generated bank |
| `smoke` | no | Offline end-to-end verification |
| `setup-ngc` | no | Install the NGC CLI into the project venv (Linux) |

The commands that make no LLM calls are free and work offline. `gen-assets`
and `evaluate-assets` are live, paid steps and are not needed to use the
shipped banks.

`simulate`, `eval` and `gen-assets` accept `--dry-run`, which resolves the
run's plan (for `simulate`, the models, probe mix, asset paths, toolset seed
and whether each locale's persona dataset is downloaded) and exits before the
first network call.

## Model configuration

Models are declared in TOML rather than code, so a deployment can repoint
providers without touching Python. `src/usersim/cli/models_default.toml` is
the shipped catalog, with `models_openai.toml` and `models_openrouter.toml`
alongside it for those providers; `--models` points at your own file.
`usersim.engine.models_file` loads and validates a models file and turns it
into Data Designer model configs, so code below the CLI reads it too; the CLI
adds the `--model` and `--parallel` overrides, the model smoke test and the
prompt for missing keys.

Three aliases are required for a simulation run: `user_model`,
`assistant_model` and `judge_model`. Two more are used when a run reaches for
them: `api_response_model` for tool-calling probes and `summary_model` for the
loop's light work: summaries for context management, early-stop checks, the
pressure probe's capitulation check, and translating India-variant openings
and `financial_services` search queries.
Without it, `user_model` does that work. A probe that calls a model of its own
names the alias in `model_aliases` on its class, as `financial_services` does
for the model that embeds its search queries: each declared alias the file
defines reaches the probe, and one it lacks is left out. `eval` requires
`evaluator_model`, kept distinct from `judge_model` so the in-sim gate and the
post-hoc rubric can be sized independently. A missing required alias fails at
config construction, not mid-run.

`usersim.engine.model_catalog` holds per-model inference defaults: temperature,
top_p, max_tokens, and any model-family-specific `extra_body`. A TOML row
overrides the catalog per field, and the row is self-describing for
anything it sets.

`replay_reasoning = true` on the `assistant_model` row sends the assistant
the reasoning of its own earlier messages, for a model trained to receive it.
It becomes `ConversationSimulatorConfig.replay_assistant_reasoning`, because
Data Designer's model configs take no extra fields. A setup that cannot
replay fails at config construction:
- the switch on another alias
- `--no-store-reasoning`
- a provider that is not OpenAI-compatible

A model override that changes the assistant's model turns it off unless the
override sets it.

It only helps where the endpoint passes `reasoning_content` on earlier
assistant messages through to the model; a server or chat template that
drops earlier thinking makes it a no-op.

## Failure handling

`usersim.engine.errors.ConfigError` is a `ValueError` subclass, never a
`SystemExit`, so library callers can catch it. `main()` catches it at the
boundary and prints a message rather than a traceback, exiting 2.

`simulate`, `panel` and `simulate --materialize-inputs` sample personas from
the Nemotron-Personas datasets Data Designer manages, so each locale's dataset
is checked before the first model call. A dataset that isn't downloaded raises
a `ConfigError` naming the `data-designer download personas` command that
fetches it, and a locale Data Designer has no dataset for raises one listing
the locales it has. An India language variant needs the `en_IN` dataset.
`--dry-run` reports the same without failing, and
`simulate --inputs` replays the personas stored on each row, so it needs no
dataset.

## Execution backends

`simulate` and `eval` route execution through an `ExecutionBackend`:

- `local` (default): runs in-process.
- `slurm`: submits runs through Data Designer's optional `data-designer[slurm]`
  extension (`--slurm-config`, `--slurm-profile`, `--slurm-cluster`, `--wait`).
  See [`docs/slurm.md`](../docs/slurm.md).

Both commands also support `--export-builder` (to write a scoped standalone
`builder.yaml` for direct `data-designer slurm` workflows) and `--import-slurm`
(to ingest a completed Data Designer Slurm run directory or merged Parquet
output into User Sim's Hive-partitioned store).

`--backend` takes its choices from the registry, so an installed backend
appears in `--help` without editing the CLI. Validation (model config, probe
mix, asset pre-flight) happens before submission, so a bad configuration fails
on your machine rather than after a job reaches a scheduler.
