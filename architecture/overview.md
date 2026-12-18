# Architecture overview

Every NeMo User Sim run answers four questions in order: **who** is the user,
**how** do they behave, **what** are they trying to do, and **how well** did
the assistant handle it. Each is a separate layer you can replace without
touching the others, which is the whole design in one sentence.

<img src="../docs/images/architecture.jpg" width="800" alt="NeMo User Sim architecture: personas, behavior and a probe define the simulated user; a multi-turn simulation runs that user against your model or agent; the evaluator turns the stored trajectories into a capability report and training data. Plug markers show where an installed package extends the framework.">

**Who** comes from [Nemotron-Personas](https://huggingface.co/collections/nvidia/nemotron-personas):
synthetic individuals grounded in real census distributions, sampled from the
extended NGC version that carries the OCEAN traits, and downloaded once per
locale. Every later layer reads the persona from the row, so stored rows
(`usersim simulate --inputs`) bring the same people back under any setup.

**How** is behavior. A persona's OCEAN traits become an interaction style and
a tendency to push back when the assistant underperforms, and each persona
draws a disclosure pattern (everything up front, or a little at a time). This
is what separates a simulated population from a prompt that says "act as a
user."

**What** is a probe: the interaction pattern, the opening turn, and the
definition of failure. Fourteen ship, and a new one inherits the conversation
loop, so it declares only what is specific to it.

<img src="../docs/images/conversation_engine.jpg" width="800" alt="The conversation loop a new probe runs on: the simulated user writes a turn, filters and a judge gate check it, your model or agent replies, and a reply judge drives the user's frustration, until a stop condition ends the conversation. Hook labels mark what a probe can override, and each conversation becomes one trajectory row for the evaluator and report.">

**How well** is the evaluator, and it runs *after* simulation rather than
inside it. Trajectories land in a parquet file, and scoring reads that file.
Rewrite a rubric and re-score without re-simulating.

## The data flows one way

```
config → generation → storage → reporting → selection
```

Nothing downstream is imported by anything upstream. That constraint is why
`usersim.taxonomy` exists: capability definitions are needed at both ends:
at configuration time to validate a probe mix, and at reporting time to build
the matrix. Putting them in `reporting` would have made configuration import
the reporting layer and invert the flow. A shared package below both keeps
the arrow pointing one direction, and a test enforces it.

## Where to look

| Package | Responsibility | Detail |
|---|---|---|
| `usersim.cli` | The command surface, and resolving which models a run uses | [cli.md](cli.md) |
| `usersim.engine` | Running conversations: the loop, probes, banks, identity, storage | [engine.md](engine.md) |
| `usersim.engine.evaluator` | Scoring assistants: judges, axes, scorers | [evaluator.md](evaluator.md) |
| `usersim.reporting` | Turning parquets into a capability dashboard | [reporting.md](reporting.md) |
| `usersim.selection` | Curating trajectories into exportable datasets | [selection.md](selection.md) |
| `usersim.taxonomy` | The shared vocabulary of capabilities and evidence | above |
| `usersim.asset_gen` | Dispatching asset-bank generation to a domain's generator | [assets.md](assets.md) |
| `usersim.testing` | Conformance checks and the test harness for extensions you write | [plugins.md](plugins.md) |

Probes get their own page: [probes.md](probes.md) for the substrate,
[`docs/probes.md`](../docs/probes.md) for the catalog. The entry-point
seams that let an installed package join any registry are in
[plugins.md](plugins.md).

## Built on Data Designer

The simulator and evaluator are
[Data Designer](https://nvidia-nemo.github.io/DataDesigner/) column
generators:

- `conversation-simulator` → `usersim.engine.plugin:conversation_simulator`
- `trajectory-evaluator` → `usersim.engine.plugin:trajectory_evaluator`

You inherit Data Designer's orchestration, parallelism, provider handling and
optional Slurm execution (`data-designer[slurm]`; see
[`docs/slurm.md`](../docs/slurm.md)) rather than reimplementing them, and the
two generators compose with anything else in a Data Designer pipeline.

One naming caution: Data Designer calls its own extension mechanism
*plugins*. The seven `usersim.*` entry-point groups described in
[plugins.md](plugins.md) are a separate system, called *extensions*
throughout, so a name tells you which one you are reading about.

## Repository layout

```
src/usersim/
├── cli/               console driver; models_*.toml catalogs
├── engine/
│   ├── core/          the conversation loop, probe base classes, asset lookup,
│   │                  shared bank loaders, identity, outcomes, storage
│   ├── evaluator/     judges, axes, and the scorer registry
│   ├── probes/        the shipped probes, most with their banks, loaders and
│   │                  scorer in their own folder
│   ├── assets/        the banks of the probes that keep none of their own
│   └── plugin.py      the two Data Designer entry points
├── reporting/         capability dashboard and model comparison
├── selection/         trajectory curation and export
├── taxonomy/          capability definitions, evaluation-cell decoding
├── asset_gen/         the asset-domain registry the asset commands dispatch through
└── testing/           conformance suites for extension authors

architecture/          this directory
docs/                  guides for using the framework
templates/probe/       copy-and-edit starters, one per probe shape
tests/                 the suite; tests/engine mirrors src/usersim/engine
```
