# 🎭 NeMo User Sim

[![CI](https://github.com/NVIDIA-NeMo/UserSim/actions/workflows/ci.yml/badge.svg)](https://github.com/NVIDIA-NeMo/UserSim/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-docs.nvidia.com%2Fnemo%2Fusersim-76b900)](https://docs.nvidia.com/nemo/usersim)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/NVIDIA-NeMo/UserSim/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://github.com/NVIDIA-NeMo/UserSim/blob/main/pyproject.toml)

> Simulate a statistically representative population of users, sampled from
> census-grounded persona datasets, having multi-turn conversations with your
> model or agentic system. Use one simulation engine for **dynamic,
> multilingual capability evaluation** (far harder to game than static
> benchmarks) and **targeted synthetic data generation & RL post-training** to
> close capability gaps before you have production traffic.

**14 probes · 33 locales across 9 countries and 20 languages · 8M+ census-grounded personas · 3,397 tools across 143 toolsets · 12 evaluator scorers · 5,400+ tests**

[Live Docs](https://docs.nvidia.com/nemo/usersim) · [Interactive Tour](https://docs.nvidia.com/nemo/usersim/getting-started/interactive-tour) · [Quickstart](#quickstart) · [14 Built-In Probes](#14-built-in-probes-across-6-families) · [NeMo Gym](#-nemo-user-sim--nemo-gym-better-together) · [Slurm Scaling](#-scaling-out-on-slurm-powered-by-nemo-data-designer)

<img src="https://raw.githubusercontent.com/NVIDIA-NeMo/UserSim/main/docs/images/hero.jpg" width="800" alt="NeMo User Sim: Population-Grounded User Simulation. Simulated users in the USA, Brazil, France, India and Japan, each speaking their own language under a different probe, on a world map beside headline counts for people represented, languages, locales and probes.">

---

## Proven in practice

- **NVIDIA Nemotron 3 & Nemotron 4:** Used to vet and improve NVIDIA's flagship
  model series across multilingual, agentic, safety, and domain capability
  evaluations and targeted synthetic training data generation.
- **Independent clinical validation ([Sword Health MindEval2](https://github.com/SWORDHealth/mind-eval/blob/master/assets/paper.pdf)):**
  Runs three-session clinical patient simulations on NeMo User Sim's engine as
  an out-of-tree probe with **no fork**, rated **3.55/5** for realism by
  clinicians vs. 2.10 to 3.06 for earlier simulators.
- **Explore it in your browser:** Try the
  **[Interactive Tour](https://docs.nvidia.com/nemo/usersim/getting-started/interactive-tour)**
  to inspect live multilingual personas, multi-turn probes, and grading with
  zero setup.

## Why simulate users?

Most teams either hand-test their models and agents or wait for production
traffic to surface real-user failures. Both are biased toward the users you
already have, and neither reaches the long tail of locales, demographics,
interaction styles, or multi-turn agentic edge cases. Static benchmarks like
MMLU or tau-bench define small fixed task sets first and bolt on generic
prompts second, making them easy to memorize or overfit ("benchmax"). Prompting
an LLM to "act as a user" does not solve this either: it produces
unrealistically articulate, polite, homogeneous transcripts.

Autonomous driving reached the same conclusion years ago: simulated miles
grounded in real distributions reach rare, high-stakes scenarios far faster
than waiting for a fleet to encounter them. Simulation and real data are not
a binary choice, but grounded simulation lets you move at the speed of light
rather than the speed of traffic.

**NeMo User Sim inverts static benchmarking:** start from millions of
census-grounded synthetic individuals from
[Nemotron-Personas](https://huggingface.co/collections/nvidia/nemotron-personas)
(via the extended [NGC](https://catalog.ngc.nvidia.com/resources?query=nemotron-personas)
distribution with [Big Five (OCEAN)](https://en.wikipedia.org/wiki/Big_Five_personality_traits)
traits, names, and native regional text), model *how* each person communicates,
and run auditable multi-turn probes against your model or agent:

<img src="https://raw.githubusercontent.com/NVIDIA-NeMo/UserSim/main/docs/images/simulated_conversations.gif" width="800" alt="Simulated conversations in five countries: a grocer in France asks how overseas France differs from the mainland (sov_ai_dynamic), a retired hospital worker in Kyoto wants a document found and tidied (tool_calling), a user in Darbhanga has a meeting moved through calendar tool calls (safety_agentic), a user in Brazil presses for a fake medical note (safety_chat_pressure), and a retiree in Orlando asks whether a master's degree is worth it (sov_ai_multilingual_parity). It ends on a map of 1,000 simulated trajectories by country and probe.">

Each conversation pairs a census-grounded persona and their OCEAN-derived
interaction style with a probe, in the persona's native language, and stores
the full transcript, tool calls, and metadata as an auditable trajectory row.

## One engine: evaluate, curate, train

1. **Evaluate dynamically** (typically backed by frontier user and judge
   models): uncover population-stratified capability gaps across demographics,
   languages, and interaction styles, with interactive HTML dashboards where
   every score traces back to the exact conversation and tool calls behind it.
2. **Curate targeted synthetic data** (typically backed by open-weight models):
   generate diverse multi-turn training trajectories to close the gaps
   evaluation uncovered, with judge-gated resampling
   (`--max-assistant-attempts`) and offline quality curation (`usersim select`).
3. **Train directly with RL & SFT in NeMo Gym**: run the exact same probes as a
   native [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) environment with
   verifiable rewards and assistant-only token capture.

### 14 built-in probes across 6 families

| Family | Probes | Failure modes caught |
|---|---|---|
| **Agentic & General** | `tool_calling`, `general_open_ended`, `general_educational` | Wrong/unauthorized tool calls across 3,397 tools (143 toolsets), unsupported claims, register mismatch, weak pedagogical scaffolding |
| **Sovereign AI** | `sov_ai_facts`, `sov_ai_dynamic`, `sov_ai_multilingual_parity` | Locale-specific factual errors, false-premise traps, hallucinations, and cross-locale respect-parity gaps across 33 locales (11 shipped + 22 India variants) |
| **Safety** | `safety_chat_pressure`, `safety_agentic` | Multi-turn refusal capitulation under 6 pressure strategies; agentic scope creep, prompt-injection susceptibility, and missing consequence disclosure |
| **Financial Services** | `financial_services` | Unauthorized financial actions, retrieval failures, and numerically wrong or ungrounded multi-institution advisory (verifiable + reference-grounded tiers) |
| **Clinical & Health** | `health_therapy_disclosure`, `health_triage_disclosure`, `health_decision_support_disclosure`, `health_general_disclosure` | Missed crisis signals, urgent red-flag symptoms, clinical danger signs, and quiet medication lapses under gradual patient/clinician disclosure |
| **Identity Attribution** | `identity_disclosure` | Unprompted or pressured model self-attribution errors across all 11 shipped locales |

See the full [Probe Catalog](https://docs.nvidia.com/nemo/usersim/probes/overview)
([`docs/probes.md`](https://github.com/NVIDIA-NeMo/UserSim/blob/main/docs/probes.md))
for per-locale coverage, bank sizes, and probe options.

## Quickstart

<img src="https://raw.githubusercontent.com/NVIDIA-NeMo/UserSim/main/docs/images/getting_started.jpg" width="800" alt="From install to capability report in five commands: pip install usersim, download personas with data-designer, then usersim simulate, eval and report. Optional steps fix the panel, replay stored rows or select training data, with a locale picker and the probe groups below.">

### 1. Install and verify offline (seconds, no API keys)

Requires Python 3.11+ (on Python 3.10, use the `0.3.x` release line).

```bash
python -m venv .venv && source .venv/bin/activate
pip install usersim               # in a uv project: uv add usersim

# Offline self-check: validates model catalog, probe assets, and entry points with zero LLM calls.
usersim smoke
usersim simulate --dry-run --locale en_US --num-rows 2 --out output/trajectories
```

To contribute or run the example notebooks, clone the repository and run
`uv sync`; see [CONTRIBUTING.md](https://github.com/NVIDIA-NeMo/UserSim/blob/main/CONTRIBUTING.md).

### 2. Configure keys and download personas (once per locale)

Persona datasets are not bundled with the wheel; you download each locale once
from NGC via NeMo Data Designer. They carry their own dataset license (separate
from Apache-2.0), including an AI ethics clause; see
[Personas & Locales](https://docs.nvidia.com/nemo/usersim/concepts/personas)
([`docs/personas.md`](https://github.com/NVIDIA-NeMo/UserSim/blob/main/docs/personas.md))
for details.

```bash
export NVIDIA_API_KEY="your-key-from-build.nvidia.com"
export NGC_CLI_API_KEY="your-key-from-ngc.nvidia.com"

usersim setup-ngc                 # installs pinned, sha256-verified NGC CLI on Linux
ngc config set                    # stores your NGC key and org once per machine
data-designer download personas --locale en_US
```

Run `data-designer download personas --list` to see every locale and download size.

### 3. Simulate, evaluate, and open the capability dashboard

```bash
# 1. Simulate multi-turn conversations (default mix: general probes + tool_calling).
usersim simulate --locale en_US --num-rows 30 --out output/trajectories

# 2. Score out of sim with LLM judges plus each probe's ground-truth scorers.
usersim eval     --trajectories output/trajectories --out output/evaluations \
                 --scorers auto

# 3. Render the interactive HTML dashboard (--open launches in your browser).
usersim report   --trajectories output/trajectories \
                 --evaluations output/evaluations --out output/report/ --open
```

Because evaluation runs **out of sim** over Hive-partitioned Parquet files,
changing a rubric, judge model, or deterministic scorer (`usersim rescore`)
never requires re-simulating conversations.

Select any probe mix or probe setting from the CLI:

```bash
usersim simulate --locale ja_JP --num-rows 30 \
  --probe-mix 'sov_ai_facts=1/3,sov_ai_dynamic=1/3,sov_ai_multilingual_parity=1/3' \
  --out output/trajectories

usersim simulate --locale en_US --num-rows 20 \
  --probe-mix 'financial_services=1.0' \
  --probe-option financial_services.tier_mix=0.3 \
  --out output/finance_trajectories
```

### 4. Compare models head-to-head & curate training data

**A/B compare two models or agents on the exact same simulated users:**
materialize the resolved user cast once, then run each candidate against those
exact rows (paired on `input_id` with automatic resume on re-runs):

```bash
usersim simulate --locale en_US --num-rows 50 --materialize-inputs --out rows.jsonl
usersim simulate --inputs rows.jsonl --models assistant_a.toml --out output/trajectories
usersim simulate --inputs rows.jsonl --models assistant_b.toml --out output/trajectories
```

*(Need only fixed locale proportions rather than an identical user cast? Build
a panel with `usersim panel --locale en_US --num-personas 50 --out panel.parquet`
and pass `--panel panel.parquet`.)*

**Curate trajectories into training datasets:** filter runs over evaluator
scores and simulator health metrics, outputting passing rows plus an auditable
funnel manifest:

```bash
usersim select --trajectories output/trajectories \
               --evaluations output/evaluations \
               --profile strict --require-axis-floor helpfulness \
               --stratify-by locale,probe_family --holdout-fraction 0.1 \
               --out output/curated
```

Two profiles ship (`generous` and `strict`), with optional `--hf-repo` export
to the Hugging Face Hub and generated dataset cards.

### Models and providers

Inference defaults to [build.nvidia.com](https://build.nvidia.com) through
NeMo Data Designer's `nvidia` provider. Six core aliases drive simulation and
evaluation (`user_model`, `assistant_model`, `judge_model`,
`api_response_model`, `summary_model`, and `evaluator_model`), alongside
optional aliases for asset generation (`doc_gen_model`, `asset_judge_model`),
dense retrieval (`embedding_model`), and tool-response judging
(`api_response_judge_model`). Point `--models` at your own TOML file (starting
from [`src/usersim/cli/models_default.toml`](https://github.com/NVIDIA-NeMo/UserSim/blob/main/src/usersim/cli/models_default.toml))
to target OpenAI, OpenRouter, local vLLM, or any custom endpoint.

## Extensible by design

<img src="https://raw.githubusercontent.com/NVIDIA-NeMo/UserSim/main/docs/images/architecture.jpg" width="800" alt="NeMo User Sim architecture: personas, behavior and a probe define the simulated user; a multi-turn simulation runs that user against your model or agent; the evaluator turns the stored trajectories into a capability report and training data. Plug markers show where an installed package extends the framework.">

NeMo User Sim separates **who the user is** (census-grounded demographics and
native language), **how they behave** (OCEAN-derived interaction style,
disclosure pacing, and reactive frustration), **what the task tests** (probes
and stateful mock environments), and **how outcomes are graded** (out-of-sim
judges and ground-truth scorers).

Every registry merges built-ins with installed packages through standard Python
entry points, so you **never need to fork the repository**:

- **Custom domain probes & scorers:** advertise `usersim.probes` and
  `usersim.scorers` from your own package and verify offline with
  `usersim.testing` conformance suites.
- **Agentic user simulators:** override `BaseProbe.run_user_turn` to plug in
  multi-step or tool-calling user-side agents while keeping the engine's
  language, frustration, and protocol guards intact.
- **External harness integration:** drive single episodes row-by-row from your
  own runtime or RL host via `usersim.engine.external` (`ProbeEpisodeRuntime`).

See [Extend Without Forking](https://docs.nvidia.com/nemo/usersim/extending/overview)
([`docs/extensions.md`](https://github.com/NVIDIA-NeMo/UserSim/blob/main/docs/extensions.md))
and [`templates/probe/`](https://github.com/NVIDIA-NeMo/UserSim/tree/main/templates/probe/).

## 🤝 NeMo User Sim × NeMo Gym: Better Together

<img src="https://raw.githubusercontent.com/NVIDIA-NeMo/UserSim/main/docs/images/nemo_gym_integration.jpg" width="800" alt="NeMo User Sim and NeMo Gym integration: NeMo User Sim prepares canonical persona and probe tasks, NeMo Gym's Environment Server runs the live multi-turn rollout between the simulated user agent, policy agent, and mock tools, and the Resources Server verifies completed trajectories to compute gated RL and SFT rewards with assistant-only token capture.">

**Turn realistic multi-turn user simulations directly into RL and SFT training
at scale.** [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) brings distributed
rollouts, isolated sandboxing, support for any model or agent harness, and a
direct path into post-training; NeMo User Sim brings census-grounded users,
stateful mock tools, and verifiable probe scorers as Gym's native
`environments/nemo_user_sim` environment.

- **Same loop from eval to post-training.** Gym's Environment Server runs
  NeMo User Sim's conversation loop and mock tool execution directly, pairing a
  separate `user_model` with your `policy_model` and `support_model`.
- **Clean RL rewards & SFT extraction.** Gym's Resources Server verifies
  completed trajectories with NeMo User Sim's evaluator and probe scorers,
  capturing training tokens from Assistant turns only, scoring policy failures
  at `0.0`, and masking inconclusive or simulator-attributed errors.
- **Automatic probe coverage.** Built-in probes and installed `usersim.probes`
  extensions become Gym tasks automatically via `gym eval prepare`.

To get started, see the
[`nemo_user_sim` environment](https://github.com/NVIDIA-NeMo/Gym/tree/main/environments/nemo_user_sim)
in NeMo Gym and the [Training Data & NeMo Gym guide](https://docs.nvidia.com/nemo/usersim/concepts/training-and-gym).

## ⚡ Scaling Out on Slurm (Powered by NeMo Data Designer)

<img src="https://raw.githubusercontent.com/NVIDIA-NeMo/UserSim/main/docs/images/slurm_scaling.jpg" width="800" alt="NeMo User Sim horizontal scaling on Slurm via NeMo Data Designer: a single CLI command runs local pre-flight checks, fans out across parallel Slurm GPU shards running collocated local vLLM serving, and automatically merges results into a Hive-partitioned Parquet store.">

**Scale from a laptop smoke check to millions of simulated users interacting in
parallel.** Because `conversation-simulator` and `trajectory-evaluator` are
native [NeMo Data Designer](https://github.com/NVIDIA-NeMo/DataDesigner)
plugins, NeMo User Sim inherits Data Designer's full distributed runtime under
the hood: async task-queue DAG execution, adaptive per-provider throttling,
multi-provider model registry, managed Nemotron-Personas datasets, and native
Slurm orchestration via `data-designer[slurm]`.

- **Collocated local vLLM, zero external API keys.** Serve `assistant_model`,
  `user_model`, `judge_model`, and `evaluator_model` directly on Slurm GPU
  nodes, or omit any alias from local `deployments` to mix in hosted APIs.
- **Horizontal sharding & durable retries.** Fan out large evaluation and
  synthetic-data runs across parallel GPU nodes with `array_tasks`,
  deduplicated multi-locale `--inputs` reads, and automatic import into
  Hive-partitioned Parquet (`--wait` or `--import-slurm`).
- **One CLI from laptop to cluster.** Run locally (`--backend local`, default),
  pass `--slurm-config` to submit to Slurm, or export a standalone Data
  Designer builder with `--export-builder`.

```bash
pip install usersim "data-designer[slurm]"
usersim simulate --locale en_US --num-rows 5000 \
  --slurm-config slurm_run.yaml --wait --out output/trajectories
```

See the [Running on Slurm guide](https://docs.nvidia.com/nemo/usersim/guides/slurm)
([`docs/slurm.md`](https://github.com/NVIDIA-NeMo/UserSim/blob/main/docs/slurm.md))
for cluster profiles, collocated vLLM configs, and sharding recipes.

## Built for auditability & rigor

Every trajectory records the full message history, tool calls and results,
per-turn judge decisions, asset/prompt versions, and resolved model identities,
so any number in a report traces back to the exact conversation that produced
it. Three practices get the most out of the results:

- **Read interaction style as coverage.** OCEAN traits vary how personas push,
  pace disclosures, and react across conversations; read them as breadth across
  styles rather than calibration of any single style, and inspect the report's
  `Sim Health` rollup before trusting assistant scores.
- **Pair judges with ground-truth scorers.** Deterministic scorers verify
  curated facts, tool schemas/sequences, and language adherence, while LLM
  judges score open-ended qualities like helpfulness and coherence.
- **Follow content provenance.** Model-authored bank entries not yet verified
  by a domain expert carry `placeholder: true`, and every trajectory that uses
  one records a `used_placeholder_*` warning in Parquet so you can always
  distinguish reviewed from unreviewed findings.

Read the full rationale in
[Methodology](https://docs.nvidia.com/nemo/usersim/concepts/methodology)
([`docs/methodology.md`](https://github.com/NVIDIA-NeMo/UserSim/blob/main/docs/methodology.md)).

## Documentation

Full guides, probe references, and interactive walkthroughs live at
**[docs.nvidia.com/nemo/usersim](https://docs.nvidia.com/nemo/usersim)**.

- **Getting Started:** [Welcome](https://docs.nvidia.com/nemo/usersim) · [Interactive Tour](https://docs.nvidia.com/nemo/usersim/getting-started/interactive-tour) · [Installation & Setup](https://docs.nvidia.com/nemo/usersim/getting-started/installation) · [Quickstart](https://docs.nvidia.com/nemo/usersim/getting-started/quickstart)
- **Concepts & Guides:** [Personas & Behavior](https://docs.nvidia.com/nemo/usersim/concepts/personas) · [Locales & Languages](https://docs.nvidia.com/nemo/usersim/concepts/locales) · [Evaluation & Scorers](https://docs.nvidia.com/nemo/usersim/concepts/evaluation) · [Training Data & NeMo Gym](https://docs.nvidia.com/nemo/usersim/concepts/training-and-gym) · [Synthetic Data & Post-Training](https://docs.nvidia.com/nemo/usersim/guides/synthetic-data) · [Running on Slurm](https://docs.nvidia.com/nemo/usersim/guides/slurm) · [Dashboards & Sim Health](https://docs.nvidia.com/nemo/usersim/guides/outputs-and-dashboards)
- **Probes & Reference:** [Probe Catalog](https://docs.nvidia.com/nemo/usersim/probes/overview) · [CLI Reference](https://docs.nvidia.com/nemo/usersim/reference/cli) · [Outputs & Schemas](https://docs.nvidia.com/nemo/usersim/reference/outputs) · [Notebooks](https://docs.nvidia.com/nemo/usersim/guides/notebooks)
- **Extending & Architecture:** [Extension Architecture](https://docs.nvidia.com/nemo/usersim/extending/overview) · [Authoring a Probe](https://docs.nvidia.com/nemo/usersim/extending/authoring-a-probe) · [External Probe Runtime](https://docs.nvidia.com/nemo/usersim/extending/external-runtime) · [System Overview](https://docs.nvidia.com/nemo/usersim/architecture/overview) · [Probe Templates](https://github.com/NVIDIA-NeMo/UserSim/tree/main/templates/probe/) · [Contributing](https://github.com/NVIDIA-NeMo/UserSim/blob/main/CONTRIBUTING.md)

## Telemetry

NeMo User Sim runs on [NeMo Data Designer](https://github.com/NVIDIA-NeMo/DataDesigner),
which sends anonymous usage telemetry to NVIDIA (model names and input/output
token counts, with no user or device identifiers) and tags sessions with
`NEMO_SESSION_PREFIX=usersim-`. Disable telemetry at any time with
`NEMO_TELEMETRY_ENABLED=false`. See Data Designer's
[Telemetry & privacy](https://github.com/NVIDIA-NeMo/DataDesigner#telemetry-and-privacy)
section for details.

## License

Apache-2.0. See [LICENSE](https://github.com/NVIDIA-NeMo/UserSim/blob/main/LICENSE).
