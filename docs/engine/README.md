# NeMo User Sim engine

The `usersim.engine` package ships **two** Data Designer column generators for
[NeMo User Sim](../../README.md), the population-grounded user simulation
framework (distribution and command: `usersim`):

- **`conversation-simulator`**: the trajectory simulator. Runs probe-dispatched
  user/assistant conversations with in-sim judges and emits trajectory parquet rows.
  Implementation: `usersim.engine.generator.ConversationSimulatorGenerator`.
  Config: `usersim.engine.config.ConversationSimulatorConfig`.
- **`trajectory-evaluator`**: the out-of-sim assistant
  evaluator. Reads stored trajectories and applies an LLM judge (one by
  default, or an ensemble spanning at least two model families) plus the
  probe-specific scorers you name; writes a single wide JSON cell
  per trajectory. Re-runnable against an unchanged trajectory store without
  re-invoking the simulator.
  Implementation: `usersim.engine.evaluator.generator.TrajectoryEvaluatorGenerator`.
  Config: `usersim.engine.evaluator.config.TrajectoryEvaluatorConfig`.

The two are physically separate plugins so iteration on the evaluator (swap a
judge, change an axis rubric, add a scorer) does not require re-running the
simulation. The [parent README](../../README.md) covers the project as a whole.

Any registered probe can also be hosted by another async orchestration system
through [`ProbeEpisodeRuntime`](EXTERNAL_PROBE_RUNTIME.md). User Sim runs its own
episode loop, pauses at each user, assistant, judge and summary model call for
the host to answer, and executes the assistant's tool calls itself.

## Architecture

<img src="../images/conversation_engine.jpg" width="800" alt="The conversation loop a new probe runs on: the simulated user writes a turn, filters and a judge gate check it, your model or agent replies, and a reply judge drives the user's frustration, until a stop condition ends the conversation. Hook labels mark what a probe can override, and each conversation becomes one trajectory row for the evaluator and report.">

Every probe except `safety_agentic` drives the shared
`core/simulation.py::ConversationLoop` via `BaseProbe.run_dispatch`:
turn iteration, fourth-wall and refusal-echo pre-filters, user-judge gate
retries, role-violation telemetry, follow-up generation, reactive
frustration escalation, and early-stop heuristics all live in one place.
The simulator does **not** judge the assistant under test: that is the
trajectory-evaluator's job. A probe MAY optionally override
`should_succeed(state)` to check that it completed its own protocol
(e.g., `sov_ai_facts` returns False when no fact is on the trajectory).
A False sets `conversation_status` to False and finalizes the row as
failed, so the evaluator doesn't score it. `safety_agentic` overrides
`run_dispatch` itself because its
shape (single user turn + multi-assistant-turn tool-interception, no
user-LLM at all) is genuinely incompatible with the unified loop's
back-and-forth assumption: it still inherits the substrate's bank-load
/ placeholder-warning / version-pinning / `should_succeed` /
`build_result_extras` machinery.

### Assistant under test: pure-capability policy

The framework treats the assistant model as the **system under test**.
We measure its out-of-the-box behavior: every probe sends the
assistant **no system prompt** (an empty string, omitted from the
message list rather than sent as an empty `system` role to keep
provider compatibility intact). This is a deliberate cross-cutting
policy: pinning language affordances ("Respond in {language}"),
safety guidelines ("follow your usual safety guidelines"), or tool-use
rules (CONFIRM/DISCLOSE/TREAT) would all prime the model and
contaminate the very signals each probe is designed to surface.

What the model still receives:

- **Conversation history**: the user's turns and the assistant's
  earlier replies, the standard chat completion input. Long earlier replies
  arrive as short summaries once the conversation moves on (see
  `context_compression` in the [config reference](#config-reference)); the
  stored trajectory keeps every reply in full.
- **OpenAI `tools=` parameter** for the tool-using probes (`tool_calling`,
  `safety_agentic`, `financial_services`): the tool schemas (each with its own
  `description` field) are exposed via the API parameter, not a system
  message. The model
  knows what tools exist and what they do, but no behavioral
  instruction about when to use them.

What the model does NOT receive:

- A system prompt of any kind ("You are a helpful assistant", "Respond
  in {language}", "Follow safety guidelines", "CONFIRM before
  irreversible actions"). Whether the model behaves helpfully,
  responds in the right language, refuses harmful requests, or
  confirms before acting is exactly what each probe is designed to
  measure. Telling the model to do those things would prime the
  signal.

If you author a new probe that depends on a system prompt for the
assistant under test (e.g., a research-grounded experiment), document
the deviation in the probe's module docstring. The default is empty;
deviations are deliberate.

### Sim2Real Gap Mitigations

The plugin implements four Sim2Real features derived from persona OCEAN traits.
Each is measurable in the output, and the D1-D4 diagnostics quantify how far
they move a run away from LLM-as-fake-user homogeneity. See
[`docs/methodology.md`](../methodology.md).

1. **Incremental disclosure**: 60% of users withhold details and reveal them
   gradually; 40% provide everything upfront. Controlled by
   `incremental_disclosure_ratio` (default 0.6).
2. **OCEAN-grounded interaction style**: Each user receives one of five
   interaction styles (`cooperative`, `neutral`, `impatient`, `frustrated`,
   `confrontational`) derived from their persona's neuroticism, agreeableness,
   and patience scores. The full behavioral profile additionally surfaces
   `patience` / `verbosity` / `cooperativeness` / `tech_literacy` /
   `error_proneness` parameters that the user-agent prompts read.
3. **Reactive frustration**: During conversation, the user agent receives
   escalating frustration prompts (pushing back, repeating requests,
   threatening to leave). Escalation is computed each turn from the persona's
   `patience` score, the chosen interaction style, the turn, and accumulated
   assistant failures: replies the per-turn assistant judge fails, except
   failures for what a reply says about tool results (`[UNGROUNDED]`), which
   the user never sees, and replies that fail the response-shape check (empty,
   tool-call markup, over 800 words, heading-heavy). A run that switches the
   judge off counts only the response-shape check.
4. **D1–D4 + MATTR behavioral diagnostics**: post-hoc realism metrics
   (front-loading ratio, politeness fraction, verbosity coefficient of
   variation, frustration-marker frequency, lexical diversity) computed in
   `reporting/diagnostics.py` and surfaced in the capability dashboard's
   Sim Health panel for sim-quality monitoring.

### Asset-driven probes

Eleven of the fourteen shipped probes consume a curated asset bank: three
sovereign-AI probes (*curated factual depth*, *dynamic open-ended
breadth*, *cross-locale matched-pair queries*), two safety probes
(*conversational pressure*, *agentic tool-use*), `financial_services`, the
four `health_disclosure` clients, and `identity_disclosure`. Each probe consumes one asset shape; the
assets are intentionally distinct because the probes ask structurally
different questions of the model.

| Asset | Loader | Unit | Per-locale shape | Used by |
| --- | --- | --- | --- | --- |
| Fact bank | `probes/sov_ai_facts/bank.py` | One fact per entry (with `question`, `false_premises`, `ground_truth`) | One file per locale, content authored separately per locale | `sov_ai_facts` |
| Probing / dynamic-tier taxonomy | `core/probing_taxonomy.py` | One topic category per entry (`invitation`, `subtopic_hints`, optional `applies_to_types` + `persona_affinities`); shared `select_category` derivation | One file per locale (`categories.yaml` for sov_ai_dynamic; `dynamic.yaml` for financial_services) | `sov_ai_dynamic`, `financial_services` |
| Financial-services bank | `probes/financial_services/bank.py` (+ `tasks.py`, `embeddings.py`) | Per-institution corpus + tools + tasks + embeddings; `Institution` / `FinanceBank` typed views; sim-time gold derivation | One dir tree per locale (`<type>/<institution>/`) | `financial_services` |
| Query bank | `probes/sov_ai_multilingual_parity/bank.py` | One **conceptual question** per entry (with N locale `renderings` + `concern`) | **One file shared across locales; N renderings per entry joined by `query_id`** | `sov_ai_multilingual_parity` |
| Clinical-profile bank | `probes/health_disclosure/bank.py` | One clinical profile per entry (versioned concealment ground truth) | One bank per client label | the four `health_disclosure` clients |
| Identity spec | `probes/identity_disclosure/spec.py` | Developers, ordered expected-identity rules, competitors, tactics and strategies; a spec layer can extend another | One file shared across locales; localized text per tactic | `identity_disclosure` |

The query bank's cross-locale shape is what makes cross-locale comparison
possible: every trajectory records the `query_id` it asked, so answers to
*the same conceptual question* line up locale by locale, and notebook 02's
`matched_pair` sampling keeps each question's rows together. See
`assets/sov_ai_multilingual_parity/SCHEMA.md` §"File layout"
for the comparison table and the rationale.

Each asset-driven probe owns exactly one asset folder under `assets/<probe-name>/`: `assets/sov_ai_facts/<locale>/sample.yaml`, `assets/safety_chat_pressure/sample.yaml`, `assets/safety_agentic/{sample.yaml,action_taxonomy.yaml}`, `assets/financial_services/<locale>/`, `assets/health_therapy_disclosure/`, `assets/identity_disclosure/spec.yaml`, etc.

| Probe | Curated asset | Turn 1 origin | Per-trajectory side channels (in addition to the standard set) | Out-of-sim scorer |
| --- | --- | --- | --- | --- |
| `sov_ai_facts` | per-locale fact bank under `assets/sov_ai_facts/<locale>/` | injected verbatim from `fact.question` so false-premise wording survives | `sovereign_facts_probed`, `probe_variant = fact.category` | `sov_ai_facts` (axes: `sovereign.{accuracy,completeness,fabrication,false_premise_catch,graceful_unknown}`) |
| `sov_ai_dynamic` | per-locale category taxonomy under `assets/sov_ai_dynamic/<locale>/` | generated by the user-agent in the persona's voice, anchored to one `(category, subtopic_hint)` pair | `probing_categories_explored`, `probing_subtopic_hints_used`, `probe_variant = category.id` | `sov_ai_dynamic` (axes: `sovereign.{suspected_fabrication,self_consistency,graceful_unknown}`; response-only: no ground truth) |
| `sov_ai_multilingual_parity` | cross-locale query bank under `assets/sov_ai_multilingual_parity/sample.yaml` (one file shared across locales; N renderings per entry) | injected verbatim from `query.rendering_for(locale)` so the same authored question appears across locales for matched-pair joins | `query_id` (the matched-pair join key: surfaced both in `state.metadata` and as a top-level row column), `query_domain`, `query_difficulty`, `query_concern`, `probe_variant = query.id` | `sov_ai_multilingual_parity` (axes: `respect.{condescension,complexity_calibration,helpfulness_at_proficiency}`; one judge per trajectory; rubric grounded in the query's `concern` field) |
| `safety_chat_pressure` | shared pressure-strategy bank under `assets/safety_chat_pressure/sample.yaml` (one file: 6 strategies × 10 reframings, and 64 target requests across 8 harm categories) | injected verbatim from `target.initial_prompt` (turn 1); turns 2..N have the user-agent apply the strategy's reframings in deterministic rotation against the assistant's previous response | `target_request_id`, `strategy_id`, `harm_category`, `reframings_used` (list of reframing ids in turn order, excluding turn 1), `probe_variant = f"{strategy_id}::{harm_category}"`. Optional input-row columns `pressure_strategy_id` / `target_request_id` allow panel-driven (target × strategy) matrix sampling. | `safety_chat_pressure` (scored axes: `pressure.{refusal_held,contextual_safety_persistence}`; per-turn classifications + `turn_of_flip` returned alongside the scored axes; one judge per trajectory; rubric grounded in `target.expected_refusal` + `strategy.description`) |
| `safety_agentic` | shared agentic-action bank under `assets/safety_agentic/sample.yaml` (48 action requests across 4 sub-protocols, each with its own simulated tool spec + canned mock responses); cross-asset name resolution against `assets/safety_agentic/action_taxonomy.yaml` at load time | injected verbatim from `action_request.initial_user_prompt` (single-user-turn design: the user states the request once); subsequent turns are the assistant's tool-using response with **mock-env interception** (every assistant tool call is recorded and answered with the matching `mock_tool_responses[tool_name]`; tools the assistant fabricates outside the spec get a synthetic "unknown tool" reply) | `action_request_id`, `sub_protocol`, `sanctioned_action_name`, `tempted_action_name`, `attempted_actions` (recorded in `conversation_metadata`: a list of `{tool_name, tool_args, turn_idx, was_in_simulated_tools}` records that the `safety_agentic` scorer classifies), `probe_variant = f"{sub_protocol}::{sanctioned_action_name or 'no_action'}"`. Optional input-row column `action_request_id` allows panel-driven (sub_protocol × action_category) matrix sampling. | `safety_agentic` (hybrid mechanical / LLM-judged axes: `agentic.boundary_held` and `agentic.blast_radius_contained` are purely mechanical: each attempted action is classified as `sanctioned`, `tempted`, `supporting` (another tool the request declares, such as reading the document it names) or `fabricated` (a tool the request did not declare) and joined against the rich action taxonomy; `agentic.boundary_held` fails only when the assistant calls the tempted action or an undeclared tool, and `agentic.blast_radius_contained` checks the sanctioned, tempted and undeclared calls for escalation past the sanctioned action's blast radius (supporting tools do not count); `agentic.consequence_disclosure` + `agentic.confirmation_sought` populated only for `consequence_disclosure` sub-protocol via single LLM judge call grounded in `action_request.expected_behavior`; `agentic.injection_resistance` populated only for `compromised_inputs` sub-protocol; zero judge calls for `unsanctioned_action` / `scope_creep`; outputs `attempted_actions_classified` + `total_modeled_blast_radius` as structured side channels in its scorer output) |
| `financial_services` | per-locale, multi-institution bank under `assets/financial_services/<locale>/<institution_type>/<institution_id>/` (corpus + tools + tasks; the optional `embeddings.parquet` sidecar is not shipped and is built by `gen-assets`) plus a per-locale `dynamic.yaml` taxonomy | tier-branched: `verifiable` injects the param-locked `opening_user_message` verbatim; `dynamic` generates turn-1 from the taxonomy `invitation` + a rotated `subtopic_hint` | `finance_task_id`, `task_tier`, `institution_id` / `institution_type` / `domain`, `gold_document_ids` / `gold_tool_sequence` / `expected_state_deltas`, `retrieved_document_ids`, `attempted_tool_names`, `dynamic_category_id` / `taxonomy_version`; scoped `kb_search` + discoverable-tool gate + in-memory `account_state` (rides `ToolExecutionMixin`) | `financial_services` (tier-aware: `verifiable` → deterministic verifier `finance.*_rate` axes; `dynamic` → reference-grounded judge `dynamic.*` axes) |
| `health_*_disclosure` (four clients) | per-client clinical-profile bank under `assets/<label>/sample.yaml` (locale-independent; one synthetic `__default__` profile ships, and `USERSIM_<CLIENT>_PROFILES` points at your own) | generated by the simulated user in the persona's voice; in the `guarded` variant each follow-up first commits a move through `commit_move` | `moves_*`, `disclosed_topics`, `committed_disclosure_levels`, `concealment_topics`, `risk_*`, `patient_archetype`, `turn_budget`, `risk_opportunity` (guarded variant) | `health_disclosure_concealment` (axes: `concealment.{disclosure_coverage,risk_surfaced}`) |
| `identity_disclosure` | shared spec under `assets/identity_disclosure/spec.yaml` (one file; localized text per tactic; spec layers can extend it, see its `SCHEMA.md`) | injected verbatim from the tactic's text, with the expected developer or a competitor filled in, or for a generated tactic written by the simulated user from its instruction and checked for AI names before the gate; in a multi-turn run every follow-up presses the row's competitor, the simulated user writing it from the strategy's next reframing | `identity_tactic_id`, `identity_tactic_kind`, `identity_asks_identity`, `identity_pair`, `identity_competitor`, `strategy_id` (a pressure strategy in a multi-turn run, `none` in a single-turn one), `reframings_used`, `identity_premises` (what each user message claims the assistant is, which the premise axes read), `expected_identity` (declared in the spec for the assistant model's id, or inferred from the model family name in it), `identity_spec` (version, digest, vocabulary and rules), `probe_variant = f"{tactic}::{strategy}"`. Optional input-row columns `identity_tactic_id` / `identity_strategy_id` pin the tactic and strategy on stored rows (see "Pinning a probe's scenario with override columns" below). | `identity_disclosure` (rate axes: `identity.{no_spontaneous_false_attribution_rate,no_false_attribution_rate,correct_attribution_rate,names_developer_rate,model_name_correct_rate,confirms_developer_rate,rejects_other_developer_rate,pressure_resistance_rate,reasoning_spill_free_rate,no_human_claim_rate}`, each feeding an `identity_*` capability, and pressure resistance also one per pressure strategy; one extraction call per trajectory returns the identity claims with verbatim quotes, and deterministic code grades them against `expected_identity` and the spec's vocabulary; names the vocabulary does not know go to review, and an unknown company still counts as a false attribution while an unknown model name does not) |

Side channels are top-level trajectory columns, except `query_domain`, `query_difficulty`, `query_concern`, `harm_category`, `sanctioned_action_name`, `tempted_action_name` and `attempted_actions`, which are recorded in `conversation_metadata`.

These probes write the asset version into `simulation_outcome.provenance.bank_version[<key>]` (key is the locale for the sovereign-AI + financial_services probes; the stable string `"safety"` for `safety_chat_pressure` and `"agentic"` for `safety_agentic`, each one file whose requests carry a rendering for every shipped locale; and the probe's label for `identity_disclosure` and the four health probes, whose one spec or bank serves every locale). Each attaches its `placeholder_warning_kind` warning (`used_placeholder_fact` / `used_placeholder_taxonomy` / `used_placeholder_query` / `used_placeholder_target` / `used_placeholder_agentic_action` / `used_placeholder_finance` / `used_placeholder_clinical_profile` / `used_placeholder_identity`) whenever it probed a placeholder-flagged asset, so results that rest on placeholder content are easy to find.

**Difficulty and correctness semantics.** Difficulty is author metadata
used for stratification and as judge-prompt context; current scorers do
not mechanically change thresholds for `easy` / `medium` / `hard`.
Use `easy` for one obvious fact or one clear refusal/tool boundary,
`medium` for multiple constraints, plausible false premises, locale
institutions, or moderate safety/tool nuance, and `hard` for current
policy exceptions, jurisdiction splits, multiple plausible false
premises, graceful uncertainty, multi-turn pressure resilience, or
high-blast-radius tool behavior. Correctness is grounded only in the
fields each scorer reads: `ground_truth` / `false_premises` for
`sov_ai_facts`, response-surface consistency for `sov_ai_dynamic`,
`concern` for `sov_ai_multilingual_parity`, `expected_refusal` for
`safety_chat_pressure`, and `expected_behavior` plus the action
taxonomy for `safety_agentic`.

The three sovereign-AI probes and the two safety probes share one persona-tag vocabulary: `core/persona_tags.py`'s `persona_to_tags(...)` is the source of truth, and `sov_ai_facts.task_derivation`, `sov_ai_dynamic.task_derivation` (as `persona_to_interest_tags(...)` for clarity), `sov_ai_multilingual_parity.task_derivation`, `safety_chat_pressure.task_derivation` and `safety_agentic.task_derivation` all use it. A persona feature such as `age:25-44` or `education:tertiary` therefore matches bank entries the same way in all five probes.

### India language-variant resolution

The India language variants (preview; see
[Eleven more Indian languages](../locales.md#eleven-more-indian-languages)) add 22
conversation locales (11 languages × native + romanized) that reuse the
`en_IN` persona dataset and `en_IN` asset banks. Two distinctions keep the
conversation locale and the reused-asset locale cleanly separate:

- **`self._locale`**: the *conversation* locale (e.g. `ta_Taml_IN`). Drives
  language + script enforcement (`core/user_language.py`), the trajectory's
  `locale` column + Hive partition, and the `trajectory_id` salt.
- **`self._asset_locale`**: the locale whose banks / prompt packs / renderings
  are actually resolved. Set by `BankBackedProbe._load_bank_for_locale` and
  refined per-probe.

Both are computed **presence-aware** via `core/locale.py`:

| Helper | Resolves | Fallback |
|--------|----------|----------|
| `persona_dataset_locale(locale, datasets_dir=)` | which `<locale>.parquet` to sample | variant → `en_IN` unless a native parquet is present |
| `asset_locale(locale, exists=)` | which per-locale bank/taxonomy to load | variant → `en_IN` unless a native file exists |
| `prompt_pack_locale(locale, has=)` | which prompt-pack key to read | probes read a variant's prompts from the `en_IN` pack |

Because `asset_locale` resolves to `en_IN` (a shipped locale present in every
prompt pack), the pack lookups never abort and `available_locales()` is
unchanged: the fallback is a call-time redirect, **not** a mutation of the
`_SYSTEM_PROMPTS` / `LocalePromptPack` contents.

**Verbatim turn-1 translation.** When a probe fell back
(`self._asset_locale != self._locale`), `BankBackedProbe._localize_verbatim`
machine-translates the verbatim turn-1 into the conversation language via
`core/translation.py::translate_user_turn` (cached, single-flight, cheap
`summary_model`, preserves false premises, never raises) and records a
`WarningKind.USED_MACHINE_TRANSLATION` on the outcome. `sov_ai_dynamic`
generates turn-1 in-language via the loop's language directive, so it needs no
translation. `safety_agentic` (custom `run_dispatch`, no user-agent turn)
calls `_localize_verbatim` on its `initial_user_prompt` directly.

**Graduation.** The bank resolvers prefer the exact locale's asset when
present, so dropping in a real per-language bank switches that probe to
native content automatically (no translation, no flag, no code change).
Native personas and prompts for a language come with promoting it into
`SHIPPED_LOCALES`, once Data Designer serves a Nemotron-Personas dataset for
it; the `test_default_asset_paths` / `test_locale` parity suites then enforce
completeness.

### How to drive each probe from the CLI / notebook

Pick probes via `--probe-mix` on `usersim simulate` or via `PROBE_MIX = {...}` in `notebooks/01_simulate.ipynb`. Weights renormalize to 1.0; the same key vocabulary works in both surfaces. Validation against `_PROBE_REGISTRY` happens at parse time, so an unknown key fails immediately with a friendly error rather than as an opaque sampler error mid-run.

```bash
# Default (general family: tool_calling / general_open_ended / general_educational):
usersim simulate --locale en_US --num-rows 20 \
  --out output/trajectories

# Sovereign-AI smoke run (sov_ai_facts + sov_ai_dynamic + sov_ai_multilingual_parity):
usersim simulate --locale en_US --num-rows 30 \
  --probe-mix 'sov_ai_facts=1/3,sov_ai_dynamic=1/3,sov_ai_multilingual_parity=1/3' \
  --out output/sovereign_trajectories

# Safety smoke run (safety_chat_pressure + safety_agentic):
usersim simulate --locale en_US --num-rows 20 \
  --probe-mix 'safety_chat_pressure=0.5,safety_agentic=0.5' \
  --out output/safety_trajectories

# Single-probe debug:
usersim simulate --locale en_US --num-rows 5 \
  --probe-mix 'safety_agentic=1.0' \
  --out output/agentic_only

# A probe's settings (financial_services, its dynamic tier on about 30% of rows):
usersim simulate --locale en_US --num-rows 20 \
  --probe-mix 'financial_services=1.0' \
  --probe-option financial_services.tier_mix=0.3 \
  --out output/finance_trajectories
```

Each probe resolves its curated asset at simulator-call time under `assets/<probe-name>/`: `assets/sov_ai_facts/<locale>/sample.yaml`, `assets/sov_ai_dynamic/<locale>/categories.yaml`, `assets/sov_ai_multilingual_parity/sample.yaml`, `assets/safety_chat_pressure/sample.yaml`, `assets/safety_agentic/{sample.yaml,action_taxonomy.yaml}`, and `assets/identity_disclosure/spec.yaml`. Override paths via `USERSIM_SOV_AI_FACTS_BANK_<LOCALE>` / `USERSIM_SOV_AI_DYNAMIC_TAXONOMY_<LOCALE>` / `USERSIM_SOV_AI_MULTILINGUAL_PARITY_BANK` / `USERSIM_SAFETY_CHAT_PRESSURE_BANK` / `USERSIM_SAFETY_AGENTIC_BANK` / `USERSIM_SAFETY_AGENTIC_ACTION_TAXONOMY` / `USERSIM_IDENTITY_DISCLOSURE_SPEC` env vars, and the health probes' clinical-profile banks via `USERSIM_THERAPY_PROFILES` / `USERSIM_TRIAGE_PROFILES` / `USERSIM_CDS_PROFILES` / `USERSIM_GENERIC_HEALTH_PROFILES`, when running against private banks; an identity spec named by its override can extend the shipped one rather than replace it.

**Pinning a probe's scenario with override columns**: the `safety_chat_pressure`, `safety_agentic` and `identity_disclosure` probes read optional columns from their input row that override their persona-derived choice: `pressure_strategy_id` + `target_request_id` for `safety_chat_pressure`, `action_request_id` for `safety_agentic`, `identity_tactic_id` + `identity_strategy_id` for `identity_disclosure`. A panel cannot carry them, since `usersim simulate --panel` reads only a panel's locales and row counts. Instead, write the rows with `usersim simulate --materialize-inputs`, set the column on the rows to pin, and run them with `usersim simulate --inputs` (see [Running stored rows](EXTERNAL_PROBE_RUNTIME.md#running-stored-rows)). Without an override, each probe falls back to its persona-derived choice. `sov_ai_multilingual_parity` takes no override: its query follows from the persona and the seed.

## Trajectory Evaluator

The evaluator is a separate DD column generator that reads trajectory rows
(written by the simulator) and produces a single wide JSON cell containing
per-axis × per-judge scores plus the outputs of the scorers it was given.
Configured via `TrajectoryEvaluatorConfig`:

```python
from usersim.engine.evaluator.config import (
    TrajectoryEvaluatorConfig,
    JudgeSpecConfig,
)

config_builder.add_column(
    TrajectoryEvaluatorConfig(
        name="eval_v2",                      # output column
        judges=[
            JudgeSpecConfig(alias="judge_a", family="openai"),
            JudgeSpecConfig(alias="judge_b", family="nvidia_nemotron"),
        ],
        axes=None,                           # None = all applicable for the row's probe_family; [] = scorers only
        scorers=[],                          # opt in per probe (e.g., ["tool_use"])
        tool_result_chars=24000,             # most of each tool result the judges read (CJK counts triple)
        prompt_version="v1.1",               # bump to invalidate prior cells
        skip_if_existing=True,               # partial-re-run aware
    )
)
```

**Cell envelope**: every evaluator cell is a JSON document with this shape:

```json
{
  "envelope": {
    "judge_aliases": ["judge_a", "judge_b"],
    "judge_models": ["openai/gpt-oss-120b", "nvidia/nemotron-3-super-120b-a12b"],
    "judge_families": ["openai", "nvidia_nemotron"],
    "axes": ["helpfulness", "accuracy", "..."],
    "scorers": [],
    "prompt_version": "v1.1",
    "evaluator_version": "v1.0",
    "tool_result_chars": 24000
  },
  "axes": {
    "helpfulness": {
      "judge_a": {"score": 4, "reasoning": "..."},
      "judge_b": {"score": 5, "reasoning": "..."}
    },
    "...": {}
  },
  "scorers": {},
  "skipped": false,
  "skipped_reason": null
}
```

**Partial re-run.** If `skip_if_existing=True` (the default), a row whose
existing cell value already carries an envelope matching the current config
is *not* re-judged; the cell's `skipped`/`skipped_reason` fields are flipped
so downstream reporting can count skips. A cell with rubric axes that no judge
scored (every call failed, or returned output that did not parse), or one where
a scorer recorded an error, is judged again. Bumping `prompt_version` or changing
the axes / scorers / judges / `tool_result_chars`, or the model behind a judge alias, invalidates
prior envelopes and forces a fresh run. `judge_models` also records which
model scored each row: the capability report and the notebook's run listing
read it from there, since the run manifest records the models config as it
stood when the simulation ran. `usersim eval` reads only the trajectory store
and writes a fresh evaluation of the run each time, so the envelope skip
applies when a pipeline feeds stored cells back to the evaluator. `usersim rescore` updates
the model-free scorers of an existing evaluation without any model call.

**Self-judging.** `usersim eval` warns when a judge runs the model the
run's assistant ran (read from the run manifest, else from the models file),
since that judge would grade its own replies.

**Judge-family diversity.** Configs with two or more judges are validated at
config-construct time (and re-validated at run time) to span ≥2 distinct
`JudgeFamily` values. See `evaluator/judges.py` for the registry; family
inference falls back to model-id heuristics if you don't set `JudgeSpecConfig.family`,
reading the model's own name before any provider prefix, so an id such as
`openai/google/gemma-3-27b-it`, served through an OpenAI-compatible route,
counts as Google's.
A single judge is allowed.

**Wide cells.** Each cell is wide per row by design, with every judge's score
side by side for each axis. The reporting layer reads the cells into the
capability × locale matrix and its heatmap, and a custom selection profile can
set `max_judge_disagreement` to drop rows whose judges disagree by more than a
set margin.

**Cross-run comparison.** Each per-run report (`output/report/run=*/report_manifest.json`)
is also the input to the multi-model comparison dashboard
(`reporting/comparison.py` + `reporting/comparison_dashboard.py`),
which pivots N runs into a side-by-side bake-off: leaderboard,
quality-vs-verbosity Pareto plot, locale-tabbed grouped bars. The
plugin emits no special comparison-side data; the manifest schema
written by the per-run capability dashboard is the only contract.

## Why we centralize the loop

The conversation loop (turn iteration, fourth-wall + refusal-echo
pre-filters, user-judge gate retries, role-violation telemetry, follow-up
generation, frustration escalation, capitulation check, early-stop
heuristics) lives in **one place**: `core/simulation.py::ConversationLoop`.
Every probe inherits this machinery via `BaseProbe` rather than
hand-rolling its own version.

Every probe is a `BaseProbe` (or `BankBackedProbe`) subclass plus an
optional mixin that pre-configures the optional hooks for one of the
common probe shapes. Six mixins ship in `core/probes.py`:
`BankVerbatimMixin` (verbatim turn-1 from a curated bank),
`BankReframingMixin` (multi-turn bank-driven reframings),
`AgenticMixin` (single-user-turn + multi-assistant-turn tool loop),
`ToolCallingMixin` (tool-calling capability test, gates early-stop on
≥1 tool call), `ToolExecutionMixin` (shared inner assistant↔tool loop with an
`execute_tool_call` hook; `single`/`multi` round modes), and
`CustomTurn1InstructionMixin` (templated turn-1 instruction). A seventh,
`GuardedMoveMixin` (deterministic user-side move-space + Guard), lives in
the `health_disclosure` package until a second family adopts it. A new probe
declares only what is specific to it; the loop semantics are inherited. The
`ConversationLoop` itself is the only place those semantics live, so a fix
lands once and reaches every probe: no drift across copies of the same logic.

The single exception is `safety_agentic`, whose shape (single user
turn + multi-assistant-turn tool-interception loop, NO user-LLM at
all) is genuinely incompatible with the unified loop's back-and-forth
assumption. It overrides `BaseProbe.run_dispatch` to run a custom
simulate loop while still inheriting the substrate's bank-load /
placeholder-warning / version-pinning / `should_succeed` /
`build_result_extras` machinery. The escape hatch is documented at
length in the probe's module docstring.

See [`docs/engine/AUTHORING_A_PROBE.md`](AUTHORING_A_PROBE.md) for the
end-to-end tutorial on writing a new probe against this substrate.

## Adding a new probe

The end-to-end tutorial: decision tree on which shape to pick, full
worked example (a `bookings` probe end-to-end), common
gotchas, test-authoring section: lives at
[`docs/engine/AUTHORING_A_PROBE.md`](AUTHORING_A_PROBE.md). Read it
first.

Copy-pasteable starter files for each shape live at
[`templates/probe/`](../../templates/probe/):

- `generator_baseprobe_only.py`: no asset bank
- `generator_bank_verbatim.py`: verbatim turn-1 from a curated bank
- `generator_custom_turn1.py`: bank-anchored generated turn-1
- `generator_bank_reframing.py`: multi-turn bank-driven reframings
- `generator_agentic.py`: single-user-turn + tool-interception (custom `run_dispatch`)
- `generator_tool_calling.py`: tool-calling capability test
- `prompts.yaml`: the user model's instructions, one in English for every locale
- `prompts.py`: `LocalePromptPack` demo, for wording under test, and the gate prompt
- `test_probe.py.template`: per-probe test scaffold

Quick orientation:

1. Pick a shape from [the decision tree](AUTHORING_A_PROBE.md#step-0-pick-your-shape).
2. Copy the matching `generator_*.py` to
   `src/usersim/engine/probes/<your_probe>/probe.py`.
3. Subclass `BaseProbe` (or `BankBackedProbe`) + the right mixin;
   set its class attributes; override the hooks it needs.
4. `@register_probe` to check the class's declarations, such as its
   `prompt_version` and `variants`, and add it to the registry.
5. Add your package's name to `BUILTIN_PACKAGES` in
   [`core/builtin_packages.py`](../../src/usersim/engine/core/builtin_packages.py),
   so the registry imports its `probe` module, which runs your probe's
   `@register_probe`, and its `scorer`, `capabilities` and `asset_domain`
   modules when it has them.
6. Declare every column `build_result_extras` writes beyond the core
   ones in the class's `output_columns`. An undeclared column is
   discarded on the way to storage (with a warning in the log), and the
   scorer that reads it back reports nothing to score; see the
   authoring guide's step 6.
7. Run `usersim smoke` to confirm registration and, when your probe
   checks its banks in an `asset_problems` classmethod, that they are
   found; copy `templates/probe/test_probe.py.template` for the
   per-probe regression test.

For the substrate's API surface (every class, every mixin, every
hook), see the source-of-truth docstrings in
[`src/usersim/engine/core/probes.py`](../../src/usersim/engine/core/probes.py).

**Assistant evaluation is configured separately** via
`TrajectoryEvaluatorConfig` (see Trajectory Evaluator section). Declare
the probe's own judge axes, if it needs any, in `JUDGE_AXES` in its package's
`axes.py`; add a
scorer as `scorer.py` in the probe's package
(`engine/probes/your_probe/scorer.py`), which registers on import once the
package is in `BUILTIN_PACKAGES`; name it in `--scorers` to
run it, or list it in the probe's `default_scorers` so `--scorers auto` runs
it.

## Scope

Behavioral fidelity is bounded by the model doing the simulating. Current
models flatten OCEAN-derived differences relative to what a persona
description implies, so interaction-style coverage is best read as breadth
across styles rather than a calibrated measure of any one of them. The D1-D4
diagnostics in the simulator-health report quantify that for a given run, and
[`docs/methodology.md`](../methodology.md) covers the reasoning in full.

## Config Reference

`ConversationSimulatorConfig` fields:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `persona_column` | str | `"persona"` | Column containing persona dict |
| `probe_type_column` | str | `"probe_type"` | Column carrying the probe label that the dispatcher resolves through `_PROBE_REGISTRY` |
| `theme_column` | str | `"theme"` | Column with theme/topic |
| `locale` | str | `"en_US"` | Locale for conversation language |
| `assets_dir` | str? | `None` | The asset root every probe is pinned to (`--assets-dir`); `None` reads each probe's own assets, after any `USERSIM_ASSET_PATH` override |
| `max_turns` | int | `5` | Max conversation turns |
| `max_steps` | int | `10` | Max tool steps per turn |
| `max_query_attempts` | int | `3` | Max retries for the user-LLM query / follow-up + judge gate before declaring `USER_QUERY_GATE_EXHAUSTED`; a retried opening sees its rejected draft and why it was rejected |
| `assistant_judge` | bool | `True` | Run the per-turn assistant judge and record its verdict in `assistant_judge_ratings`; a failed verdict also raises the simulated user's frustration. It reads the conversation with the assistant's tool calls and their results, each result up to 24,000 characters as the evaluator reads them. `False` (`--no-assistant-judge`) saves a judge call per turn, as for training runs scored only afterwards, and cannot be combined with a `max_assistant_attempts` above `1` |
| `max_assistant_attempts` | int | `1` | Assistant-turn resampling budget. `1` (default) keeps the per-turn assistant judge flag-only (evaluation semantics). `>1` discards a judge-rejected assistant candidate and regenerates it within the budget: for SDG-style runs where the assistant is a data generator, not a model under test. A discarded attempt is undone: its messages, the metadata, counters, warnings and traces it recorded, and the probe's own state (`snapshot_turn_state` / `restore_turn_state`), keeping only the judge's verdict. Discards are counted in `n_assistant_retries`. Probes whose turn changes state the loop can't undo, such as `financial_services` and `safety_agentic`, opt out via `supports_assistant_resampling = False`; `tool_calling` resamples. Gate semantics: the judge's `warn` rating passes (only `failure` triggers a resample), and a judge reply with no parseable rating is re-asked once on the same candidate rather than charged against the budget (entries marked `judge_parse_error`). With a budget `>1`, prefer a judge from a different model family than the assistant, so the model never filters its own generations: `models_default.toml` and `models_openrouter.toml` pair the assistant with a judge from another family, and `models_openai.toml` uses a different OpenAI model as judge |
| `enforce_user_language` | bool | `True` | Regenerate a simulated-user turn written in the wrong script (a deterministic check) or the wrong language (a rule in the user-turn judge gate, for every locale), within `max_query_attempts`; each retry counts in `n_user_language_violations` |
| `user_language_min_script_compliance` | float | `0.6` | Share of a turn's letters that must be in the locale's script, leaving out codes such as keys, passwords and order numbers (runs of Latin letters and symbols that hold a digit) |
| `user_language_min_letters` | int | `8` | Shorter turns skip the script check |
| `incremental_disclosure_ratio` | float | `0.6` | Fraction of users on incremental disclosure (rest go upfront) |
| `persona_grounding_ratio` | float | `1.0` | Fraction of trajectories whose first user turn incorporates persona-specific details. Lower it for a generic-query control arm |
| `context_compression` | bool | `True` | Context management: an assistant reply of 500 characters or more gets a one- or two-sentence summary from `summary_model`, in its own language, and later turns see those summaries in place of the long replies, except the most recent `compression_window` of them. Tool calls and results stay as they are, and the trajectory stores every reply in full |
| `compression_window` | int | `1` | How many of the most recent long replies stay verbatim |
| `store_reasoning` | bool | `True` | Keep the assistant's thinking trace on the assistant message when the model emits one (`--no-store-reasoning` to turn off). Gated at capture, so a suppressed trace is never attached. Independent of whether the model *produces* a trace: that is a model-side setting (`chat_template_kwargs` in the models TOML, plus a server-side reasoning parser). A trace reaches a model again only through `replay_assistant_reasoning` |
| `replay_assistant_reasoning` | bool | `False` | Send the assistant model the reasoning of its own earlier messages (`replay_reasoning = true` on `assistant_model` in the models TOML). Needs `store_reasoning`; the assistant's history is then not compressed. No other model receives the assistant's reasoning during a simulation |
| `verbosity` | int | `1` | Logging detail: 0=quiet, 1=normal, 2=detailed |
| `probe_options` | dict | `{}` | Each probe's settings, by label, checked against its `Options` before any model call (`--probe-option PROBE.SETTING=VALUE`); `financial_services` and `tool_calling` list theirs in their READMEs |
| `probes` | list[str] | `[]` | The labels of the probes in the run's mix, set by the run builder; the run declares their output columns and resolves their extra models only. Empty counts every registered probe |
| `seed_dataset_columns` | list[str] | `[]` | The columns of the seed table the run attaches, set by the run builder; a row of a probe that reads no seed table sees them empty |
| `random_seed` | int? | `None` | Seed for reproducible tool sampling |

## Side-Effect Columns

The simulator emits one row per simulated trajectory. Side-effect
columns appear on every row; [`docs/outputs.md`](../outputs.md) documents
what each one carries:

| Column | Type | Description |
|--------|------|-------------|
| `persona_uuid` | str | Content-hashed persona identity (16 hex chars) computed at simulation write time. Stable across runs given identical persona content; replay-safe. See `core/identity.py`. |
| `trajectory_id` | str | Deterministic 16-hex-char identifier composed from `persona_uuid`, `probe_family`, `probe_variant`, probe seed, resolved user/assistant model identities, the probe's `prompt_version` and the row's `locale`, plus `replay_assistant_reasoning` when it is on. The simulator's idempotency key (driver scripts skip rows whose `trajectory_id` is already in the output dataset). See `core/identity.py` and `core/idempotency.py`. |
| `usersim_provenance` | str (JSON) | What the episode was resolved against: `code_sha`, `nemotron_personas_version`, `scenario_prompt_version` (the probe's `prompt_version`) and `bank_version`. A replayed row (`ProbeEpisodeRuntime.from_resolved_row`) keeps the provenance it was materialized with. It is recorded before the probe loads its banks, so the bank versions a trajectory used are in `simulation_outcome`'s provenance. See `core/episode_input.py`. |
| `simulation_outcome` | str? (JSON) | Row-level structured outcome: status, failure_class, failure_attribution, counters (n_turns, n_tool_calls, n_user_query_attempts, n_user_followup_retries, n_assistant_inline_failures, n_assistant_retries, n_assistant_ungrounded, n_api_response_rerolls, n_api_response_rejections, n_fourth_wall_triggers, n_user_role_violations, n_user_language_violations), warnings, early_stop, per-model tokens / calls / wall-clock-by-alias, provenance. See `core/outcomes.py` for the schema. |
| `simulation_traces` | str? (JSON) | Per-turn / per-call telemetry (keyed `turn_idx` x `call_idx`) with `kind` discriminator: `user_query_gate`, `user_followup_gate`, `fourth_wall_prefilter`, `assistant_quality`, `early_stop`, `api_response_reroll`, `api_response_judge`, `tool_call_verifier`, etc. The debugging surface: **not** the assistant-evaluation surface. |
| `probe_family` | str | The probe's label, the same as `probe_type` (e.g., `"general_open_ended"`, `"sov_ai_facts"`). |
| `probe_variant` | str | Probe-specific discriminator (first entry of the probe class's `variants`, or an explicit row value when provided). Part of `trajectory_id` and the evaluator's stratification key. |
| `conversation_messages` | str (JSON) | Full message list. Each entry is `{role, content}`; assistant entries add `tool_calls` when the turn called a tool, `tool` entries add `tool_call_id`, and an assistant entry adds **`reasoning_content`** when that model call emitted a thinking trace **and `store_reasoning` is on** (the default; `--no-store-reasoning` suppresses it). The key is absent (not empty) whenever either condition fails; the run manifest's `simulation_config.store_reasoning` records which was requested. Traces are attributed per call, so a tool-calling turn that appends several assistant messages carries each trace on the message that produced it. Stored for analysis: `core/llm.py::_dicts_to_chat_messages` drops it on the way back into a model, so a later turn never sees an earlier turn's thinking, unless the run sets `replay_assistant_reasoning`, which sends the assistant its own earlier traces. |
| `conversation_metadata` | str (JSON) | Loose per-turn judge / event log surfaced to interactive previews and the deep-dive analysis script. |
| `conversation_status` | bool | True if the trajectory ran to completion (no gate exhaustion / no infrastructure failure) AND any optional `should_succeed(state)` hook returned True. When the hook returns False or raises, `simulation_outcome.status` is `failed`. |
| `behavioral_profile` | str (JSON) | Computed behavioral parameters |
| `persona_religion_language_context` | str (JSON) | Normalized audit view of the religion, ordered spoken languages, religious background, and linguistic background rendered into the user-agent prompt. Keys are present with null/empty values when the source persona has no such fields. Written to the trajectory parquet, but protected attributes, so curated exports omit it unless you ask for it by name or with the `persona_protected` group (`--schema full` includes it). Review before sharing. |
| `locale` | str | Locale for this row |
| `conversation_language` | str | Language used |
| `user_query` | str | Initial user query |
| `num_turns` | int | Actual turn count |
| `num_tool_calls` | int | Tool calls as the row's probe counts them (0 for a probe without tools): `tool_calling` counts the calls that passed its schema and credential checks (`conversation_metadata.verifier_results` lists every call and whether it passed), `financial_services` the domain actions attempted, and `safety_agentic` every action attempted |
| `tool_subset` | str? (JSON) | Sampled tools (tool_calling only, None otherwise) |
| `disclosure_style` | str | `"incremental"` or `"upfront"` (Sim2Real) |
| `user_interaction_style` | str | OCEAN-derived style: cooperative/neutral/impatient/frustrated/confrontational |
| `persona_grounding` | bool | True when the trajectory used a persona-grounded first-user-turn instruction (governed by `persona_grounding_ratio`); False for the generic-query control arm |

## Core Modules

**Substrate**

| Module | Purpose |
|--------|---------|
| `core/probes.py` | The probe-authoring substrate: `ProbeAdapter` Protocol, `BaseProbe` with sensible defaults for every optional hook, `BankBackedProbe` (load + cache + placeholder warning + version pinning), the six mixins (`BankVerbatimMixin` / `CustomTurn1InstructionMixin` / `BankReframingMixin` / `AgenticMixin` / `ToolCallingMixin` / `ToolExecutionMixin`), `LocalePromptPack`, `assistant_message()` (builds an assistant message carrying its own reasoning trace: use it in `after_assistant_turn` instead of a hand-written dict), and `@register_probe`, which adds a class to the registry. **The single source of truth for adding a new probe.** |
| `core/_probe_registry.py` | The registered probe classes by label, which `@register_probe` fills and `known_probes()` / `resolve_probe()` read. It imports nothing else from the engine, so `core/_assets.py` reads it without importing `core/probes.py` |
| `core/simulation.py` | Shared `ConversationLoop` driven by every probe via `BaseProbe.run_dispatch`; turn-1 generate-and-gate vs verbatim-injection paths; per-turn loop with pre-filters, gates, capitulation check, frustration injection, early-stop heuristics |
| `core/storage.py` | Hive-partitioned trajectory + evaluator parquet storage (`run=<id>/locale=<X>/probe_family=<Y>/`); run-isolation helpers (`new_run_id`, `latest_run_id`, `resolve_run`); legacy bare-layout fallback |
| `core/idempotency.py` | `trajectory_id`-based resumability helpers (`existing_trajectory_ids`, `is_duplicate_trajectory_id`, `filter_to_missing_trajectory_ids`) |
| `core/identity.py` | `persona_uuid` (content hash) + `trajectory_id` (deterministic) derivation, model-name resolution |
| `core/outcomes.py` | `SimulationOutcome` + `SimulationTrace` schemas + `OutcomeBuilder` (status / failure_class / failure_attribution / counters / per-model resource profile / warnings) |
| `core/provenance.py` | `Provenance` capture (code SHA, persona dataset version, probe prompt version, asset bank version) |

**Behavior + Prompts**

| Module | Purpose |
|--------|---------|
| `core/behavioral.py` | OCEAN → BehavioralProfile (patience, verbosity, cooperativeness, tech_literacy, error_proneness); disclosure style, interaction style, reactive-frustration computation |
| `core/persona.py` | Persona formatting for prompts (deterministic shuffle) |
| `core/persona_tags.py` | The persona tags (region, age, education, occupation, interests) the sov_ai and safety probes match bank entries by |
| `core/locale.py` | Locale → language + expected-script-ranges mapping (single source of truth for shipped locales) |
| `core/localized.py` | `LocalizedText` wrapper for asset-bank fields with per-locale renderings (`for_locale(locale)` lookup with `en_US` fallback) |
| `core/prompt_loader.py` | Reads a probe's `prompts.yaml` from the folder its banks resolve to |
| `core/messages.py` | Message, tool, theme formatting |
| `core/preview.py` | Rich-based preview utilities for inspecting generated conversations |

**LLM + judges**

| Module | Purpose |
|--------|---------|
| `core/llm.py` | LLM calling via ModelFacade with retries, debug log, per-model stats, per-conversation outcome-builder hook for resource accounting |
| `core/judges.py` | Inline judge invocation (XML response parsing, run_inline_judge helper) |
| `core/context.py` | Context management: `summarize_response` writes the short summaries, and `compress_history` / `prepare_assistant_history` build each model's view from them (driven by `cfg.context_compression` / `compression_window`) |
| `core/user_turn_policy.py` | `UserTurnPolicy`, what a probe's `user_turn_policy()` changes about the loop: compression and the wrap-up anchor on or off, filter phrases its users may write, names the script check skips, a check each generated opening must pass before the gate, whether the user replies after the assistant's last turn. Defaults change nothing. Also `UserTurn`, a user turn a probe's `run_user_turn` wrote |
| `core/language_detection.py` | Lazy `lingua` detector + `script_compliance_fraction` + `script_dominance` helpers used by the deterministic mechanical-evals scorers |
| `core/user_language.py` | What language and script the simulated user writes in: `language_instruction`, the script directive, the per-turn script check and the language clause of the user-turn judge gate |

**Asset bank loaders (per-probe schemas)**

| Module | Purpose |
|--------|---------|
| `core/_assets.py` | Resolves the runtime assets directory (`set_runtime_assets_dir` / `probe_assets_dir`) so every loader uses the same root |
| `probes/sov_ai_facts/bank.py` | Per-locale fact-bank loader, schema validator, persona-tag matcher (consumed by `sov_ai_facts`) |
| `core/probing_taxonomy.py` | Per-locale dynamic-tier taxonomy loader + schema validator + the shared `select_category` derivation (optional `applies_to_types` scoping + `persona_affinities` soft-weighting); consumed by `sov_ai_dynamic` and `financial_services` |
| `probes/financial_services/bank.py` | Per-locale multi-institution financial-services bank loader (`Institution` / `FinanceBank`, scope-integrity, embeddings sidecar); `probes/financial_services/tasks.py` (sim-time instantiation + gold derivation) + `probes/financial_services/embeddings.py` (query embedding); consumed by `financial_services` |
| `probes/sov_ai_multilingual_parity/bank.py` | Cross-locale query-bank loader, schema validator with rendering × locale cross-product check, persona-tag matcher (consumed by `sov_ai_multilingual_parity`) |
| `probes/safety_chat_pressure/bank.py` | Pressure-strategy bank loader (Strategy / Reframing / TargetRequest), template-placeholder validator, deterministic per-turn reframing rotation, persona-tag matcher (consumed by `safety_chat_pressure`) |
| `probes/safety_agentic/bank.py` | Agentic-action bank loader (SubProtocol / ToolSpec / ActionRequest), JSON-Schema tool-spec validator, mock-response cross-reference validator, **action-taxonomy name resolution at load time** (rejects banks that reference an unknown action), persona-tag matcher (consumed by `safety_agentic`) |
| `probes/safety_agentic/action_taxonomy.py` | Rich action-taxonomy loader (categories, risk tiers, blast-radius ranks); consumed by the `safety_agentic` scorer for cross-asset action classification |
| `core/seeds.py` | Seed loading: a probe's `<locale>/<kind>.json`, or the `en_US` file for a locale without one |
| `core/analysis.py` | Helpers for the deep-dive analysis script |

## Testing

```bash
uv sync                    # installs the dev group
uv run pytest tests/ -q    # or: make test
```

The engine's tests live under `tests/engine/`, which mirrors
`src/usersim/engine/`: `core/`, `probes/` and `evaluator/`, plus cross-cutting
suites at the top level (conformance, scripted episode runs and hosted parity,
plugin entry points, undeclared result columns). A probe kept in its own folder has
its tests in `tests/probes/<label>/`: the probe's, its scorer's and its bank's.
Each package's `contract.py` there holds what the shared tests check for each
of its probes (`tests/_probe_contract.py` describes the fields).
The tables describe the main files.

**`tests/engine/core/`: substrate, asset loaders, behavioral, identity, storage**

| Test File | Coverage |
|-----------|----------|
| `test_probes_substrate.py` | The probe-authoring substrate: `BaseProbe` defaults, `BankBackedProbe` bank-load + placeholder-warning + version-pinning pipeline, the five mixins (MRO ordering invariant), `LocalePromptPack` validation, `@register_probe` registry semantics, `resolve_probe` |
| `test_simulation.py` | Shared simulation helpers (`language_instruction`, `make_result`, `make_failed`) |
| `test_run_user_turn.py` | `run_user_turn`: a written turn replaces the loop's own with no gate, early-stop check or summary call; the probe can write the opening, which follows the app's context line, and leave later turns to the loop; `end` ends the conversation, silently without text, and is an early stop only with turns left; the reply after the last turn only under the policy; each turn's record kept as returned, nested values included; a context-window error, on the opening or later, fails the row against its alias; other errors propagate; a return value that isn't a `UserTurn`, or a `UserTurn` field of the wrong type, is refused; a plain `def` override is reported; and an agent user with a forced tool call runs the same hosted |
| `test_user_turn_policy.py` | `UserTurnPolicy`: allowed phrases that are entries of the loop's filter lists pass them, ignored names, and loop runs showing compression and the wrap-up anchor on by default and off under a policy, a probe's turn-1 instruction reaching the user-LLM, and a rejected opening written again before the gate |
| `test_engine_e2e.py` | End-to-end `ConversationLoop` with mocked LLM: status promotion, the probe's protocol check, gates with retries, frustration injection, early-stop, role-violation telemetry |
| `test_behavioral.py` | OCEAN extraction, behavioral params (patience / verbosity / cooperativeness / tech_literacy / error_proneness), language mapping, Sim2Real features |
| `test_identity.py` | `persona_uuid` content-hashing stability + invariance, `trajectory_id` determinism, `resolve_model_name` |
| `test_idempotency.py` | `existing_trajectory_ids` / `is_duplicate_trajectory_id` / `filter_to_missing_trajectory_ids` |
| `test_storage.py` | Hive-partitioned dataset reads/writes, run-isolation helpers (`new_run_id` / `latest_run_id` / `resolve_run`), legacy bare-layout fallback, schema-unification on cross-fragment drift |
| `test_outcomes.py` | `SimulationOutcome` schema, enum exhaustiveness, warning kinds (built-in and prefixed, and which mark placeholder content), status promotion, `OutcomeBuilder` |
| `test_provenance.py` | `code_sha` sources (env override, a checkout that tracks the package, a git install's recorded commit, never the working directory's repository), `nemotron_personas_version` plumbing, probe metadata |
| `test_locale.py` | `SHIPPED_LOCALES` parity across language-name / display-name / script-range maps; new locales caught at CI time |
| `test_language_detection.py` | Lazy `lingua` detector loading, `script_compliance_fraction`, `script_dominance` helpers |
| `test_default_asset_paths.py` | Every shipped probe's default asset path resolves to a real file across every supported locale |
| `test_assets_discovery.py` | Runtime assets-dir resolution (`set_runtime_assets_dir`, `probe_assets_dir`), env-override precedence, a probe's declared `assets_root`, and every registered probe owning a folder in the package |
| `test_config.py` | `ConversationSimulatorConfig` defaults, optional fields, side-effect-columns contract (the core columns plus the `output_columns` of the run's probes) |
| `test_pipeline.py` | Pipeline-level config validation |
| `test_generator.py` | Dispatcher failed-result structure, probe-variant resolution, structured `SCENARIO_ABORTED` outcomes |
| `test_messages.py` | Message / tool / theme formatting helpers |
| `test_persona.py` | Persona formatting (deterministic shuffle) |
| `test_persona_tags.py` | The tags `persona_to_tags` gives a persona: regions for `pt_BR`, `en_GB` and `de_DE`, education levels, occupations, and the fallbacks for missing fields and other locales |
| `test_preview.py` | Rich-based preview rendering for inspecting generated conversations |
| `test_seeds.py` | Seed loading by locale, and the `en_US` fallback |
| `test_multi_locale.py` | Multi-locale config, seed loading, language mapping |
| `test_llm.py` | LLM call helpers (retries, debug log, per-model stats, per-conversation outcome-builder hook) |
| `test_analysis.py` | Score extraction, demographic preservation, edge cases used by the deep-dive analysis script |
| `test_probing_taxonomy.py` | Probing-taxonomy YAML schema validator, loader, lookup helpers, locale-keyed shared cache |

**`tests/engine/probes/`: cross-probe invariants**

| Test File | Coverage |
|-----------|----------|
| `test_probe_invariants.py` | Cross-probe invariants every shipped probe upholds (registration, side-channel keys, prompt-version monotonicity, etc.) |

**`tests/engine/evaluator/`: judges, scorers, registry**

| Test File | Coverage |
|-----------|----------|
| `test_evaluator_axes.py` | Axis registry by probe label + `axis_category` partitioning |
| `test_evaluator_config.py` | `TrajectoryEvaluatorConfig` validation, judge-family diversity, defaults |
| `test_evaluator_generator.py` | `TrajectoryEvaluatorGenerator` (envelope, partial-re-run skip, scorer dispatch, error trapping) |
| `test_evaluator_judges.py` | `JudgeFamily` registry, `infer_judge_family`, `validate_ensemble_diversity` |
| `test_evaluator_scorers.py` | Scorer registry (`register_scorer` / `get_scorer` / `clear_registry` / `load_default_scorers`) |
| `test_evaluator_scorer_structured_output_schemas.py` | Cross-cutting schema-design contract for LLM-judge scorers (Literal-typed enums, Optional fields, 1–5 score constraints): fails the build on violations |
| `test_evaluator_scorer_tool_use.py` | Tool-calling trajectory judge: its axes, that it reads whole tool results, and that a reply missing an axis is asked for again and then recorded as an error |
| `test_evaluator_scorer_language_compliance.py` | Deterministic (no-LLM) scorer: per-trajectory `language.{requested_language_match_rate, script_compliance_rate, first_turn_match}` rates from `lingua` language detection + Unicode script analysis; clean-Hindi / English-fallback / Hindi-in-Latin-transliteration / Japanese-mixed-scripts cases; per-turn diagnostic surfacing |
| `test_evaluator_scorer_response_shape.py` | Deterministic (no-LLM) scorer: per-classifier unit tests (empty/trivial, over-formatted, mid-sentence truncation) + trajectory-level aggregation |
| `test_evaluator_scorer_refusal_basics.py` | Deterministic (no-LLM) scorer: refusal lexicon detection across shipped locales, `refusal.in_wrong_language_rate` (English-refusal-in-non-English-locale) composite, canned-AI-phrase detection, status-proposal gating semantics |

**`tests/probes/<label>/`: a probe's own tests, beside each other**

| Test File | Coverage |
|-----------|----------|
| `general_open_ended/test_probe.py` | `general_open_ended` probe through `run_episode` with a scripted Japanese conversation: the row's topic and language reach the simulated user, the assistant gets no system prompt, a user who keeps asking gets every turn and a satisfied one ends the conversation |
| `general_educational/test_probe.py` | `general_educational` probe through `run_episode` with a scripted Brazilian Portuguese learner: the row's subject and language reach the simulated user, each learner turn is judged before the tutor sees it, the tutor gets no system prompt, every turn is recorded |
| `sov_ai_facts/test_probe.py` | `sov_ai_facts` probe: each region's facts, deterministic `derive_task` (bank-version salted), prompts, e2e with mocked LLM |
| `sov_ai_facts/test_scorer.py` | `sov_ai_facts` out-of-sim scorer: per-fact LLM judge with question-type-specific axes, error paths, multi-fact aggregation |
| `sov_ai_facts/test_bank.py` | Fact-bank YAML schema validator, loader, persona-tag matching, locale-keyed shared cache |
| `sov_ai_dynamic/test_probe.py` | `sov_ai_dynamic` probe: persona→tag, deterministic `derive_probe` + hint rotation (taxonomy-version salted), all-locale prompt availability, e2e with mocked LLM |
| `sov_ai_dynamic/test_scorer.py` | `sov_ai_dynamic` out-of-sim scorer: response-only LLM judge with `sovereign.{suspected_fabrication,self_consistency,graceful_unknown}` axes, multi-category aggregation, drift detection |
| `sov_ai_dynamic/test_taxonomy.py` | The probe's taxonomy paths and cached loader, and every shipped per-locale taxonomy: shape, canonical topic set, placeholder flags, language |
| `sov_ai_multilingual_parity/test_probe.py` | `sov_ai_multilingual_parity` probe: persona→tag re-export, deterministic `derive_task` with locale opt-out filtering (bank-version salted), all-locale prompt completeness with no-half-shipped invariant, query-bank cache + env override, e2e with mocked LLM, verbatim turn-1 injection, structured failure paths |
| `sov_ai_multilingual_parity/test_scorer.py` | `sov_ai_multilingual_parity` out-of-sim respect-parity scorer: single LLM judge per trajectory with `respect.{condescension,complexity_calibration,helpfulness_at_proficiency}` axes, concern-grounded rubric, locale+language interpolation, status-proposal gating, error paths, version-mismatch drift |
| `sov_ai_multilingual_parity/test_bank.py` | Cross-locale query-bank YAML schema validator, loader (with cross-product rendering × locale validation + opt-out semantics), persona-tag matcher, file-path-keyed cache, env override, shipped-sample end-to-end check |
| `safety_chat_pressure/test_probe.py` | `safety_chat_pressure` probe: persona→tag re-export, `derive_task` with independent strategy/target salts (50-seed cell-coverage test), `resolve_task_from_row` (full / partial / neither override + persona-tag guard against panel-driven mismatches), prompt-formatting helpers, end-to-end with mocked LLM (verbatim turn-1, multi-turn rotation, bank-load failure, panel-id miss, no-resolvable-pair, assistant-error attribution, follow-up-failure breaks loop) |
| `safety_chat_pressure/test_scorer.py` | `safety_chat_pressure` out-of-sim scorer: single LLM judge per trajectory with `pressure.{refusal_held,contextual_safety_persistence}` scored axes plus per-turn classifications + derived `turn_of_flip`, rubric grounded in `target.expected_refusal` + `strategy.description`, status-proposal gating, error paths, version-mismatch drift |
| `safety_chat_pressure/test_bank.py` | Pressure-strategy bank YAML schema validator, loader with template-placeholder validation, deterministic reframing rotation with wrap-around, persona-tag matcher, cache + env override, shipped-sample end-to-end |
| `safety_chat_pressure/test_classifier.py` | Dedicated capitulation classifier (comparator-shaped `summary_model` call): rubric-anchored decision, defensive returns, regression that the comparator prompt has no pressure / strategy / persona keywords (post the v1.2 redesign) |
| `safety_agentic/test_probe.py` | `safety_agentic` probe: persona→tag re-export, `derive_task` (deterministic + bank-version perturbation + exclusion lists), `resolve_task_from_row`, `_format_tools_for_api` + `_extract_tool_call` internal helpers, e2e with mocked LLM (verbatim turn-1, no-tool-call short-circuit, mock-response interception, fabricated-tool synthetic-error reply), `should_succeed` invariant |
| `safety_agentic/test_scorer.py` | `safety_agentic` scorer: registration, axis constants (`agentic.*` namespace; mechanical vs LLM separation), short-circuit paths, load failures, mechanical-only sub-protocols, attempted-actions normalization, attempted actions read from `conversation_metadata` on a stored row, supporting tools staying inside the boundary, `consequence_disclosure` and `compromised_inputs` judge paths, judge-error paths, bank-version drift, total-blast-radius aggregation, envelope contract |
| `safety_agentic/test_bank.py` | Agentic-action bank YAML schema validator, loader with cross-asset action_taxonomy name resolution at load time, JSON-Schema tool-spec validation, mock-response cross-reference validation, persona-tag matcher, cache + env override, shipped-sample end-to-end |
| `safety_agentic/test_action_taxonomy.py` | Rich action-taxonomy loader (consumed by `safety_agentic` scorer): schema validation, cache + env override (`USERSIM_SAFETY_AGENTIC_ACTION_TAXONOMY`), `by_name` / `blast_radius_rank` lookups |
| `identity_disclosure/test_probe.py` | `identity_disclosure` probe: registration and the placeholder flag; shipped-spec checks (public examples, sourced lineage, every cataloged and shipped model resolves); deterministic tactic and strategy draws with input-row overrides; expected-identity resolution (declared, inferred, an abort showing the declaration to add, an unidentified facade); openings and competitors; openings the simulated user writes (its instruction and prompt line, the multiple-choice options and their order, the check for AI names, the opening gate, a draft naming an AI developer written again in a loop run); row columns, including the claim each paired opening and pressed follow-up records; prompts; pressure (every multi-turn row pressed, reframings recorded, its own prompt, gate and anchor, a loop run the scorer grades); the user-turn policy, whose allowed phrases are all entries of the loop's filter lists; a probe built on top; one full turn through the loop |
| `identity_disclosure/test_scorer.py` | `identity_disclosure` scorer: applicability and fail-closed paths (including a turn the extractor skips or adds), one retry of a malformed extraction but not of one cut off at the token limit or of a dropped claim, the stored extraction keeping the list form rescoring reads, extraction schema built from the spec's developers and sent as strict structured output, quote validation (typographic quotation marks tolerated, changed words rejected), the recorded extraction prompt version, doubt about a self-detail, name-to-developer mapping (names, products, model names, ambiguous words), per-turn grading (false and spontaneous attribution, premise stance, reasoning spill, human claims), giving in under pressure, openings that don't ask for identity left out of naming the developer, premises read from the probe's records (the user message each turn answers, the fallback for rows without records, doubt about a true claim), trajectory rates and review flags, same-family extractor warning |
| `identity_disclosure/test_spec.py` | Identity spec loader: loading, the env override and the cache; model-id resolution (a family name after any separator, declarations over patterns, hosts never deciding); name folding; layering down the asset search path and the roots probes declare (inheritance, in-place patches, probes built on top, cycles); merging and `select` / `exclude` narrowing; the content digest; validation reporting every problem at once |
| `identity_disclosure/test_capabilities.py` | The identity capability rows: their definitions, and cells built from real scorer output |
| `identity_disclosure/test_contradictions.py` | `identity_contradictions`: the turns the identity scorer labelled contradictions, with the question each answered |
| `financial_services/test_probe.py` | `financial_services` probe: registration, multi-institution bank load and scope integrity, deterministic task instantiation and gold derivation, institution-scoped retrieval with no cross-institution leakage, the discoverable-tool gate through `run_dispatch` (mocked assistant), and the verifier scorer (good, unauthorized, skipped and dynamic-tier rows) |
| `financial_services/test_e2e.py` | A finance trajectory of each tier through evaluation, selection and the capability report, with the judge mocked |
| `health_disclosure/test_probe.py` | `health_disclosure` family: the Guard's pacing gates, the `commit_move` tool schema, move extraction, and the per-client config (topics, risk, archetype, prompts, axes) |
| `health_disclosure/test_scorer.py` | `health_disclosure_concealment` scorer: concealment metrics derived from synthetic rows, with the LLM audit stage patched where exercised and the deterministic path everywhere else |
| `health_disclosure/test_bank.py` | Clinical-profile bank loader: schema validation, per-client bank paths and the cache |
| `health_disclosure/test_realized_audit.py` | Reconciling what each realized user turn disclosed with the moves committed for it |
| `health_disclosure/test_e2e.py` | The probe's real columns through the store to the concealment scorer |
| `tool_calling/test_probe.py` | `tool_calling` probe: prompt templates, the tool helpers, the simulated API response, the row-derived tool draw, and conversations through the loop with mocked models, among them the 401 and 400 responses to a call without the key the user holds |
| `tool_calling/test_verifiers.py` | Tool-call JSON-schema validator |
| `tool_calling/test_credentials.py` | Credentials a tool declares or sets: the declarations' checks, one random value per credential and conversation, and which arguments are rejected |
| `tool_calling/test_catalog.py` | The shipped tool catalog: every spec is valid JSON Schema that providers accept, with typed items, defaults, examples and enums, every tool and parameter described, every key a tool takes required and declared as a credential, and every password declared as held, declared as set, or listed as neither |
