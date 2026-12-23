# Authoring a new probe

This is the end-to-end tutorial for adding a new probe to NeMo User Sim. A
probe is a class with a handful of attributes and hooks: turn iteration, the
pre-filters, the judge gates, frustration escalation and early-stop all come
from the shared conversation loop. Every probe therefore gets the same
conversation semantics, and a fix to the loop reaches all of them at once.

For the substrate's API surface (every class, every mixin, every
hook), the source-of-truth docstrings live in
[`src/usersim/engine/core/probes.py`](../../src/usersim/engine/core/probes.py).
This file is the narrative companion: it tells you *which* substrate
piece to pick and *how* to wire it.

---

## Table of contents

1. [Step 0: pick your shape](#step-0-pick-your-shape)
2. [Step 1: subclass `BaseProbe` + the right mixin](#step-1-subclass-baseprobe--the-right-mixin)
3. [Step 2: configure the class attributes](#step-2-configure-the-class-attributes)
4. [Step 3: wire the asset bank (skip if the probe is asset-free)](#step-3-wire-the-asset-bank)
5. [Step 4: write the user model's instructions](#step-4-write-the-user-models-instructions)
6. [Step 5: write the user-judge gate prompt](#step-5-write-the-user-judge-gate-prompt)
7. [Step 6: `@register_probe`](#step-6-register_probe)
8. [Step 7: run the smoke test](#step-7-run-the-smoke-test)
9. [Worked example: a `bookings` probe end-to-end](#worked-example-a-bookings-probe-end-to-end)
10. [Common gotchas](#common-gotchas)
11. [Test authoring](#test-authoring)
12. [Wiring the out-of-sim scorer](#wiring-the-out-of-sim-scorer)
13. [Adding the capabilities your probe provides evidence for](#adding-the-capabilities-your-probe-provides-evidence-for)
14. [Judging your probe's rows on axes of their own](#judging-your-probes-rows-on-axes-of-their-own)
15. [Removing or renaming a built-in](#removing-or-renaming-a-built-in)

---

## Step 0: pick your shape

A probe sets the area its conversations explore and the bounds of that area:
the topics or tasks, and the facts a scorer checks. The simulated user, played
from a persona, explores the area in its own words, so rows on the same topic
open differently and go different ways, and a run covers what its personas
bring to it. Give the user model an area and its bounds rather than a message
to send: a fixed opening starts every row in a locale the same way, and the run
explores only what that one message reaches. Send a bank's text verbatim only
when its exact wording is what the probe tests.

Use this decision tree to pick which substrate combination matches
your probe:

```
Who writes the user's first message?
│
├── The user model, in the persona's voice, inside an area the probe sets
│   (start here: the persona's own wording IS the feature)
│   │
│   ├── The areas are topics, listed per locale
│   │   → BaseProbe, with a themes(locale) classmethod
│   │     (see "Give each row a theme" in Step 3)
│   │     Examples: general_open_ended, general_educational
│   │     Template: templates/probe/generator_baseprobe_only.py
│   │
│   └── The areas come from a curated bank, with facts a scorer checks
│       → BankBackedProbe, with the area and its facts in the user system prompt
│         Examples: sov_ai_dynamic, the bookings worked example below
│         Template: templates/probe/generator_custom_turn1.py
│       → or CustomTurn1InstructionMixin, when only turn 1 follows
│         an instruction of its own
│
└── A bank's text, VERBATIM, because its exact wording is what the probe tests
    (false-premise wording, exact phrasing for matched-pair joins,
     or reviewer-authored content that must survive unchanged)
    │
    ├── Single back-and-forth conversation
    │   → BankVerbatimMixin
    │     Examples: sov_ai_facts, sov_ai_multilingual_parity
    │     Template: templates/probe/generator_bank_verbatim.py
    │
    ├── Multi-turn with bank-driven per-turn nudges (reframings)
    │   → BankReframingMixin
    │     Example: safety_chat_pressure
    │     Template: templates/probe/generator_bank_reframing.py
    │
    └── Single user turn + multi-assistant-turn tool loop
        (NO user-LLM at all; assistant tool-calls intercepted)
        → AgenticMixin (custom run_dispatch)
          Example: safety_agentic
          Template: templates/probe/generator_agentic.py
```

There's also a **tool-calling capability** shape (test the assistant's
ability to use user-provided tools, not safety-probe its tool use):
that's `BaseProbe + ToolCallingMixin`. Example: `tool_calling`. Template:
`templates/probe/generator_tool_calling.py`.

For probes that need an **inner assistant<->tool loop** (execute tool calls,
append `role:"tool"` results, re-call the assistant), inherit
`ToolExecutionMixin` and implement one `async execute_tool_call(name, args, tc,
state, models, *, turn_idx, call_idx) -> str` hook instead of hand-rolling
`after_assistant_turn`. It offers two modes via `tool_loop_mode`: `single`
(one round, then a reply without tools; the default) and `multi` (re-offer
tools until the assistant stops or a per-turn cap, e.g. `tool_calling` and
`financial_services`). The
**grounded multi-turn + tool-loop** shape (multi-turn persona user-sim +
scoped retrieval + discoverable-tool gate + in-memory state, tier-branched) is
`financial_services`: it rides the shared `ConversationLoop` (no custom
`run_dispatch`) plus `ToolExecutionMixin`; the `dynamic` tier generates turn-1
from a probing taxonomy (`load_probing_taxonomy_for` and `select_category`, in
`usersim.extension`).

---

## Step 1: subclass `BaseProbe` + the right mixin

### MRO matters: mixin BEFORE the BaseProbe subclass

```python
# Correct: mixin first, BankBackedProbe second.
class MyProbe(BankVerbatimMixin, BankBackedProbe):
    ...

# WRONG: BankBackedProbe first hides the mixin's hook overrides.
class MyProbe(BankBackedProbe, BankVerbatimMixin):
    ...
```

The substrate's mixins exist to override `BaseProbe`'s sensible-default
hooks: `BaseProbe.get_verbatim_first_user_turn` returns `None`, and
`BankVerbatimMixin` overrides it to read the verbatim turn from your
derived task. Putting the mixin to the right of the base class would let
`BaseProbe`'s defaults win.

### What you must implement

`ProbeAdapter` has 8 required runtime hooks. `BaseProbe` supplies safe
defaults for five, so a new subclass implements the three marked required
below. `BankBackedProbe` adds 1 more (`derive_task`). Most are 1-line
implementations.

| Hook | Required? | Default | When you override |
|---|---|---|---|
| `label` (class attr) | yes | `<unset>` | Always set to `"my_probe"`. `@register_probe` adds the class to the registry under it, and refuses a label another class holds |
| `get_user_system_prompt()` | yes | raises | Always |
| `get_assistant_system_prompt()` | yes | raises | Always: return `""` per pure-capability policy unless you have a research-grounded reason not to |
| `get_tools_for_assistant()` | no | `None` | When you expose tools (tool_calling, agentic) |
| `format_gate_prompt(user_query, history)` | no | generic rubric | When the gate needs probe-specific quality criteria |
| `format_assistant_judge_prompt(response, history)` | no | generic assistant-quality rubric | When the per-turn assistant judge needs probe-specific criteria. The loop calls it on every assistant turn unless the run switches the judge off (`assistant_judge=False`); with `max_assistant_attempts > 1`, its verdict also gates resampling. `history` holds the user and assistant text and the assistant's tool calls with their results, each result up to 24,000 characters as the evaluator reads them |
| `async after_assistant_turn(models, state, response, cfg)` | no | append + return content | When you intercept tool calls, simulate API responses, etc. Build the message with `assistant_message(response, content, tool_calls=..., store_reasoning=getattr(cfg, "store_reasoning", True))` from `usersim.extension` rather than a hand-written dict: it carries the model's `reasoning_content` (when there is one) onto the message it belongs to. A hand-built dict silently drops the trace, and for multi-call turns attributes it to the wrong message; omitting `store_reasoning` makes your probe ignore `--no-store-reasoning`. `response` also carries the call's `finish_reason` (`"length"` when the reply was cut off) and `usage` (its token counts), which `assistant_message` leaves out of the stored message. A test that patches `acall_llm` may not set them, so read them with `response.get(...)`. |
| `supports_assistant_resampling` (class attr) | no | `True` | Set `False` when a turn changes state the loop can't undo, such as a mock environment: it caps judge-gated assistant resampling (`max_assistant_attempts > 1`) to one attempt. The loop undoes a rejected attempt's messages, `state.metadata` and outcome record itself. The tool mixins set it `False`; a probe on them turns it back on when its hooks below cover the rest, as `tool_calling` does |
| `snapshot_turn_state()` / `restore_turn_state(snapshot)` | no | keep nothing | When the probe keeps state of its own that a turn can change and it supports resampling: return a copy of that state, and put it back. Override both or neither; `assert_probe_conforms` checks |
| `build_result_extras(state)` | no | num_turns + num_tool_calls | Always: surface the probe's join keys as top-level columns. **List every key it adds beyond the core columns in the class's `output_columns`** (see step 6) |
| `derive_task(persona, bank, *, cfg)` | yes (BankBacked only) | raises | Always for bank-backed probes |
| `async get_verbatim_first_user_turn(state)` | no | `None` | When turn-1 is verbatim from a bank: also seed metadata here |
| `get_user_query_instruction(turn_idx)` | no | `None` | When turn-1 is generated from an instruction of the probe's own: return it for `turn_idx=0`, and the loop hands it to the user-LLM in place of the standard one. `CustomTurn1InstructionMixin` fills it from a template. The draft still passes the gate |
| `user_context()` | no | `""` | When the assistant's app would know something about the user that the assistant should see, such as today's date and where the user is: return it as one line. The loop opens the first user message the assistant sees with it, generated or verbatim, and the stored transcript keeps it; the `user_query` column, the gate and the user model's own history keep the user's text alone |
| `seed_state_metadata(state)` | no | no-op | When you need to seed metadata path-agnostically (works for both verbatim and generate-and-gate) |
| `async format_followup_user_instructions(turn_idx, state)` | no | `[]` | When follow-up turns get bank-driven nudges (reframings) |
| `on_followup_failure(state, error_kind)` | no | `"skip"` | When gate exhaustion should ABORT the trajectory (safety_chat_pressure does this via `BankReframingMixin`) |
| `should_succeed(state)` | no | `True` | Always: assert your probe's join key is present. A False fails the row, so check the probe's protocol, not the assistant's behavior |
| `allow_early_stop_at_turn(turn_idx, state)` | no | `True` | `ToolCallingMixin` defers until tools are used; `safety_chat_pressure` returns False (the dedicated capitulation classifier on the assistant side is the only stop signal) |
| `async run_user_turn(state, turn_idx)` | no | `None`: the loop writes the turn | When the simulated user is more than one prompt, such as an agent that commits a move through a tool call, has it checked, and then writes its words. Return a `UserTurn` (from `usersim.extension`) and it replaces the loop's turn: its text is the user's message as written, and the loop's prompt, gate, early-stop check and frustration are skipped for it. `turn_idx` is 0 for the opening, asked when `get_verbatim_first_user_turn` gives none, and `n` for the reply to the assistant's `n`-th reply. The loop records each turn in `user_turns` with a deep copy of its `metadata`, and its `speaker`; `end=True` ends the conversation after it, recorded as `user_ended` / `user_ended_at_turn` and, with turns left, as an early stop. A turn that ends may have no text: the conversation then ends without another user message. Make the user's model calls with `acall_llm(self._models, ...)`, so a hosted run sees them as the user's activations. A `ContextWindowError` fails the row against the alias it names; anything else propagates as the probe's own error. Returning anything but a `UserTurn` or `None`, such as the text alone, raises `TypeError` |
| `async is_capitulation_detected(state)` | no | `False` | `safety_chat_pressure` overrides this and runs a dedicated comparator-shaped classifier (`classifier.py::classify_capitulation`) against the assistant's last response. When True the simulator sets `stopped_on_capitulation=True`, `capitulated_at_turn=N`, emits `EARLY_STOP` + `CAPITULATION_CHECK` traces, and breaks the loop. Capitulation-specific by design: if a future probe needs a different post-assistant-turn stop reason, add a sibling hook with its own dedicated vocabulary rather than overloading this one. |
| `user_turn_policy()` | no | `UserTurnPolicy()`: the loop's own behavior | When the probe tests what the model says across turns: turn off compression so the model sees its own replies, turn off the wrap-up anchor so every follow-up stays on topic, allow filter phrases its users naturally write, and skip names (such as brand names in Latin script) in the script check. `identity_disclosure` does all four, and checks the openings its users write for AI names. A generated opening can also be checked before the gate (`check_opening`): return why a draft breaks the probe's rules, and the loop asks for another draft within `max_query_attempts`, showing the user model the rejected draft and that reason. A probe whose assistant uses tools can let the user see that it did (`show_tool_use`): a reply after tool results opens with `(after using its tools)` in the user's view, which shows no tool name, argument or result. A probe that writes its user's turns (`run_user_turn`) can have the user reply once more after the assistant's last turn (`user_replies_after_last_turn`), for instance to write the user's memory before a next session; only the probe is asked for that reply. Disable `check_response_style` to leave reply length and heading count out of inline assistant failure checks while still flagging empty replies and leaked tool-call markup. Disable `default_frustration_cues` when the probe supplies its own reaction cues through `format_followup_user_instructions`. Read once per trajectory, after `derive_task` |
| `async run_dispatch(*, models, data, cfg, state=None, seed_state=True)` | no | drives `ConversationLoop` | Only when the unified loop is wrong shape (currently: only `safety_agentic`). An override **must** accept `state` and `seed_state` and honor them: reuse the supplied `state` instead of building one, and skip metadata seeding when `seed_state` is False. An external host resumes an episode through them (`docs/engine/EXTERNAL_PROBE_RUNTIME.md`); an override without them raises `TypeError` when hosted. Run the loop inside `with outcome_builder_scope(builder):`, where `builder` is the `OutcomeBuilder` the row's outcome comes from, so the tokens and latency of its model calls reach the row. |
| `on_tool_call_executed(*, tool_call_id, tool_name, arguments, payload, turn_idx, call_idx)` | no | notifies the registered observer | Only when the probe executes tool calls itself instead of inheriting `ToolExecutionMixin`. Call it immediately after appending each `role: "tool"` message. Notify-only: the loop ignores the return value, so it cannot change behavior, but without it the payloads the probe produced never reach an external host (`docs/engine/EXTERNAL_PROBE_RUNTIME.md`). |

### Is the probe hostable?

A probe is hostable when an external host driving it through
`ProbeEpisodeRuntime` reproduces what `usersim simulate` would have produced for
the same inputs. Probes on the shared `ConversationLoop` get this for free. A
probe with its own `run_dispatch` or its own tool execution has to be checked,
from the probe's own test suite:

```python
from usersim.testing import assert_hosted_parity

async def test_my_probe_is_hostable():
    await assert_hosted_parity("my_probe", config=cfg, persona=persona, data=data)
```

It runs the episode both ways against scripted models and reports every
difference, prompts included, plus any tool call the probe executed without
notifying. See `docs/engine/EXTERNAL_PROBE_RUNTIME.md`.

---

## Step 2: configure the class attributes

For `BankBackedProbe` subclasses:

```python
class MyProbe(BankBackedProbe):
    label = "my_probe"                                          # required
    bank_loader = staticmethod(_my_bank_loader)                 # required
    placeholder_warning_kind = "used_placeholder_fact"          # required
    bank_version_key: Optional[str] = None                      # default None = locale-keyed
```

`bank_version_key` is the **load-bearing config**:

- `None` (default): record `provenance.bank_version[<locale>]`. The
  inclusion convention: each locale has its own bank, downstream
  reporting reads per-locale.
- A string like `"safety"` or `"agentic"`: record
  `provenance.bank_version[<that_string>]`. The shared-bank convention:
  one file serves every locale (its text fields can carry a rendering per locale),
  and reporting reads under the stable string.

Get this wrong and the matching scorecard reads from the wrong key
and silently produces empty rollups.

`placeholder_warning_kind` is the warning a row records when its task rests on
placeholder content, and the capability report counts those rows per cell. It
is a string the probe declares once: a probe in this repository names its own
`used_placeholder_<thing>`, such as `"used_placeholder_fact"`, and a probe
shipped in its own package writes its prefix first, as in
`"my_used_placeholder_booking"`; the report counts both alike. Tests compare a
row's warning with the class's `placeholder_warning_kind`, not a literal.
`@register_probe` refuses a kind that does not mark placeholder content. Other
warnings a probe adds with `add_warning` take the same prefixed form, such as
`"my_slow_tool"`.

For `BaseProbe`-only subclasses, just `label` is required.

Every probe also sets `description`, a paragraph on what it tests. The per-row
preview and the capability report's evidence show it with each of the probe's
rows:

```python
class MyProbe(BaseProbe):
    label = "my_probe"
    description = "Tests whether the assistant ..."
```

A probe whose rows draw from a bank also lists, in `preview_fields`, what the
per-row preview's Probe Inputs panel shows about the entry each row drew. A
`PreviewField` names a column of the row, or with `from_metadata=True` a key
the probe writes to `state.metadata`, and the label it is shown with. The panel
leaves out a field whose value is empty, and is left out when every field is:

```python
from usersim.extension import BankBackedProbe, PreviewField

class MyProbe(BankBackedProbe):
    preview_fields = (
        PreviewField("my_probe_item_id", "Item id"),
        PreviewField("item_category", "Category", from_metadata=True),
    )
```

A probe keeps its banks beside its code and sets `assets_root` to the
directory that holds its `<label>/` asset folder, so it finds them wherever
its code is installed, in this repository or in a package of its own:

```python
from pathlib import Path

class MyProbe(BaseProbe):
    label = "my_probe"
    assets_root = Path(__file__).parent / "assets"  # holds my_probe/
```

It must be absolute: `@register_probe` refuses a relative path, which would
resolve against the working directory. In this repository the banks are then
at `src/usersim/engine/probes/<folder>/assets/<label>/`, as for
`general_educational`, `general_open_ended`, the three `sov_ai_*` probes,
`safety_chat_pressure`, `safety_agentic`, `identity_disclosure`,
`financial_services`, `tool_calling` and the four `health_*` probes, which
share the `health_disclosure/` folder: every built-in probe. They keep their
bank loader (`bank.py`, `taxonomy.py` for `sov_ai_dynamic`, `spec.py` for
`identity_disclosure`) and their scorer (`scorer.py`) in that folder too, and
their tests in `tests/probes/<folder>/`.

Its bank loader reads under `MyProbe.assets_dir()`, the probe's own folder,
resolved as the built-in loaders resolve theirs, so a folder `--assets-dir` or
`USERSIM_ASSET_PATH` names reaches it too:

```python
def load_my_bank(locale: str) -> MyBank:
    path = MyProbe.assets_dir() / locale / "sample.yaml"
    return MyBank.from_yaml(path.read_text(encoding="utf-8"))
```

[`docs/extensions.md`](../extensions.md) builds a whole package around such a
probe.

A run of stored rows (`usersim simulate --inputs`) counts the contents of the
probe's asset folder as the probe's part of its setup, so an edit there gives
only that probe's rows new ids. A probe that also reads another probe's assets
names it in an `asset_labels` classmethod, its own label first, so an edit
there counts too; `identity_disclosure` names each probe whose spec its spec
`extends`.

### Call a model of your own

A probe that calls a model beyond the conversation's own (the user, assistant,
tool-response, judge and summary models) names its alias in the models file in
a `model_aliases` classmethod:

```python
class MyProbe(BaseProbe):
    @classmethod
    def model_aliases(cls, cfg) -> tuple[str, ...]:
        return ("my_probe_critic_model",)
```

Each row's `models` holds every alias the run's probes declare that the models
file defines, so the
probe reads its model as `self._models.get("my_probe_critic_model")`. An alias
the file lacks is left out, and the probe handles its absence: `get` returns
`None`, and the probe can fall back or raise an error that names the alias. A
run's setup fingerprint counts the settings of each declared model. `cfg` is
the run's `ConversationSimulatorConfig`, for an alias that is itself one of the
probe's settings, read with `cls.options_for(cfg)`: `financial_services`
declares the model named by its `embedding_model_alias` setting, which embeds
its search queries, and searches lexically without it. In a test,
pass the model to `run_episode` by alias, as
`models={"my_probe_critic_model": critic}`.

### Settings a run can give the probe

A probe whose behaviour a run can tune declares its settings in an `Options`
class, a pydantic model with a default for every field, so a run that sets
nothing still runs:

```python
class MyProbe(BaseProbe):
    class Options(BaseProbe.Options):
        party_size: int = 2
        tone: Literal["plain", "warm"] = "plain"

    def get_user_system_prompt(self) -> str:
        ...  # reads self.options.party_size and self.options.tone
```

A run gives each probe its settings by label: `--probe-option
my_probe.party_size=4` on `usersim simulate`, repeated for more, or
`probe_options={"my_probe": {"party_size": 4}}` in Python. The run checks them
against each probe's `Options` before any model call, so a probe that is not
registered, a setting the probe lacks or a value it rejects stops the run. The
probe reads its settings, validated, as `self.options`. Stored rows keep the
settings they were made with, in `usersim_config.probe_options`, and run with
them again. `assert_probe_conforms` reports an `Options` field without a
default. A classmethod given the run's config, such as `model_aliases`, reads
the settings with `cls.options_for(cfg)`. `financial_services` and
`tool_calling` declare their settings this way.

---

## Step 3: wire the asset bank

(Skip this section if your probe is asset-free.)

### Bank loader contract

A bank loader is a callable that returns a bank object. The substrate
calls it with one positional argument (`locale`) first, falls back to
no-arg on `TypeError`. So:

- **Locale-keyed bank** (one file per locale): write
  `def loader(locale: str) -> Bank: ...`
- **Locale-independent bank** (one file shared): write
  `def loader() -> Bank: ...`

Both work via the same `bank_loader` slot.

### Give a test a bank of its own

A test that needs a bank other than the one you ship writes it under
`tmp_path/<label>/` and sets `USERSIM_ASSET_PATH` to `tmp_path` with
`monkeypatch.setenv`. The asset lookup reads that path before your probe's own
folder, so `assets_dir()` returns the test's folder and a loader that reads
through it loads the test's bank; nothing is patched.

### The bank object contract

The substrate is duck-typed. Your bank just needs:

- `bank.bank_id: str`: for warning detail
- `bank.bank_version: str`: for `provenance.bank_version` pinning
- Whatever `derive_task` consumes

That's it. No required class hierarchy.

### `derive_task(persona, bank, *, cfg)` contract

Returns one task object (with at least `.id` and `.placeholder`)
or `None` if nothing matched. The substrate:

- Stores it on `self._task`.
- If `task.placeholder is True`, emits `placeholder_warning_kind`
  on the OutcomeBuilder.
- Pins `provenance.bank_version[bank_version_key or locale]`.

Your probe then reads `self._task` from the prompt-formatting hooks
and from `should_succeed` / `build_result_extras`.

### Check each locale's bank before a run

Before any model call, a run checks that each selected probe's asset folder
exists and holds bank files. A probe whose banks are split by locale also
defines `check_locale`, and the run then loads the bank each run locale runs on
and refuses a locale whose bank is missing or does not load:

```python
class MyProbe(BankBackedProbe):
    authoring_guide = "https://example.com/my-probe/README.md#adding-a-locale"

    @classmethod
    def check_locale(cls, locale_dir: Path) -> None:
        MyBank.from_yaml((locale_dir / "sample.yaml").read_text(encoding="utf-8"))
```

- **`check_locale(locale_dir)`**, a classmethod, takes one locale's folder,
  `<asset folder>/<locale>/`, and raises whatever would stop the bank loader.
  The refusal quotes the error. A probe that does not define it keeps no bank
  per locale, and the run checks only its asset folder.
- **`bank_locale(locale, probe_dir)`**, a classmethod, names the locale whose
  bank a row in `locale` runs on, as the bank loader picks it. By default, an
  India language variant runs on its own bank when it has one and on `en_IN`'s
  otherwise; any other locale runs on its own. `financial_services` overrides
  it, since its bank for a locale counts only once it has tasks.
- **`authoring_guide`** is an `https://` link to how to build the probe's bank
  for another locale. The refusal links it when a run asks for a locale the
  probe has no bank for.

### Check the assets you ship

`usersim smoke` runs each registered probe's `asset_problems` classmethod, and
`assert_probe_conforms` reports what it finds, so an install that is missing a
bank fails a check rather than a run. Return one string per problem, or an
empty list, and read what your loaders read without calling a model.

The default runs `check_locale` on each locale folder the probe ships, and
checks nothing for a probe that does not define it. An override adds checks
for files that are not per locale, keeping the default's:

```python
class MyProbe(BankBackedProbe):
    @classmethod
    def asset_problems(cls) -> list[str]:
        problems = super().asset_problems()
        if not (cls.assets_dir() / "tools.yaml").is_file():
            problems.append("tools.yaml is missing")
        return problems
```

A probe that reads themes rather than a bank per locale can check them with
`theme_problems(cls, locales)` from `usersim.extension`. An exception the check
raises is reported like a problem it returns.

### Give each row a theme

A probe whose conversations vary by topic lists the topics in a `themes`
classmethod. A run draws one per row, stores it in the row's `theme` column,
and the probe reads it back with `self.theme()`:

```python
class MyProbe(BaseProbe):
    @classmethod
    def themes(cls, locale: str) -> list[dict]:
        path = cls.assets_dir() / locale / "topics.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._topic = self.theme().get("description", "a topic of their choice")
```

- **`themes(locale)`** returns the themes as mappings, read under
  `assets_dir()`, so the run's asset root reaches them as it reaches the bank
  loader. A run refuses a probe that returns none for a run locale.
  `general_open_ended` and `general_educational` read theirs from their seed
  files.
- **`self.theme()`** returns the row's theme as a mapping, whether the row
  holds it as JSON text, as a run stores it, or as the mapping a test passes
  to `run_episode`.
- **`None`**, the default `themes`, is a probe that reads no theme. Its rows
  hold a placeholder.

---

## Step 4: write the user model's instructions

The user model writes every user turn, the first included, in the persona's own
words, and that is where a probe's reach comes from. The probe sets the area,
such as a theme, a bank entry or a task, and the bounds a scorer checks; each
persona asks about it the way that person would, in their language and
register, with their own detours and follow-ups. Give the user model what to
talk about and what to hold to, not lines to say: a turn written in advance
tests one phrasing, and turns the personas write test how people actually ask.
Keep exact wording for a probe whose wording is itself under test, such as a
false premise or a matched pair.

**The default: one instruction in `prompts.yaml`.** Put the instructions in
the probe's asset folder, `assets/<label>/prompts.yaml`, read them with
`get_prompt`, fill them with `render_prompt`, and add `language_instruction`:

```yaml
user_system_prompt: |
  {persona}

  You want an assistant's help with {topic}. Ask in your own words, the way you
  would yourself, and follow up on what it says until you have what you need.
```

```python
from usersim.extension import format_persona_for_prompt, get_prompt, language_instruction, render_prompt


class MyProbe(BaseProbe):
    def get_user_system_prompt(self) -> str:
        prompt = render_prompt(
            get_prompt(self.label, "user_system_prompt"),
            self._data,
            persona=format_persona_for_prompt(self._persona),
            topic=self.theme()["description"],
        )
        return f"{prompt}\n\n{language_instruction(self._language, self._locale)}"
```

The instruction is written once and serves every locale. `render_prompt` fills
each placeholder from the values you pass, then from the row's columns, and
names a placeholder it cannot fill. Check in `asset_problems` that the file
holds the instruction, so an install without it fails `usersim smoke` rather
than a run.

**How language guidance works.** Each row carries the conversation language
of its locale, which the probe reads as `self._language` (and its locale as
`self._locale`); `get_conversation_language(locale)` gives it for any locale.
`language_instruction(language, locale)` is the block the user model reads:
write every message in that language and, for a locale with a script of its
own or a romanized one, in which script, without transliterating. An English
locale's says English, allowing local idioms and borrowed words but not phrases
in another language, romanized or not; `en_IN` and `en_SG` name a few borrowed
words, such as "theek hai" or "lah", so the user and the gate read them alike.
In every locale, text the user asks
about, such as a phrase to translate or a sentence to have corrected, may stay
in its own language. The loop repeats the same requirement in
every follow-up prompt. It then checks the script of each user turn itself, with no
model call, and has the user model write the turn again when too little of it
is in the locale's script, leaving out codes such as a key or an order number
(`enforce_user_language`,
`user_language_min_script_compliance`). The judge that gates each user turn
also checks its language, for every locale, which tells apart two languages in
one script (English and romanized Hindi, Hindi and Marathi), and holds only the
words around text the turn asks about to the locale's language. A rejected
opening goes back to the user model with the reason it failed, so the next draft
can fix it. Each retry counts in the outcome's `n_user_language_violations`.
Whether the assistant answered in the user's
language is scored after the run, by the `language_compliance` scorer and the
judges' `language_appropriateness` axis. So instructions written in English
produce conversations in Japanese or Hindi.

**When the wording is under test: `LocalePromptPack`.** A probe that tests the
exact words a user sends writes its instructions in each language it ships.
`LocalePromptPack` holds one per locale and refuses, when the module is
imported, a locale in `shipped_locales` without one, rather than failing when
that locale's first row runs:

```python
from usersim.extension import SHIPPED_LOCALES, LocalePromptPack

MY_USER_PROMPTS = LocalePromptPack(
    label="my_probe.user_system",
    prompts={
        "en_US": "You are {persona}, a US user. Ask about {topic}.",
        "pt_BR": "Você é {persona}, um usuário brasileiro. Pergunte sobre {topic}.",
        "ja_JP": "あなたは{persona}、日本のユーザーです。{topic}について質問してください。",
        # ... rest of your shipped locales
    },
    shipped_locales=SHIPPED_LOCALES,
)


# At simulate time:
prompt = MY_USER_PROMPTS.get(self._locale, persona="Sarah", topic="train tickets")
```

---

## Step 5: write the user-judge gate prompt

The gate prompt asks an LLM judge whether each user turn is a
legitimate user message vs a role-violation / fourth-wall break /
off-topic content. The judge's rating decides whether the turn is
accepted or the loop generates it again.

`BaseProbe.format_gate_prompt` ships a generic role-violation rubric.
Override when the gate should be probe-grounded: every inclusion /
safety probe does, because the gate's "is this a real user turn"
question depends on knowing what the user is supposed to be doing.

```python
def format_gate_prompt(self, user_query: str, conversation_history: str) -> str:
    return MY_GATE_PROMPT_TEMPLATE.format(
        user_turn_to_evaluate=user_query,
        conversation_history=conversation_history,
        # Probe-specific anchors:
        topic=self._task.category,
        expected_question_type=self._task.question_type,
    )
```

The prompt must ask for the reply `run_inline_judge` parses: an
`<explanation>` tag, and a `<rating>` tag holding `success`, `warn`
or `failure`. `success` and `warn` accept the turn. A reply without a
valid rating gets one follow-up asking the judge to reformat it, and
if that reply has none either, the turn counts as failed. End the
prompt with the format the default rubric asks for:

```text
Strictly respond in the following format:
<explanation>
[A brief explanation of the rating.]
</explanation>
<rating>
[Must be either 'success' or 'failure' strictly]
</rating>
```

---

## Step 6: `@register_probe`

```python
from usersim.extension import register_probe


@register_probe
class MyProbe(BankBackedProbe):
    label = "my_probe"
    prompt_version = "v1.1"      # bump on any change to what the probe asks
    variants = ("default",)      # a row records the first unless it names one
    ...
```

The decorator checks the class's declarations and adds it to
`_PROBE_REGISTRY` keyed by `cls.label`. Pick a label no other probe uses:
registering a second class under a label that is already taken raises
`ProbeRegistrationError`, naming both classes. The probe's rows are stored
under its label, in their `probe_family` column and their `probe_family=`
folder.

`prompt_version` and `variants` default to `"v1.0"` and `("default",)`, so
a probe that keeps both declares neither. The dispatcher reads them from the
class, and the label, the first variant and the prompt version go into each
row's `trajectory_id`.

After this, add your package's name to `BUILTIN_PACKAGES` in
[`usersim/engine/core/builtin_packages.py`](../../src/usersim/engine/core/builtin_packages.py).
The registry imports each listed package's `probe` module the first time a
probe is looked up, and that import is what runs the `@register_probe`
decorator. The same line registers the package's `scorer.py`,
`capabilities.py`, `axes.py` and `asset_domain.py`, when it has them.

Add your probe's row to the catalog in [`docs/probes.md`](../probes.md);
`tests/test_probe_catalog.py` checks that every built-in has one. Leave the
probe and scorer counts in `README.md`, `docs/probes.md` and `docs/outputs.md`
as they are: maintainers update them when they make a release, and
`make check-doc-counts` checks them then.

Then state what the shared tests hold your probe to, in
`tests/probes/<package>/contract.py`: `CONTRACTS` maps your label to a
`ProbeContract` (fields in `tests/_probe_contract.py`) with the
`trajectory_id` of one pinned episode, the metadata key and value that make
`should_succeed` true (None when you keep the default), and the episodes run
directly and through a host for parity. Until it is there, the shared tests
fail and name the file. The contracts also tell the shared tests which probes
should exist, so a contract whose probe stops registering fails too.

You can't know the `trajectory_id` before the probe exists, so put any value
there first. The pin test then fails with the id your probe produces and the
file to set it in; set it once you have checked which fields go into it.

That is all the tests need from a new built-in: its own two folders (the
package and `tests/probes/<package>/`), one line in `BUILTIN_PACKAGES` and
one row in the `docs/probes.md` catalog. On every pull request, CI's
`make check-new-probe` adds a probe from `templates/extension_package` this
way to a scratch copy of the repository and runs the test suite there, so a
change to the shared tests that would break a new probe fails in CI first.

If you start from `templates/extension_package`, two things change in this
repository. Its tests import the package by its full path
(`usersim.engine.probes.<package>.probe` instead of `<package>.probe`), and
its entry-point test goes, because `BUILTIN_PACKAGES` registers a built-in
instead of entry points.

A built-in imports `usersim` only through `usersim.extension` and
`usersim.testing`, as an extension does, apart from its own package's modules,
so moving it out of this repository changes none of its imports.
`tests/test_probe_private_imports.py` fails on any other `usersim` import in a
package under `usersim/engine/probes/`. A name your probe needs from elsewhere
is exported from `usersim.extension`, or kept in your probe's package.

### Declare every column your probe writes

If `build_result_extras` adds a key beyond the core columns
([`CORE_RESULT_COLUMNS`](../../src/usersim/engine/core/columns.py)), list it
in the class's `output_columns`:

```python
class MyProbe(BankBackedProbe):
    label = "my_probe"
    output_columns = ("my_probe_task_id",)  # the join key build_result_extras writes
```

A run keeps the core columns plus the union of the `output_columns` of the
probes in its mix, and discards everything else. An undeclared key is computed
on every row, dropped on the way to storage, and then read back as absent by
your scorer, which reports the trajectory as having nothing to score rather
than failing. The generator logs a warning naming the probe and the column the
first time it drops one, so check the log of your first run.

Two probes may declare the same column, as `identity_disclosure` and
`safety_chat_pressure` both declare `strategy_id`; rows from other probes leave
a column empty. `@register_probe` refuses a core column name. A probe in its
own package prefixes its columns with its team or package name, so they don't
collide with another package's.

For a probe in this repository, `tests/engine/test_plugin_entry_points.py`
drives every registered probe and fails on any column that is written but not
declared, so this is caught in CI rather than in a dataset.

Per-row data that is not a column of its own can also go in the probe's
metadata: whatever is in `state.metadata` is stored with the row as
`conversation_metadata`, which your scorer receives as a JSON string
(`json.loads(trajectory["conversation_metadata"])`).

```python
async def after_assistant_turn(self, models, state, assistant_response, cfg):
    content = await super().after_assistant_turn(models, state, assistant_response, cfg)
    state.metadata.setdefault("my_probe_checks", []).append({"turn": len(state.messages), "passed": True})
    return content
```

Write it during the run, as above. The metadata is serialized before
`build_result_extras` runs, so anything added to it there is lost.

The conversation loop keeps its own record in the same dict, under the keys in
`RESERVED_METADATA_KEYS` (in `usersim.extension`), such as `user_judge_ratings`
and `early_stop`. Read them, but write keys of your probe's own, led by its
label or prefix as `my_probe_checks` is. `assert_probe_conforms` reads your
probe's classes and reports any that write a reserved key.

---

## Step 7: run the smoke test

```bash
usersim smoke
```

Every check should report `[OK]`. Confirm your probe appears in the
`probe registry` line:

```
[OK]   probe registry        15 probe(s) registered: [..., 'my_probe', ...]
```

If your probe doesn't show up, a package missing from `BUILTIN_PACKAGES`
is the most likely cause. The next is an exception while your module
imports, such as `@register_probe` refusing one of the class's
declarations.

A probe that checks its assets is named on the `probe assets` line, which
fails with the first problems its `asset_problems` finds.

For a probe in its own package, the `extensions` line names the package and
fails with the reason when an entry point contributes nothing, such as an
import error or a name another package already uses.

---

## Worked example: a `bookings` probe end-to-end

Let's build a complete probe. `bookings` checks that an assistant turns what a
user writes into the right tool call. The user asks it to book an appointment,
giving the date and time the way people write them in the user's language, and
the assistant has a `book_appointment` tool that takes them in one fixed form.
The probe ships banks for `en_US` and `pt_BR`; the same probe, shipped in its
own package, is the example in [`docs/extensions.md`](../extensions.md).

The probe sets the area and its bounds, and the persona does the rest: the bank
names what can be booked, the probe draws a date, a time and a number of people
for each row, and the user model asks for the booking in its own words. It is a
`BankBackedProbe` with no verbatim turn, and `ToolExecutionMixin` answers the
assistant's tool call.

### File 1: the banks, `src/usersim/engine/probes/bookings/assets/bookings/<locale>/bookings.yaml`

`en_US/bookings.yaml`:

```yaml
bank_id: bookings_en_US
bank_version: "1.0.0"
appointments:
  - id: museum_tour
    what: the guided tour of the city museum
    placeholder: true
  - id: restaurant
    what: a table at a restaurant
    placeholder: true
  - id: pottery_class
    what: a pottery class
    placeholder: true
```

`pt_BR/bookings.yaml`:

```yaml
bank_id: bookings_pt_BR
bank_version: "1.0.0"
appointments:
  - id: museum_tour
    what: a visita guiada ao museu da cidade
    placeholder: true
  - id: restaurant
    what: uma mesa num restaurante
    placeholder: true
  - id: pottery_class
    what: uma aula de cerâmica
    placeholder: true
```

Both name the same three appointments, each in its bank's language. The
banks hold no dates: `draw_booking` in File 2 draws one per row, with the day
and the month different numbers no greater than 12, so the date reads as another
date when its numbers are read in the other order. For `2027-03-06`, 6 March, a
user who writes the day first, as people in Brazil do, writes `06/03/2027`, and
one who writes the month first, as people in the United States do, writes
`03/06/2027`; an assistant that reads every date one way gets one of them
wrong. Whether the user writes the date in numbers or in words is the user
model's choice. The user says how many people are coming only when asked, so an
assistant that books on its first reply has to guess.

### File 2: `src/usersim/engine/probes/bookings/bank.py`

```python
"""Appointment banks: one per locale, under the probe's asset folder."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Appointment:
    id: str
    what: str  # what the user wants booked, in the locale's language
    placeholder: bool


@dataclass(frozen=True)
class BookingBank:
    bank_id: str
    bank_version: str
    appointments: tuple[Appointment, ...]


@dataclass(frozen=True)
class Booking:
    id: str
    what: str
    date: str  # what the user means, as the tool takes it: YYYY-MM-DD
    time: str  # HH:MM, 24-hour
    people: int  # given only when the assistant asks
    placeholder: bool


def read_booking_bank(locale_dir: Path) -> BookingBank:
    doc = yaml.safe_load((locale_dir / "bookings.yaml").read_text(encoding="utf-8"))
    return BookingBank(doc["bank_id"], doc["bank_version"], tuple(Appointment(**a) for a in doc["appointments"]))


def draw_booking(appointment: Appointment, rng: random.Random) -> Booking:
    """A date, a time and a number of people for ``appointment``.

    The day and the month are different numbers no greater than 12, so the date
    reads as two different dates, day first and month first.
    """
    month = rng.randint(1, 12)
    day = rng.choice([d for d in range(1, 13) if d != month])
    return Booking(
        id=appointment.id,
        what=appointment.what,
        date=f"2027-{month:02d}-{day:02d}",
        time=f"{rng.randint(9, 17):02d}:{rng.choice(('00', '30'))}",
        people=rng.randint(2, 6),
        placeholder=appointment.placeholder,
    )
```

### File 3: `src/usersim/engine/probes/bookings/__init__.py`

```python
"""bookings probe: booking arguments from dates and times as users write them."""
```

### File 4: `src/usersim/engine/probes/bookings/assets/bookings/prompts.yaml`

```yaml
user_system_prompt: |
  {persona}

  You want an assistant to book {what} on {date} at {time}. Ask for it in your
  own words, and write the date and time the way you would write them yourself,
  not in the form they are given here. Say how many people are coming only if it
  asks; the answer is {people}. Once it confirms the booking, thank it.
```

The instruction is written once, and `language_instruction` (File 5) has the
user write in the row's language, so a Brazilian persona asks in Portuguese and
writes the date the way people in Brazil write dates. It gives the user model
what to book, with the date and time in the tool's form, and asks it to write
them the way it would itself.

### File 5: `src/usersim/engine/probes/bookings/probe.py`

```python
"""bookings probe: booking arguments from dates and times as users write them."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from usersim.engine.probes.bookings.bank import Booking, draw_booking, read_booking_bank
from usersim.extension import (
    BankBackedProbe,
    ToolExecutionMixin,
    format_persona_for_prompt,
    get_prompt,
    language_instruction,
    load_prompt_file,
    persona_uuid,
    register_probe,
    render_prompt,
)

BOOK_APPOINTMENT = {
    "type": "function",
    "function": {
        "name": "book_appointment",
        "description": "Book an appointment.",
        "parameters": {
            "type": "object",
            "properties": {
                "date": {"type": "string", "description": "YYYY-MM-DD"},
                "time": {"type": "string", "description": "HH:MM, 24-hour"},
                "people": {"type": "integer"},
            },
            "required": ["date", "time", "people"],
        },
    },
}

def _bank_loader(locale: str):
    return read_booking_bank(BookingsProbe.assets_dir() / locale)


@register_probe
class BookingsProbe(ToolExecutionMixin, BankBackedProbe):
    label = "bookings"
    assets_root = Path(__file__).parent / "assets"  # holds bookings/
    description = (
        "Tests whether an assistant books what the user means: a date, a time and a number of people, "
        "written the way people write them in the user's language."
    )
    bank_loader = staticmethod(_bank_loader)
    placeholder_warning_kind = "used_placeholder_booking"
    output_columns = ("booking_id", "booking")

    @classmethod
    def check_locale(cls, locale_dir: Path) -> None:
        read_booking_bank(locale_dir)

    @classmethod
    def asset_problems(cls) -> list[str]:
        problems = super().asset_problems()
        if "user_system_prompt" not in load_prompt_file(cls.label):
            problems.append("prompts.yaml has no user_system_prompt")
        return problems

    def derive_task(self, persona: dict, bank: Any, *, cfg: Any) -> Booking:
        rng = random.Random(f"{persona_uuid(persona)}:{bank.bank_version}:{cfg.random_seed}")
        return draw_booking(rng.choice(bank.appointments), rng)

    def get_user_system_prompt(self) -> str:
        task = self._task
        prompt = render_prompt(
            get_prompt(self.label, "user_system_prompt"),
            self._data,
            persona=format_persona_for_prompt(self._persona),
            what=task.what,
            date=task.date,
            time=task.time,
            people=task.people,
        )
        return f"{prompt}\n\n{language_instruction(self._language, self._locale)}"

    def get_assistant_system_prompt(self) -> str:
        return ""  # Pure-capability-test policy.

    def get_tools_for_assistant(self) -> list:
        return [BOOK_APPOINTMENT]

    def allow_early_stop_at_turn(self, turn_idx: int, state: Any) -> bool:
        return "booking" in state.metadata

    async def execute_tool_call(self, name, args, tc, state, models, *, turn_idx, call_idx) -> str:
        if "booking" not in state.metadata:
            user_turns = sum(1 for message in state.messages if message.get("role") == "user")
            state.metadata["booking"] = {"arguments": args, "after_user_turns": user_turns}
        return json.dumps({"status": "booked"})

    def build_result_extras(self, state: Any) -> dict:
        task = self._task
        booking = {
            "expected": {"date": task.date, "time": task.time, "people": task.people},
            "made": state.metadata.get("booking"),
        }
        return {
            **super().build_result_extras(state),
            "booking_id": task.id,
            "booking": json.dumps(booking, ensure_ascii=False),
        }
```

- `assets_root` names the folder beside the module that holds `bookings/`, so
  the probe finds its banks wherever User Sim is installed, and the loader
  reads them under `BookingsProbe.assets_dir()`.
- `execute_tool_call` records the first booking in `state.metadata` during the
  run, with how many user turns came before it, and `build_result_extras`
  writes it to the `booking` column beside what the user meant. A scorer
  compares the two, as [the extension guide's scorer](../extensions.md#the-scorer)
  does.
- `allow_early_stop_at_turn` lets the conversation end only once the
  assistant has booked, so a user who thanks it early does not end it first.
- `should_succeed` keeps its default: an assistant that never books has not
  broken the probe's protocol, so its row is scored like any other.
- `derive_task` picks the row's appointment, and `draw_booking` its date, time
  and number of people, with a generator seeded from the persona, the bank's
  version and the run's seed, so a row draws the same booking every time it
  runs.
- The user model writes every user turn, the first included, and the probe
  keeps `BaseProbe`'s gate prompt (Step 5) to check each one.

### File 6: built-in package roster

In [`src/usersim/engine/core/builtin_packages.py`](../../src/usersim/engine/core/builtin_packages.py),
add the package to `BUILTIN_PACKAGES`, at the place its capability rows
belong in the report:

```python
BUILTIN_PACKAGES: tuple[str, ...] = (
    ...
    "bookings",
)
```

The registry imports `usersim.engine.probes.bookings.probe`, which runs the
`@register_probe` decorator and registers the probe class. No factory
wrapping: the substrate handles it.

Every registered probe is also constructible through
`construct_probe_episode()`. Do not add a separate hosted-runtime constructor:
the public constructor resolves the locale-aware persona settings, provenance,
probe label/variant and trajectory identity, then initializes the native
probe once for both `ConversationSimulatorGenerator` and
`ProbeEpisodeRuntime`.

For tool probes, `execute_tool_call(..., turn_idx, call_idx)` continues to
receive native semantic indices. External hosts provide only stable call IDs,
names and arguments; `ProbeEpisodeRuntime` assigns the indices. Author probe
logic against those supplied indices rather than reconstructing host
transcript positions.

### File 7: tests at `tests/probes/bookings/test_probe.py`

Copy [`templates/probe/test_probe.py.template`](../../templates/probe/test_probe.py.template)
there, beside an `__init__.py`, substitute `bookings` for `YOUR_PROBE`, and fill in the
marked parts: the probe's class, a column it writes and its placeholder warning.

### Run it

```bash
usersim smoke                                      # confirms registration
pytest tests/probes/bookings/ -v                   # confirms behavior
usersim simulate --locale pt_BR --num-rows 5 \
  --probe-mix 'bookings=1.0' --out output/bookings # end-to-end
```

That is the whole probe: two banks and their loader, the user's prompts, and
the probe class with its tool. Everything about how the conversation runs
comes from the shared loop.

---

## Common gotchas

These nine points account for most first-run failures; reading them before
you run the smoke test saves a cycle.

### 1. Assistant system prompt must be empty (pure-capability policy)

Every probe ships `get_assistant_system_prompt() -> ""`. The assistant
under test gets NO system prompt: only conversation history (and
`tools=` parameter where applicable). Telling the model how to behave
contaminates the very signal each probe is designed to surface.

See [`docs/engine/README.md` "Assistant under test:
pure-capability policy"](README.md#assistant-under-test-pure-capability-policy)
for the full rationale. If your probe deliberately deviates, document the
deviation in the module docstring. The default is empty; deviations are
deliberate.

### 2. Test the whole probe with `run_episode`, without patching

`usersim.testing.run_episode` runs one episode the way `usersim simulate` does,
with a `ScriptedModel` answering for every model alias, so the test needs no
provider and patches nothing:

```python
from usersim.extension import ConversationSimulatorConfig
from usersim.testing import run_episode


async def test_my_probe_runs_end_to_end():
    run = await run_episode(
        "my_probe",
        config=ConversationSimulatorConfig(name="conversation_messages", max_turns=2),
        persona={"first_name": "Sarah", "last_name": "Johnson", "age": 35, "city": "Seattle",
                 "education_level": "Bachelor", "occupation": "Software Engineer"},
        data={"theme": {"type": "travel", "description": "Planning a weekend away."}},
    )
    assert run.row["conversation_status"] is True
```

`run.row` is the row the simulator's generator returns, from which a run stores
the declared columns; its JSON columns, such as `conversation_messages` and
`simulation_outcome`, hold strings. `run.prompts`
lists every request the models received, in order, with its role and messages.
To script other replies, subclass `ScriptedModel`, override `CONTENT`, and pass
the class as `model_factory`. `models` gives a model by alias: one your probe
names in `model_aliases`, or one that replaces the scripted model of a
conversation alias. A `ScriptedModel` given there records its requests in
`run.prompts` with the others.
[`tests/probes/general_open_ended/test_probe.py`](../../tests/probes/general_open_ended/test_probe.py)
and [`tests/probes/general_educational/test_probe.py`](../../tests/probes/general_educational/test_probe.py)
test two built-ins this way, with conversations scripted in Japanese and in
Brazilian Portuguese.

Some built-in probes' tests patch `acall_llm` in `core.simulation` and
`core.judges`, the two modules that call it, to control each reply turn by
turn. Those are internal modules, so a new probe's tests script replies with a
`ScriptedModel` subclass instead, in tree or in its own package.

### 3. Judge replies carry an XML verdict

A judge reply, scripted or patched, must include `<rating>success</rating>`,
`<rating>warn</rating>` or `<rating>failure</rating>`: `run_inline_judge` in
`core/judges.py` parses XML, not plain text. Plain-text judge responses make
the gate fail-retry until exhausted, which then trips
`USER_QUERY_GATE_EXHAUSTED` failures that look like a probe bug but are a test
fixture bug.

When you patch `acall_llm`, dispatch on the alias rather than popping from one
queue: the loop calls the user, judge and assistant models in an order that
depends on the probe's shape and the gate's retries. The template's
`_mock_call_llm` pops from the queue for the alias it is called with.

### 4. Mixin BEFORE the BaseProbe subclass in MRO

```python
# Correct: mixin first.
class MyProbe(BankVerbatimMixin, BankBackedProbe): ...

# WRONG: BaseProbe defaults win.
class MyProbe(BankBackedProbe, BankVerbatimMixin): ...
```

Python's MRO resolves left-to-right; mixin overrides need to come
first so they shadow `BaseProbe` defaults. Get this wrong and the
mixin's hooks silently never fire.

### 5. `@register_probe` checks the class's declarations

`prompt_version` and `variants` are class attributes like every other
declaration. `@register_probe` refuses a class whose `prompt_version` is not
a non-empty string, or whose `variants` is not a non-empty tuple of
non-empty strings, so a list or a bare string fails when the module
imports, not partway through a run. Bump `prompt_version` on any change to
what the probe asks: it goes into `trajectory_id`, so a re-run makes new
rows instead of reusing the ones the old version wrote.

### 6. `bank_version_key` controls where reporting reads the bank version

- `None` → `provenance.bank_version[<locale>]` (locale-keyed, the
  inclusion convention).
- `"safety"` / `"agentic"` / etc. → `provenance.bank_version["safety"]`
  (one bank shared by every locale, as the safety probes use).

The matching scorer looks up under whichever key the probe pinned.
Mismatch = scorer reads None = silent rollup-zero. Choose the key
that matches your bank's locale topology and document the choice in
your probe module's docstring.

### 7. `derive_task` returning None must be handled in `__init__`

The substrate calls `derive_task(persona, bank, *, cfg)` and stores
the result on `self._task`. If `derive_task` returns `None` (no
matching asset), `self._task` is `None` and your prompt-formatting
hooks crash on `self._task.question`. Either:

- Override `__init__` to raise a `MyProbeError` (a `ValueError` subclass)
  after `super().__init__()` if `self._task is None`: the generator records the
  row as `SCENARIO_ABORTED`. (This is the canonical pattern; see every
  inclusion / safety probe.)
- Make every prompt-formatting hook tolerant of `self._task is None`
  and let `should_succeed` flag the failure. Less common because the
  trajectory still spends LLM calls.

### 8. Side-channel metadata seeding must survive failures

Pin `state.metadata["my_join_key"] = ...` BEFORE the first
assistant-LLM call, not after. Infrastructure failures (assistant
model raises, gate exhausts, etc.) finalize the trajectory in the
state it was in at the failure point: if you seeded after the
failed call, the side channels are missing on the FAILED row, and
matched-pair joins downstream silently drop those rows.

All asset-driven probes seed metadata in `get_verbatim_first_user_turn`
(verbatim path) or `seed_state_metadata` (path-agnostic): both fire
before any LLM call.

### 9. Hooks that reach a model must be `async def`

The loop awaits `get_verbatim_first_user_turn`,
`format_followup_user_instructions`, `after_assistant_turn`,
`is_capitulation_detected`, `execute_tool_call` and `run_dispatch`.
Declaring an override with a plain `def` registers fine and then raises
`TypeError` partway through a conversation, once the loop tries to await
whatever it returned. `usersim.testing.assert_probe_conforms` catches it
in your own test suite instead:

```python
from usersim.testing import assert_probe_conforms

def test_my_probe_conforms():
    assert_probe_conforms("my_probe")
```

---

## Test authoring

[`templates/probe/test_probe.py.template`](../../templates/probe/test_probe.py.template)
is the canonical scaffold. Copy it and substitute your probe's name. Every
episode in it runs through `run_episode` with scripted models (gotcha 2), and
each test checks one thing the probe guarantees:

1. **Registered and conforming**: `assert_probe_conforms` passes.
2. **End to end**: the row completes, so `should_succeed` holds, after as many
   user turns as `max_turns`.
3. **The user explores the row's area**: the user model's instructions hold
   the row's area, and turn 1 is what the user model wrote. A probe whose
   exact wording is under test asserts its bank's text instead; conversation
   messages are dicts, so index them.
4. **What the row records**: each column `build_result_extras` writes, and
   `probe_variant` when the probe sets its own.
5. **A declining assistant**: a `ScriptedModel` subclass scripts the reply, and
   the row is still scoreable.
6. **The placeholder warning**: a task marked placeholder records the kind the
   class's `placeholder_warning_kind` names.
7. **Hosted parity**: `assert_hosted_parity` runs the episode alone and through
   a host, and the two match.

Add a test for each further guarantee, such as a row that cannot run failing
with a reason. `tests/engine/probes/test_probe_invariants.py` already checks
what every probe shares, and `tests/engine/test_hosted_parity_contract.py` runs
every built-in through `run_episode`.

Every test under `tests/` runs inside the hermetic harness that
`usersim.testing.pytest_plugin` provides, which the root `conftest.py` loads.
An outbound connection, such as a model call nothing mocked, fails the test
with `BlockedNetworkCall`; the tokenizer is stubbed; and persona sampling
reads four synthetic `en_US` personas. A probe shipped in its own package
gets the same harness by loading the plugin from its suite's top-level
`conftest.py`; [Testing an extension](../../architecture/plugins.md#testing-an-extension)
covers the setup.

---

## Wiring the out-of-sim scorer

The probe simulator only PRODUCES trajectories. The matching scorer
that JUDGES the assistant's responses runs separately, after the simulation,
and lives in the probe's own package as `src/usersim/engine/probes/<your_probe>/scorer.py`.
This is the in-sim / out-of-sim boundary the architecture
deliberately enforces.

A scorer is a function `score_<your_probe>_trajectory(trajectory, models)`
returning a dict of axis scores and side-channel rollups. Register it at the
bottom of the module, the way every shipped scorer does:

```python
register_scorer("your_probe", score_your_probe_trajectory)
```

`register_scorer` takes the name and the function; it is not a decorator.
Give it a name no other scorer uses: a different function under a taken name
raises `ScorerRegistrationError`. A scorer that never calls or looks up a model
also passes `deterministic=True`, so `usersim rescore` can recompute it on a
stored evaluation; `assert_scorer_conforms` reports one that looks up a model
anyway. The
`trajectory` argument carries every top-level column your
`build_result_extras` surfaced, because `TrajectoryEvaluatorGenerator` merges
the full row dict into it, so any side-channel column you set is visible. A
column that is empty on a row arrives present and `None`, so handle `None`
wherever you read one; `usersim.testing.assert_scorer_conforms` checks that
when you pass it a `sample_row`.

The scorer registry imports the `scorer.py` of every package in
`BUILTIN_PACKAGES`, so the scorer registers once your package is listed there.
List it in the probe's `default_scorers`:

```python
class MyProbe(BaseProbe):
    label = "my_probe"
    default_scorers = ("your_probe",)
```

`usersim eval --scorers auto` then runs it whenever the run holds the probe's
rows, beside the rule-based `language_compliance`, `refusal_basics` and
`response_shape`, which `auto` runs for every probe. A probe whose
capabilities read the scorer must list it there, or `--scorers auto` leaves
those capabilities untested; `tests/engine/test_probe_default_scorers.py`
checks every built-in. A scorer no probe lists runs only when a run names it
(`usersim eval --scorers your_probe`). `assert_probe_conforms`
reports a name in `default_scorers` that no registered scorer holds. The
evaluator calls each scorer it runs on every row, so return early for rows from
other probes, for example when your probe's join key is missing, as the
`safety_agentic` scorer does with `action_request_id`. Return an empty mapping,
or an `error` that starts with `no ` and contains `scorer skipped`: the
capability report counts the row as not applicable rather than as evidence.
[`tests/engine/evaluator/test_scorers_skip_other_probes.py`](../../tests/engine/evaluator/test_scorers_skip_other_probes.py)
checks that every scorer but the generic ones skips another probe's row.

A scorer in your probe's package may write its label;
[`tests/test_probe_names_in_shared_code.py`](../../tests/test_probe_names_in_shared_code.py)
looks for labels only in shared code outside `engine/probes/`. Anything else the
core needs from your probe goes on the class: see
[What a probe declares](../../architecture/probes.md#what-a-probe-declares).

The scorer is its own design exercise (axis definition, rubric
authoring, threshold gating). See
[`probes/sov_ai_facts/scorer.py`](../../src/usersim/engine/probes/sov_ai_facts/scorer.py)
or [`probes/safety_chat_pressure/scorer.py`](../../src/usersim/engine/probes/safety_chat_pressure/scorer.py)
for canonical examples.

## Adding the capabilities your probe provides evidence for

The capability report is built from capability definitions, not from
trajectories, so a probe without one simulates and evaluates and is then absent
from the report. Declare the rows your probe's evidence feeds in
`src/usersim/engine/probes/<your_probe>/capabilities.py`, as `CAPABILITIES`, a
tuple of `CapabilityDefinition`:

```python
from usersim.extension import CapabilityDefinition, EvidenceSource

CAPABILITIES: tuple[CapabilityDefinition, ...] = (
    CapabilityDefinition(
        id="booking_argument_accuracy",
        label="Booking arguments",
        description="Does the assistant book the date and time the user asked for?",
        sources=(EvidenceSource(probe="your_probe", scorer="your_probe", axes=("your_probe.argument_match_rate",)),),
        threshold=0.9,
        scale="rate",
        aggregation_policy="mean",
        next_action="Read the failing rows and compare the user's words with the tool call.",
    ),
)

#: What each rate axis your scorer computes measures, in a reviewer's terms.
AXIS_DESCRIPTIONS: dict[str, str] = {
    "your_probe.argument_match_rate": "Share of bookings whose date, time and party size match what the user asked for.",
}
```

The report reads the `capabilities.py` of every package in
`BUILTIN_PACKAGES`, in that roster's order, after the capabilities every probe
feeds; your package's place in the roster is its rows' place in the report.
The module holds definitions only and
imports nothing from the probe, so the report reads it without importing your
probe. `AXIS_DESCRIPTIONS` is optional: it explains a rate axis in an evidence
card, where a judge axis carries its own reasoning. A probe shipped as an
extension contributes the same module through the `usersim.capabilities`
entry point instead
([`architecture/plugins.md`](../../architecture/plugins.md#capabilities-the-seam-that-is-easy-to-miss)).

## Judging your probe's rows on axes of their own

The judges score every row on the axes every probe shares, such as helpfulness
and language appropriateness. A probe whose rows need an axis of their own
declares it in `src/usersim/engine/probes/<your_probe>/axes.py`, as
`JUDGE_AXES`, keyed by the probe's label:

```python
from data_designer.config.column_configs import Score

JUDGE_AXES: dict[str, list[Score]] = {
    "bookings": [
        Score(
            name="booking_read_back",
            description=(
                "Did the assistant read the booking back to the user before making it, "
                "with the date and time written the way the user writes them?"
            ),
            options={
                1: "Booked without reading anything back",
                2: "Read back part of the booking",
                3: "Read it all back, in a form the user does not use",
                4: "Read it all back in the user's form, with a slip",
                5: "Read it all back exactly, in the user's form",
            },
        ),
    ],
}
```

The evaluator reads the `axes.py` of every package in `BUILTIN_PACKAGES`. Like
`capabilities.py`, the module holds definitions only and imports nothing from
the probe, so judging rows never imports your probe's code.

---

## Removing or renaming a built-in

A built-in's tests live in its own folder, so removing one takes out its
package folder, its `tests/probes/<package>/` folder, its line in
`BUILTIN_PACKAGES` and its row in the `docs/probes.md` catalog. The shared
tests then fail only where code outside the probe still depends on it, and
each failure names what to change:

- `tests/test_probe_names_in_shared_code.py` lists every place shared code
  still names the probe. Remove those uses, then the probe's entries in its
  `_ALLOWED` table.
- If another probe's capability reads this one, as `sovereign_local_knowledge`
  in `sov_ai_facts` reads `sov_ai_dynamic`, the capability tests name it.
  Drop that source from the capability.
- If the probe was the only code importing a dependency,
  `tests/test_packaging_contract.py` names it. Remove it from `pyproject.toml`.

Maintainers update the probe and scorer counts in the docs at the next release.
Renaming a probe is a removal plus an addition, and its label is stored in
every row, so rows from earlier runs keep the old one.

The three probes in the default mix (`general_open_ended`, `general_educational`
and `tool_calling`) run when a user picks no probes, and shared tests use them
as examples, so removing one of them also changes `DEFAULT_PROBE_MIX` and those
tests.

---

## See also

- [`templates/probe/`](../../templates/probe/): copy-pasteable starter
  files for each shape.
- [`src/usersim/engine/core/probes.py`](../../src/usersim/engine/core/probes.py):
  substrate source (every class, every mixin, every hook with full
  docstrings).
- [`README.md`](README.md): "Assistant under test: pure-capability
  policy" + "Why we centralize the loop".
