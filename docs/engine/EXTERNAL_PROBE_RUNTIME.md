# External Probe Runtime

`ProbeEpisodeRuntime` lets an external host run a User Sim episode without
reimplementing any part of it. User Sim runs the unmodified probe dispatch as a
background task and pauses at every model boundary; the host answers each pause
with a model response. Per-episode settings, user-turn gates, judges, early
stop, tool execution and finalize stay User Sim's.

The host never assembles a prompt, picks a tool index, or decides when a turn
ends. Each paused request states what comes next.

## Materializing inputs

Materialize resolved rows without model calls, then construct runtimes from
them:

```python
from usersim.engine.external import ProbeEpisodeRuntime, materialize_episode_inputs

rows = materialize_episode_inputs(
    locale="en_US",
    num_rows=1,
    probe_mix={"tool_calling": 1.0},
    random_seed=42,
)

runtime = ProbeEpisodeRuntime.from_resolved_row(rows[0], models=runtime_models)
```

This uses the same Data Designer persona, probe, theme and toolset sampler
graph as `usersim simulate`; the host does not select panel indices or author
themes and toolsets. Rows carry the persona, probe inputs, locale-aware
behavioral settings, probe label and variant, trajectory ID, provenance, and
the `usersim_config` snapshot `from_resolved_row()` restores. `models_path` and
`assets_dir` are optional overrides. Model configuration supplies trajectory
identities; no configured model is called. Before sampling, it checks each
probe's bank as `usersim simulate` does, and raises `ValueError` when a probe in
the mix has no usable bank for the locale.

Rows are the dataset: store them, and replay from the stored rows. Regenerating
the same rows from the same seed is explicitly *not* guaranteed, because
nothing depends on it.

The equivalent CLI is:

```bash
usersim simulate --locale en_US --num-rows 1 \
  --probe-mix tool_calling=1 --random-seed 42 \
  --materialize-inputs --out episode-inputs.jsonl
```

## Running stored rows

To run stored rows with your configured models, without hosting the episode,
pass them back to `simulate`. Each row runs exactly as stored, and is saved
where `usersim eval` reads it:

```bash
usersim simulate --inputs episode-inputs.jsonl --models my_models.toml --out output/trajectories
```

or from Python:

```python
from pathlib import Path

from usersim.engine.external import simulate_episode_inputs

result = simulate_episode_inputs(rows, out=Path("output/trajectories"), models_path=Path("my_models.toml"))
print(result.run_id, result.written, result.skipped)
```

- **Checked before any model call.** The rows are checked as
  `usersim simulate --inputs` checks them, including each probe's bank for its
  rows' locales, and `ValueError` names what stops them.
- **One run per setup.** A setup is everything that can change a
  conversation, in a core part every row shares and a part for each probe
  in the rows' mix. The core part:
  - each simulator model as Data Designer sends it, provider settings
    included
  - whether the assistant's earlier reasoning is replayed
  - the rows' shared settings, apart from each probe's settings
  - the `USERSIM_*` variables, apart from the asset search path
  - model backend, User Sim and Data Designer releases

  A probe's part:
  - the contents of its asset folders, and of each probe's it reads
    (`asset_labels`), on every root it searches
  - its prompt version
  - each model it names in `model_aliases`
  - its settings in `probe_options`
  - the release of the package that registers it, for an extension

  Running again with the same setup resumes its run and skips the rows already
  saved there, so a caller can run rows in batches. A run resumes when its
  core part and the part of every probe in the rows' mix match; otherwise the
  rows start a run of their own.
- **Ids.** Each saved row gets a `trajectory_id` of its own, derived from the
  stored row, the core part and its own probe's part, so a change to one
  probe's setup gives only that probe's rows new ids. The stored row's id is
  kept as `input_id`, so two runs of the same rows pair on it:
  `x.merge(y, on="input_id")`. A stored row
  whose contents changed under the same id is refused in the run that already
  holds it.
- **Stored fields are saved with the rows.** A field whose values are all one
  plain type (text, true/false, a decimal, or an integer within signed 64
  bits) keeps that type; anything else, such as a nested value, integers mixed
  with decimals, or a larger integer, is saved as JSON text. The choice is
  made from the rows of each call, so running the same rows again saves each
  field the same way. Batches into one run read back exactly when every batch
  makes the same choice for a field. When two don't (integers in one,
  decimals in another), reading the run reconciles them, which can round
  large integers, turn true/false into numbers, or mix plain text with JSON
  text. Run such a field's rows in one call.
- **The conversation runs with the stored id,** as a hosted episode does, so
  every setup sees the same scenario (the tools `tool_calling` offers, say). A
  move hook registered during such a run therefore reports the stored id, the
  saved row's `input_id`.
- **Settings come from the rows.** Each row runs with the settings it was
  stored with, so a sampling flag (`--max-turns`, `--probe-mix`, ...) set to
  anything but its default is refused. The one exception is replaying the
  assistant's reasoning: like the assistant itself, it comes from this run's
  models file (`replay_reasoning` on `assistant_model`), whatever the rows were
  stored with. The rows in one call must share their settings apart from
  locale, asset folder and that replay setting.
  `--assets-dir` replaces the asset folder the rows were stored with, and is
  required when that folder doesn't exist on this machine. Rows stored by a
  run that named no folder read each probe's own assets.
- **Concurrent writers.** Writes into `--out` take a lock, so two calls can
  share it. On a filesystem without file locks, or whose locks don't reach
  every node (Lustre mounted without `flock` or with `localflock`, NFS with
  `local_lock=flock`, `local_lock=all` or `nolock`), writing goes ahead, with
  a warning where file locks are missing. There, two calls at the same time
  with one setup can each start a run, and two resumes of one run at the same
  time can save a row twice, or both versions of a changed row.

## Declaring the host's models

Trajectory identity is keyed on the resolved model id, and `identity_disclosure`
cannot grade an assistant it cannot name, so a host that proxies model calls
still declares what is behind each role:

```python
from usersim.engine.external import HostRoleModel

runtime_models = {
    "user_model": HostRoleModel(model_name="my-provider/user-model", max_tokens=2048),
    "assistant_model": HostRoleModel(model_name="my-provider/model-under-test", max_tokens=4096),
    "judge_model": HostRoleModel(model_name="my-provider/judge-model"),
    "summary_model": HostRoleModel(model_name="my-provider/summary-model"),
}
```

`max_tokens` is the role's budget; User Sim scales it for non-Latin-script
locales exactly as it does for a configured model, and the scaled value arrives
in the request's `parameters`.

`tool_calling` also simulates each tool's response with `api_response_model`, a
model User Sim calls itself rather than sending to the host. A host running
`tool_calling` therefore passes one: anything exposing the same `acompletion()`
as a Data Designer model facade.

```python
runtime_models["api_response_model"] = my_tool_response_model
```

A probe names any other model it calls in `model_aliases` on its class.
`financial_services` optionally embeds its `kb_search` queries with the model
named by its `embedding_model_alias` setting (`embedding_model` unless the
config's `probe_options` names another; any model exposing
`agenerate_text_embeddings()`); without one, dense retrieval falls back
to lexical search with a warning, so results can differ from a standalone run
that has one configured.

### Replaying the assistant's reasoning

When the row's `usersim_config` sets `replay_assistant_reasoning` (from
`replay_reasoning = true` on `assistant_model` in the models file), each
assistant request's earlier assistant messages carry their
`reasoning_content`. Forward them to the model as they are. No other role's
messages ever carry the assistant's reasoning. Replay only helps where the endpoint passes `reasoning_content` on earlier assistant messages through to the model; a server or chat template that drops earlier thinking makes it a no-op.

### Running on the configured models

An extension that runs its own episodes, rather than handing rows to
`usersim simulate`, can still run them on the models a models file
configures: `model_facades` builds one facade per alias, with providers, keys
and inference settings resolved as a run resolves them. Building them calls no
model.

```python
from pathlib import Path

from usersim.engine.external import (
    ConversationSimulatorConfig,
    ConversationSimulatorGenerator,
    model_facades,
    replays_assistant_reasoning,
)

config = ConversationSimulatorConfig(
    name="conversation",
    replay_assistant_reasoning=replays_assistant_reasoning(Path("my_models.toml")),
)
generator = ConversationSimulatorGenerator.with_models(config, model_facades(Path("my_models.toml")))
row = await generator.agenerate(stored_row)
```

`ConversationSimulatorGenerator.with_models(config, models)` runs one stored row
per `agenerate` call on the models given, and returns the row `usersim simulate`
would write for it. It labels the debug log with the row and flushes it, as a
run does. `agenerate` works on a copy of the row, so the same stored rows can
be run again under another setup. `models` needs `user_model`,
`assistant_model` and `judge_model`; `summary_model` falls back to
`user_model`, and `api_response_model` is needed only by a probe that
simulates tool responses, such as `tool_calling`, whose rows are aborted
without it. To run stored rows end to end, with a run record, locking and
resume, prefer `simulate_episode_inputs` ([Running stored rows](#running-stored-rows)).

`model_facades(models_path=None, *, aliases=None)`:

- `models_path`: the models file; `None` reads the default one, as a run does.
- `aliases` (keyword-only): the aliases to build, for example
  `aliases=("user_model", "assistant_model")`. By default every alias in the
  file is built. An alias the file doesn't declare raises `ConfigError`.
- The facades use async clients, as a run's pipeline does.
- An unset key's environment variable is logged as a warning, for the whole
  file, as a run checks it.
- Nothing is written under the working directory, and the caller's logging is
  left as it is. Data Designer seeds its own defaults under
  `DATA_DESIGNER_HOME` the first time, as for any run.

`replays_assistant_reasoning(models_path=None, *, store_reasoning=True)` reads
the same file's `replay_reasoning` with the same check a run applies, so the
episode replays as a run would. It raises `ConfigError` for a setup that cannot
replay. The facades go to `ProbeEpisodeRuntime` the same way.

Both raise `ConfigError`, which `usersim.engine.external` exports so a host can
catch it.

### Saving rows where `usersim eval` reads them

A host that runs episodes row by row can save the rows in the layout
`usersim eval`, `latest_run_id` and `read_partitioned_dataset` read:

```python
from pathlib import Path

from usersim.engine.external import run_subroot, trajectory_frame, write_partitioned_dataset

write_partitioned_dataset(trajectory_frame(rows), run_subroot(Path("output/trajectories"), run_id))
```

`trajectory_frame(rows)` takes the rows `agenerate` or `finalize` returned and
gives them the columns `usersim simulate` saves: it leaves out `usersim_config`
and the full `persona`, which a stored row carries. The columns the simulator
writes keep their values as they are, so a probe's list columns stay lists; any
other column Parquet can't hold (an empty mapping, or a mix of types) is saved
as JSON text, as `simulate_episode_inputs` saves a stored column. Without it,
the full persona lands in the saved rows, and an empty mapping in the stored
config makes Parquet refuse the write. Each row keeps its own `trajectory_id`;
`simulate_episode_inputs` gives each row a new one and keeps the stored id as
`input_id`.

Rows from a `ProbeEpisodeRuntime` built directly carry no `usersim_config`, so
pass the run's config, as in `trajectory_frame(rows, config=config)`. Without
it, a persona kept under a custom `persona_column` would be saved. Call it once
on all of a run's rows: whether a stored column is saved as JSON text is
decided from the rows of one call. A stored value JSON cannot represent (a
datetime, say) raises `ValueError`, as `simulate_episode_inputs` refuses it.

`run_subroot(root, run_id)` is the run's folder, `<root>/run=<run_id>/`.
`latest_run_id` takes the greatest id as the newest, so use the Unix epoch
second as a string, as `usersim simulate` does. `write_partitioned_dataset`
writes the rows under it, partitioned by `locale` and `probe_family`, and raises
`ValueError` when a row lacks either column. It writes the parquet files only:
no run record, no lock against another writer, and no resume, which
`simulate_episode_inputs` adds.

## Driving the episode

`advance()` is the whole loop. The first call takes no result; every later call
records one model response:

```python
event = await runtime.advance()
while isinstance(event, ActivationRequest):
    reply = await call_your_model(event.role, event.messages, event.tools, event.parameters)
    event = await runtime.advance({
        "activation_id": event.activation_id,
        "response": {
            "role": "assistant",
            "content": reply.content,
            "reasoning_content": reply.reasoning,
            "tool_calls": reply.tool_calls,
        },
        "usage": {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens},
        "finish_reason": reply.finish_reason,
    })

row = await runtime.finalize()
```

`usage` and `finish_reason` are optional; pass them when your provider reports
them. `finish_reason` is the provider's, as on an OpenAI choice (`"length"` for
a cut-off reply); Anthropic's stop reasons are mapped to OpenAI's as for a
configured model, so `"max_tokens"` also reads `"length"`. Probes see both
exactly as they would from a configured model, and neither is written into the
transcript.

Each `ActivationRequest` carries:

- `role`: `user`, `assistant`, `judge` or `summary`;
- `messages`: the exact input User Sim would send, so the host never builds one;
- `tools` and `tools_enabled`: whether User Sim is offering tools for *this*
  call, usually to the assistant, and to the user when the probe's simulated
  user acts through a tool. It disables them when the probe's loop asks the
  assistant for a final answer;
- `continues_turn`: whether this request continues its side's turn already in
  progress rather than opening a new one. An assistant request continues the
  turn when no user message has arrived since the assistant's previous request
  (a tool loop's answer step). A user request continues it when no assistant
  message has arrived since the user's previous request: a guarded user's move
  proposal, a re-ask after a veto and the utterance that follows are one turn.
  A continuing request can also be a retry whose output replaces the previous
  attempt rather than adding to it, such as a user message regenerated after
  the judge rejects it, or an assistant reply resampled;
- `parameters`: the sampling options User Sim would have passed.

Recording the same `activation_id` with an identical payload is idempotent and
replays the same transition, including after the episode completes. Reusing an
id with a different payload is rejected.

`finalize()` returns the row User Sim's own dispatch produced: the resolved input
row updated with the result, which is what `ConversationSimulatorGenerator`
writes for the same inputs. Loop-written columns such as `user_query` are on it.
`close()` cancels a running episode.

## Tool calls

The host records the assistant's response, tool calls included, **before**
issuing those calls. User Sim's own loop then executes them, in its own context
and with its own `turn_idx` and `call_idx`, and the payloads become available:

```python
event = await runtime.advance({"activation_id": ..., "response": response_with_tool_calls})
for call in response_with_tool_calls["tool_calls"]:
    payload = await runtime.tool_result(call["id"])
```

Payloads are returned verbatim, as plain strings, and are never parsed or
re-encoded; several probes' simulated responses are not JSON.

A probe caps how many calls it executes per turn. A recorded call beyond that
cap never runs, and `tool_result()` raises for it; `executed_tool_calls()` is
the authoritative list of what ran. With `max_assistant_attempts` above 1, a
turn the assistant judge rejects is undone and requested again: the new request
continues the turn (`continues_turn`), and its `messages` no longer hold the
rejected attempt. Its calls stay in `executed_tool_calls()`, since they ran and
the host saw their results, while the transcript keeps only the accepted
attempt's.

A host that cannot record tool calls simply returns one model response per
request with no `tool_calls`; User Sim runs the tools either way.

A user activation can offer tools too, when a probe's simulated user acts
through one: the guarded health-disclosure variants commit each move with
`commit_move`. Record the user's tool calls in the response as usual. The
probe's own loop consumes them, as in a local run: they are not executed as
tools, so do not call `tool_result()` for them, and they appear in neither
`executed_tool_calls()` nor `num_tool_calls`. If the probe rejects a move, it
answers the call with a `tool` message and asks again, so that answer arrives in
the next user activation's `messages`.

## Contract errors

Recording a response that breaks the probe's loop rules (tool calls when the
request offers no tools or comes from a judge or summary activation, an
unoffered tool name, a missing or repeated call id)
raises `EpisodeContractError` from `advance()`. These are host bugs, so they are
raised at the call that made them: they never consume a model retry and are
never attributed to the model under test.

## Writing a hostable probe

Probes on the shared `ConversationLoop` are hostable with no extra work. A probe
that does its own work has two obligations:

- A custom `run_dispatch` must accept `state` and `seed_state`, reuse the
  supplied state, and skip seeding when asked. See `templates/probe/generator_agentic.py`.
- A probe that executes its own tool calls must call `on_tool_call_executed()`
  immediately after appending each `role: "tool"` message, or the payloads it
  produced never reach its host. See `templates/probe/generator_tool_calling.py`.

Check both, and overall parity, from your own test suite:

```python
from usersim.testing import assert_hosted_parity

async def test_my_probe_is_hostable():
    await assert_hosted_parity("my_probe", config=cfg, persona=persona, data=data)
```

It runs one episode standalone and one hosted against scripted models and
reports every difference, including prompts. `usersim.testing.hosted_parity_report`
returns the findings as a list instead of raising.

## Supported probes

Every registered probe is hostable, and the check above runs against all of
them so this document cannot drift from what the probes actually do.
