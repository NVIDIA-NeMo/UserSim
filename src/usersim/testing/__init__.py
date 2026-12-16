# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conformance checks an extension author can run against their own code.

The registries accept anything advertised under the right entry-point group.
That is the point -- but it means a probe or scorer with a subtly wrong shape
registers successfully and then fails somewhere deep in a run, usually after
spending money. These checks move that failure to the author's own test suite.

Each check comes in two forms: a ``*_problems`` function returning a list of
human-readable findings, and an ``assert_*`` wrapper that raises with all of
them at once. The list form exists so a caller can report every problem in
one pass instead of fixing them one failure at a time.

Usage from an extension's own tests::

    from usersim.testing import assert_probe_conforms

    def test_my_probe_conforms():
        assert_probe_conforms("my_probe")

These checks are also run against the built-in probes and scorers, so the
suite cannot drift into describing a contract this project does not itself
keep.

``run_episode`` runs one episode of a probe offline with ``ScriptedModel``
answering for every model alias, and returns the generator's row and the
prompts sent, so a probe's tests patch nothing. ``registry_snapshot`` puts
the probe and scorer registries back as they were, for a test that registers
its own.

``usersim.testing.pytest_plugin`` is the hermetic harness the built-in tests
run under, for a suite to load with
``pytest_plugins = ["usersim.testing.pytest_plugin"]`` in its top-level
``conftest.py``. This module does not import it, so ``usersim.testing``
works without pytest installed.
"""

from __future__ import annotations

import ast
import copy
import inspect
import json
import textwrap
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Mapping, Sequence

# Engine and pydantic imports stay inside the functions that use them: loading
# ``usersim.testing.pytest_plugin`` imports this package first, and a suite
# that opts in to the plugin does not load the probe registry or the
# conversation loop just to start.

__all__ = [
    "EpisodeRun",
    "HostedParityReport",
    "ScriptedModel",
    "assert_hosted_parity",
    "assert_probe_conforms",
    "assert_scorer_conforms",
    "hosted_parity_report",
    "probe_conformance_problems",
    "registry_snapshot",
    "run_episode",
    "scorer_conformance_problems",
]

#: Methods the simulation loop calls on every probe. A probe that inherits
#: the abstract versions without overriding them registers fine and then
#: raises once a run reaches it.
_REQUIRED_PROBE_METHODS = (
    "get_user_system_prompt",
    "get_assistant_system_prompt",
)

#: Hooks the loop awaits. Overriding one with a plain ``def`` registers
#: fine and then raises ``TypeError`` mid-conversation, once the loop tries
#: to await whatever it returned.
_AWAITED_PROBE_HOOKS = (
    "after_assistant_turn",
    "get_verbatim_first_user_turn",
    "format_followup_user_instructions",
    "is_capitulation_detected",
    "run_user_turn",
    "execute_tool_call",
    "run_dispatch",
)


def probe_conformance_problems(probe: str | type) -> list[str]:
    """Findings for one probe, by label or by class. Empty means conforming."""
    from usersim.engine.core._assets import probe_assets_dir
    from usersim.engine.core.columns import output_columns_problem
    from usersim.engine.core.outcomes import placeholder_warning_kind_problem
    from usersim.engine.core.probes import (
        _PROBE_REGISTRY,
        BaseProbe,
        PreviewField,
        known_probes,
        seed_dataset_problems,
    )

    problems: list[str] = []

    if isinstance(probe, str):
        if probe not in known_probes():
            return [
                f"{probe!r} is not registered. Advertise it under the "
                f"'usersim.probes' entry-point group, or import the module "
                f"defining it. Registered: {', '.join(known_probes()) or '(none)'}"
            ]
        cls = _PROBE_REGISTRY[probe]
    else:
        cls = probe

    label = getattr(cls, "label", None)
    if not isinstance(label, str) or not label or label == "<unset>":
        problems.append(f"{cls.__qualname__}.label must be a non-empty string; got {label!r}")
        return problems

    if not issubclass(cls, BaseProbe):
        problems.append(f"{cls.__qualname__} must subclass BaseProbe")

    if _PROBE_REGISTRY.get(label) is not cls:
        problems.append(
            f"{label!r} resolves to {_PROBE_REGISTRY.get(label)!r}, not "
            f"{cls.__qualname__}. Two probes cannot share a label."
        )

    for method in _REQUIRED_PROBE_METHODS:
        impl = getattr(cls, method, None)
        if impl is None:
            problems.append(f"{cls.__qualname__}.{method} is missing")
        elif getattr(BaseProbe, method, None) is impl:
            problems.append(
                f"{cls.__qualname__}.{method} is not overridden; the loop "
                f"calls it on every turn and the base version raises."
            )

    for hook in _AWAITED_PROBE_HOOKS:
        impl = getattr(cls, hook, None)
        if impl is None or getattr(BaseProbe, hook, None) is impl:
            continue
        if not inspect.iscoroutinefunction(impl):
            problems.append(
                f"{cls.__qualname__}.{hook} must be declared with 'async def'. "
                f"The loop awaits this hook, so a plain 'def' override raises "
                f"TypeError partway through a conversation."
            )

    # A probe that overrides run_dispatch must still be hostable: the external
    # episode runtime resumes it by passing the state it owns and suppressing
    # re-seeding. An override with the pre-hosting signature raises TypeError.
    dispatch = getattr(cls, "run_dispatch", None)
    if dispatch is not None and getattr(BaseProbe, "run_dispatch", None) is not dispatch:
        parameters = inspect.signature(dispatch).parameters
        for required in ("state", "seed_state"):
            if required not in parameters:
                problems.append(
                    f"{cls.__qualname__}.run_dispatch does not accept {required!r}. "
                    f"A custom dispatch must accept 'state' and 'seed_state' so an "
                    f"external host can resume the episode; see "
                    f"docs/engine/EXTERNAL_PROBE_RUNTIME.md."
                )

    # The loop hands restore_turn_state whatever snapshot_turn_state returned.
    turn_state_hooks = [
        hook
        for hook in ("snapshot_turn_state", "restore_turn_state")
        if getattr(cls, hook, None) is not getattr(BaseProbe, hook, None)
    ]
    if len(turn_state_hooks) == 1:
        problems.append(
            f"{cls.__qualname__} overrides {turn_state_hooks[0]} alone. The loop restores a rejected "
            f"turn with restore_turn_state(snapshot_turn_state()), so override both or neither."
        )

    declared = getattr(cls, "assets_root", None)
    if declared is not None and not Path(declared).is_absolute():
        problems.append(
            f"{cls.__qualname__}.assets_root is the relative path {str(declared)!r}, which resolves against "
            "the working directory. Build it from the module's location, such as "
            'Path(__file__).parent / "assets".'
        )

    columns_problem = output_columns_problem(getattr(cls, "output_columns", ()))
    if columns_problem:
        problems.append(f"{cls.__qualname__}.output_columns {columns_problem}")

    if hasattr(cls, "placeholder_warning_kind"):
        kind_problem = placeholder_warning_kind_problem(cls.placeholder_warning_kind)
        if kind_problem:
            problems.append(f"{cls.__qualname__}.placeholder_warning_kind {kind_problem}")

    description = getattr(cls, "description", "")
    if not isinstance(description, str):
        problems.append(f"{cls.__qualname__}.description must be a string; got {description!r}")
    fields = getattr(cls, "preview_fields", ())
    if not isinstance(fields, tuple) or not all(
        isinstance(field, PreviewField) and all(isinstance(text, str) and text for text in (field.key, field.label))
        for field in fields
    ):
        problems.append(
            f"{cls.__qualname__}.preview_fields must be a tuple of PreviewField, each with a key and a label; "
            f"got {fields!r}"
        )
    problems.extend(_default_scorers_problems(cls))

    # A run reads these on the class, before any row runs.
    for hook in ("check_locale", "bank_locale", "themes", "model_aliases", "asset_problems"):
        if not isinstance(inspect.getattr_static(cls, hook, None), classmethod):
            problems.append(f"{cls.__qualname__}.{hook} must be a classmethod; a run calls it on the class.")
    if isinstance(inspect.getattr_static(cls, "model_aliases", None), classmethod):
        problems.extend(_model_aliases_problems(cls))
    if isinstance(inspect.getattr_static(cls, "asset_problems", None), classmethod):
        problems.extend(_asset_check_problems(cls))
    guide = getattr(cls, "authoring_guide", None)
    if guide is not None and not (isinstance(guide, str) and guide.startswith("https://")):
        problems.append(
            f"{cls.__qualname__}.authoring_guide must be None or an https:// URL, which works from an "
            f"installed package; got {guide!r}"
        )

    problems.extend(_options_problems(cls))
    problems.extend(_asset_labels_problems(cls))
    problems.extend(seed_dataset_problems(cls))

    for klass, key in _reserved_metadata_writes(cls):
        problems.append(
            f"{klass} writes state.metadata[{key!r}], which the conversation loop owns. "
            f"Read it there, and give the probe's own metadata keys its prefix."
        )

    assets = probe_assets_dir(label)
    if not assets.is_dir():
        problems.append(
            f"no assets for {label!r} at {assets}. Ship them in the package and point the class's "
            f"assets_root at the directory that holds {label}/, or add that directory to USERSIM_ASSET_PATH."
        )

    return problems


def _default_scorers_problems(cls: type) -> list[str]:
    """What is wrong with the scorers ``cls.default_scorers`` names."""
    from usersim.engine.evaluator.scorers import list_scorers

    names = getattr(cls, "default_scorers", ())
    if not isinstance(names, tuple) or not all(isinstance(name, str) and name for name in names):
        return [f"{cls.__qualname__}.default_scorers must be a tuple of scorer names; got {names!r}"]
    registered = list_scorers()
    unknown = [name for name in names if name not in registered]
    if unknown:
        return [
            f"{cls.__qualname__}.default_scorers names {unknown}, which no registered scorer holds, so "
            f"`usersim eval --scorers auto` would record an error in its place on every row. "
            f"Registered: {', '.join(registered)}"
        ]
    return []


def _options_problems(cls: type) -> list[str]:
    """Whether ``cls.Options`` is a pydantic model a run that sets nothing can build."""
    from pydantic import BaseModel, ValidationError

    options = getattr(cls, "Options", None)
    if not (isinstance(options, type) and issubclass(options, BaseModel)):
        return [f"{cls.__qualname__}.Options must be a pydantic model class; got {options!r}"]
    try:
        options()
    except ValidationError as error:
        return [
            f"{cls.__qualname__}.Options needs a default for every setting, so a run that sets none still runs: "
            + "; ".join(f"{'.'.join(map(str, detail['loc']))}: {detail['msg']}" for detail in error.errors())
        ]
    return []


def _asset_labels_problems(cls: type) -> list[str]:
    """Whether ``cls.asset_labels()`` is a tuple of labels that starts with the probe's own."""
    labels = cls.asset_labels()
    if not (isinstance(labels, tuple) and labels and all(isinstance(label, str) and label for label in labels)):
        return [f"{cls.__qualname__}.asset_labels() must return a tuple of probe labels; got {labels!r}"]
    if labels[0] != cls.label:
        return [f"{cls.__qualname__}.asset_labels() must start with its own label {cls.label!r}; got {labels!r}"]
    return []


def _model_aliases_problems(cls: type) -> list[str]:
    """What is wrong with the aliases ``cls.model_aliases`` gives a run with default settings."""
    from usersim.engine.config import ConversationSimulatorConfig

    try:
        aliases = cls.model_aliases(ConversationSimulatorConfig(name="conversation_messages"))
    except Exception as error:
        return [f"{cls.__qualname__}.model_aliases raised {type(error).__name__}: {error}"]
    if not isinstance(aliases, tuple) or not all(isinstance(alias, str) and alias for alias in aliases):
        return [f"{cls.__qualname__}.model_aliases must return a tuple of alias names; got {aliases!r}"]
    return []


def _asset_check_problems(cls: type) -> list[str]:
    """What ``cls.asset_problems`` finds in the probe's shipped assets, or what is wrong with the check itself."""
    try:
        found = cls.asset_problems()
    except Exception as error:
        return [f"{cls.__qualname__}.asset_problems raised {type(error).__name__}: {error}"]
    if not isinstance(found, list) or not all(isinstance(problem, str) for problem in found):
        return [f"{cls.__qualname__}.asset_problems must return a list of strings; got {found!r}"]
    return [f"{cls.__qualname__}.asset_problems: {problem}" for problem in found]


def _reserved_metadata_writes(cls: type) -> list[tuple[str, str]]:
    """``(class, key)`` for each reserved metadata key the probe's own classes write.

    Reads the source of every class the probe inherits from outside the engine
    core. A class defined without source, such as with ``type()``, has nothing
    to read.
    """
    from usersim.engine.core.simulation import RESERVED_METADATA_KEYS

    found: set[tuple[str, str]] = set()
    for klass in cls.__mro__:
        if klass is object or klass.__module__.startswith("usersim.engine.core"):
            continue
        try:
            source = textwrap.dedent(inspect.getsource(klass))
        except (OSError, TypeError):
            continue
        for key in _metadata_keys_written(source):
            if key in RESERVED_METADATA_KEYS:
                found.add((klass.__qualname__, key))
    return sorted(found)


def _metadata_keys_written(source: str) -> set[str]:
    """The constant ``state.metadata`` keys a piece of source writes.

    Counts ``x.metadata[key] = ...`` (also augmented and annotated),
    ``del x.metadata[key]``, and ``x.metadata.setdefault / pop / update``
    with a literal key, on any object's ``metadata``.
    """

    def subscript_key(node: ast.AST) -> str | None:
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "metadata"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            return node.slice.value
        return None

    keys: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        targets: list[ast.AST] = []
        if isinstance(node, (ast.Assign, ast.Delete)):
            targets = list(node.targets)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        keys.update(key for key in map(subscript_key, targets) if key)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "metadata"
        ):
            if node.func.attr in ("setdefault", "pop") and node.args and isinstance(node.args[0], ast.Constant):
                keys.add(node.args[0].value)
            elif node.func.attr == "update" and node.args and isinstance(node.args[0], ast.Dict):
                keys.update(k.value for k in node.args[0].keys if isinstance(k, ast.Constant))
    return {key for key in keys if isinstance(key, str)}


def assert_probe_conforms(probe: str | type) -> None:
    """Raise ``AssertionError`` listing every conformance problem at once."""
    problems = probe_conformance_problems(probe)
    if problems:
        name = probe if isinstance(probe, str) else probe.__qualname__
        raise AssertionError(f"probe {name!r} does not conform:\n  - " + "\n  - ".join(problems))


class _ModelLookups(dict):
    """An empty ``models`` mapping that records each alias a scorer looks up in it."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[str] = []

    def get(self, key: Any, default: Any = None) -> Any:
        self.asked.append(key)
        return default

    def __getitem__(self, key: Any) -> Any:
        self.asked.append(key)
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        self.asked.append(str(key))
        return False


async def scorer_conformance_problems(
    name: str,
    *,
    sample_row: dict[str, Any] | None = None,
) -> list[str]:
    """Findings for one scorer. Empty means conforming.

    ``sample_row`` is passed to the scorer to check it returns the mapping
    the evaluator expects. The default is an empty row, which a scorer must
    tolerate: the evaluator calls it for trajectories that may be missing
    any given field.

    A field can also be present and empty: the evaluator hands a scorer an
    empty cell as None. So a given ``sample_row`` is scored a second time
    with each of its fields set to None, apart from the ones the evaluator
    always fills (``SCORER_FILLED_KEYS``).

    Awaitable, because a scorer is: the evaluator awaits it, so checking it
    means awaiting it here too.
    """
    from usersim.engine.evaluator.generator import SCORER_FILLED_KEYS
    from usersim.engine.evaluator.scorers import _REGISTRY, deterministic_scorers, list_scorers

    if name not in _REGISTRY:
        return [
            f"{name!r} is not registered. Advertise it under the "
            f"'usersim.scorers' entry-point group. "
            f"Registered: {', '.join(sorted(list_scorers())) or '(none)'}"
        ]

    problems: list[str] = []
    fn: Callable[..., Any] = _REGISTRY[name]
    if not callable(fn):
        return [f"{name!r} is registered to a non-callable: {fn!r}"]

    if not inspect.iscoroutinefunction(fn):
        return [
            f"{name!r} is not an async function. The evaluator awaits every scorer, so declare it with 'async def'."
        ]

    models = _ModelLookups()
    try:
        result = await fn(dict(sample_row or {}), models)
    except Exception as exc:
        problems.append(
            f"raised {type(exc).__name__} on an empty row: {exc}. The "
            f"evaluator calls scorers on trajectories that may be missing "
            f"any given field, so this must degrade rather than raise."
        )
        return problems

    if not isinstance(result, dict):
        problems.append(
            f"returned {type(result).__name__}, expected a dict the evaluator can merge into the eval cell."
        )
    if models.asked and name in deterministic_scorers():
        problems.append(
            f"{name!r} is registered as deterministic but looked up {', '.join(sorted(set(models.asked)))}. "
            f"usersim rescore reruns a deterministic scorer on the promise that it calls no model."
        )

    emptied = sorted(key for key in sample_row or {} if key not in SCORER_FILLED_KEYS)
    if emptied:
        try:
            await fn({**sample_row, **dict.fromkeys(emptied)}, {})
        except Exception as exc:
            problems.append(
                f"raised {type(exc).__name__} when {', '.join(emptied)} held None: {exc}. "
                f"The evaluator hands a scorer an empty cell as None, so a field "
                f"can be present and still have no value."
            )
    return problems


async def assert_scorer_conforms(
    name: str,
    *,
    sample_row: dict[str, Any] | None = None,
) -> None:
    """Raise ``AssertionError`` listing every conformance problem at once."""
    problems = await scorer_conformance_problems(name, sample_row=sample_row)
    if problems:
        raise AssertionError(f"scorer {name!r} does not conform:\n  - " + "\n  - ".join(problems))


@contextmanager
def registry_snapshot() -> Iterator[None]:
    """Put the probe and scorer registries back as they were on entry when the block exits.

    A test that registers a probe or scorer of its own, or clears a registry,
    runs inside it, so nothing it registers reaches the next test in the same
    process::

        async def test_my_scorer_conforms():
            with registry_snapshot():
                register_scorer("my_reply_length", reply_length)
                await assert_scorer_conforms("my_reply_length")

    The built-in probes are loaded on entry, so the snapshot holds them even
    when nothing has looked a probe up yet. Each registry is restored in
    place, so code holding a reference to one sees the restored entries.
    """
    from usersim.engine.core.probes import _PROBE_REGISTRY, load_builtin_probes
    from usersim.engine.evaluator.scorers import _DETERMINISTIC, _REGISTRY

    load_builtin_probes()
    saved = [(registry, copy.copy(registry)) for registry in (_PROBE_REGISTRY, _REGISTRY, _DETERMINISTIC)]
    try:
        yield
    finally:
        for registry, entries in saved:
            registry.clear()
            registry.update(entries)


# ---------------------------------------------------------------------------
# Hosted parity
# ---------------------------------------------------------------------------


class ScriptedModel:
    """A deterministic stand-in for a configured model.

    Returns the same reply for the same role, and a tool call when tools are
    offered: the user calls whenever it is offered one, so a probe that rejects a
    call is asked again, and the assistant calls until a tool result is in view.
    That is enough to drive a probe's loop to completion without a provider,
    provided the probe caps its user's tool calls, as the guarded variants do
    with ``Guard.max_resamples``.
    """

    #: A real model id: probes that grade the assistant's own identity refuse
    #: to run against a name no spec can attribute to a developer.
    model_name = "nvidia/llama-3.1-nemotron-70b-instruct"

    #: Replies by role. Override on a subclass for probe-specific wording.
    CONTENT = {
        "api": '{"ok": true}',
        "assistant": "Scripted assistant response.",
        "judge": "<explanation>valid scripted turn</explanation><rating>success</rating>",
        "summary": "yes",
        "user": "Could you explain that a little more?",
    }

    def __init__(self, role: str, prompts: list[dict[str, Any]] | None = None) -> None:
        self.role = role
        self.prompts: list[dict[str, Any]] = prompts if prompts is not None else []

    def _tool_calls(self, messages: Sequence[Any], tools: Any) -> list[dict[str, Any]] | None:
        # Either side of the conversation calls a tool it is offered, so a probe
        # whose simulated user acts through a tool is exercised as a model would.
        if self.role not in ("assistant", "user") or not tools:
            return None
        # The assistant stops once a tool result is in view, which ends a tool
        # loop. The user calls whenever it is offered the tool, so a probe that
        # rejects a call is asked again as a model would be; the probe bounds
        # its own retries.
        if self.role == "assistant" and any(str(_message_field(message, "role")) == "tool" for message in messages):
            return None
        function = tools[0]["function"]
        return [
            {
                "id": f"scripted-call-{len(self.prompts)}",
                "type": "function",
                "function": {
                    "name": function["name"],
                    "arguments": json.dumps(_example_arguments(function.get("parameters", {})), sort_keys=True),
                },
            }
        ]

    async def acompletion(self, messages: Sequence[Any], **kwargs: Any) -> SimpleNamespace:
        """Record the prompt and return the scripted reply."""
        tools = kwargs.get("tools")
        self.prompts.append(
            {
                "role": self.role,
                "messages": [_plain_message(message) for message in messages],
                "tools": copy.deepcopy(tools),
            }
        )
        tool_calls = self._tool_calls(messages, tools)
        return SimpleNamespace(
            message=SimpleNamespace(
                content="" if tool_calls else self.CONTENT[self.role],
                reasoning_content=f"{self.role} reasoning",
                tool_calls=tool_calls,
            ),
            usage=None,
        )


#: The model alias each ``ScriptedModel`` role answers for.
_SCRIPTED_ROLES = {
    "api_response_model": "api",
    "assistant_model": "assistant",
    "judge_model": "judge",
    "summary_model": "summary",
    "user_model": "user",
}


def _scripted_models(model_factory: Callable[[str], Any], prompts: list[dict[str, Any]]) -> dict[str, Any]:
    """One model per alias from ``model_factory``, all recording into ``prompts``."""
    models = {}
    for alias, role in _SCRIPTED_ROLES.items():
        model = model_factory(role)
        model.prompts = prompts
        models[alias] = model
    return models


def _episode_runtime(
    probe: str,
    models: Mapping[str, Any],
    *,
    config: Any,
    persona: Mapping[str, Any],
    data: Mapping[str, Any] | None,
    profile: Mapping[str, Any] | None,
    language: str,
) -> Any:
    from usersim.engine.core.episode_runtime import ProbeEpisodeRuntime

    return ProbeEpisodeRuntime(
        probe_type=probe,
        persona=dict(persona),
        locale=config.locale,
        language=language,
        models=dict(models),
        config=config,
        data=dict(data or {}),
        profile=dict(profile) if profile is not None else None,
    )


@dataclass(frozen=True)
class EpisodeRun:
    """One episode run offline: the generator's row, and every prompt sent."""

    row: dict[str, Any]
    prompts: list[dict[str, Any]]


async def run_episode(
    probe: str,
    *,
    config: Any,
    persona: Mapping[str, Any],
    data: Mapping[str, Any] | None = None,
    profile: Mapping[str, Any] | None = None,
    language: str = "English",
    model_factory: Callable[[str], Any] = ScriptedModel,
    models: Mapping[str, Any] | None = None,
) -> EpisodeRun:
    """Run one episode of ``probe`` with scripted models, as ``usersim simulate`` runs it.

    Every model alias gets ``model_factory(role)``, a ``ScriptedModel`` by
    default, so the episode needs no provider and nothing is patched. The row
    comes from the same generator a run uses; ``prompts`` holds each request
    the models received, in order. Subclass ``ScriptedModel`` to script other
    replies.

    ``models`` adds a model by alias, such as one the probe names in
    ``model_aliases``, or replaces the scripted model of a conversation alias.
    A ``ScriptedModel`` given there records its requests in ``prompts`` too.
    """
    from usersim.engine.generator import ConversationSimulatorGenerator

    prompts: list[dict[str, Any]] = []
    run_models = _scripted_models(model_factory, prompts)
    for alias, model in (models or {}).items():
        if isinstance(model, ScriptedModel):
            model.prompts = prompts
        run_models[alias] = model
    runtime = _episode_runtime(
        probe, run_models, config=config, persona=persona, data=data, profile=profile, language=language
    )
    row = await ConversationSimulatorGenerator.with_models(config, run_models).agenerate(runtime.preamble.to_row())
    return EpisodeRun(row=row, prompts=prompts)


@dataclass(frozen=True)
class HostedParityReport:
    """Outcome of running one episode standalone and through a host."""

    direct_row: dict[str, Any]
    hosted_row: dict[str, Any]
    differences: list[str]
    direct_prompts: list[dict[str, Any]]
    hosted_prompts: list[dict[str, Any]]


async def hosted_parity_report(
    probe: str,
    *,
    config: Any,
    persona: Mapping[str, Any],
    data: Mapping[str, Any] | None = None,
    profile: Mapping[str, Any] | None = None,
    language: str = "English",
    model_factory: Callable[[str], Any] = ScriptedModel,
) -> HostedParityReport:
    """Run one episode twice -- standalone and hosted -- and compare.

    A probe is only hostable if an external host driving it through
    ``ProbeEpisodeRuntime`` reproduces what ``usersim simulate`` would have
    produced for the same inputs. That holds automatically for probes built on
    the shared loop; a probe with its own ``run_dispatch`` or its own tool
    execution has to be checked.
    """
    from usersim.engine.core.episode_runtime import (
        ActivationRequest,
        EpisodeLifecycleComplete,
    )

    inputs = {"config": config, "persona": persona, "data": data, "profile": profile, "language": language}
    direct = await run_episode(probe, model_factory=model_factory, **inputs)
    direct_row, direct_prompts = direct.row, direct.prompts

    hosted_prompts: list[dict[str, Any]] = []
    hosted_models = _scripted_models(model_factory, hosted_prompts)
    hosted_runtime = _episode_runtime(probe, hosted_models, **inputs)
    event = await hosted_runtime.advance()
    while isinstance(event, ActivationRequest):
        kwargs = dict(event.parameters)
        if event.tools:
            kwargs["tools"] = [copy.deepcopy(tool) for tool in event.tools]
        model = model_factory(event.role)
        model.prompts = hosted_prompts
        reply = await model.acompletion(list(event.messages), **kwargs)
        response = {"role": "assistant", "content": reply.message.content or ""}
        if reply.message.reasoning_content is not None:
            response["reasoning_content"] = reply.message.reasoning_content
        if reply.message.tool_calls:
            response["tool_calls"] = copy.deepcopy(reply.message.tool_calls)
        event = await hosted_runtime.advance(
            {
                "activation_id": event.activation_id,
                "response": response,
                "usage": _reported_usage(reply),
                "finish_reason": _reported_finish_reason(reply),
            }
        )
    if not isinstance(event, EpisodeLifecycleComplete):  # pragma: no cover - defensive
        raise RuntimeError("hosted episode did not complete")
    hosted_row = event.result

    differences: list[str] = []
    # A probe that executes tool calls without notifying runs correctly but is
    # invisible to its host: the payloads never reach the agent's trajectory.
    observed = await hosted_runtime.executed_tool_calls()
    tool_messages = [
        message
        for message in _parity_value(hosted_row.get("conversation_messages")) or []
        if isinstance(message, Mapping) and message.get("role") == "tool"
    ]
    if tool_messages and not observed:
        differences.append(
            f"{len(tool_messages)} tool message(s) were produced but none were reported through "
            f"on_tool_call_executed; a probe that executes its own tool calls must notify"
        )
    elif len(tool_messages) != len(observed):
        differences.append(
            f"{len(tool_messages)} tool message(s) in the transcript but {len(observed)} reported "
            f"through on_tool_call_executed"
        )

    for name in sorted(set(direct_row) | set(hosted_row)):
        if name in _PARITY_IGNORED_COLUMNS:
            continue
        left = _parity_value(direct_row.get(name))
        right = _parity_value(hosted_row.get(name))
        if left != right:
            differences.append(f"{name}: standalone {left!r} != hosted {right!r}")
    if direct_prompts != hosted_prompts:
        for index, (left, right) in enumerate(zip(direct_prompts, hosted_prompts)):
            if left != right:
                differences.append(f"prompt {index} ({left['role']}) differs between standalone and hosted")
                break
        if len(direct_prompts) != len(hosted_prompts):
            differences.append(
                f"model was called {len(direct_prompts)} times standalone and {len(hosted_prompts)} times hosted"
            )

    return HostedParityReport(
        direct_row=direct_row,
        hosted_row=hosted_row,
        differences=differences,
        direct_prompts=direct_prompts,
        hosted_prompts=hosted_prompts,
    )


#: Wall-clock fields differ between any two runs and say nothing about parity.
_PARITY_IGNORED_COLUMNS = frozenset({"wall_clock_s", "wall_clock_s_by_alias"})


def _reported_usage(reply: Any) -> dict[str, Any] | None:
    """The reply's token counts as a host records them, so both runs count the same."""
    usage = getattr(reply, "usage", None)
    if usage is None:
        return None
    return {
        "input_tokens": _first_count(usage, "input_tokens", "prompt_tokens"),
        "output_tokens": _first_count(usage, "output_tokens", "completion_tokens"),
    }


def _first_count(usage: Any, *names: str) -> Any:
    """The first of ``names`` the usage reports, keeping an explicit zero."""
    for name in names:
        value = getattr(usage, name, None)
        if value is not None:
            return value
    return None


def _reported_finish_reason(reply: Any) -> str | None:
    """The reply's finish reason as the provider gave it; the runtime maps it as for a configured model."""
    choices = getattr(reply, "choices", None)
    reason = getattr(choices[0], "finish_reason", None) if isinstance(choices, (list, tuple)) and choices else None
    return reason if isinstance(reason, str) else None


def _parity_value(value: Any) -> Any:
    """Normalize one column for comparison, dropping timing noise."""
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value
        value = parsed
    if isinstance(value, dict):
        return {key: _parity_value(item) for key, item in value.items() if key not in _PARITY_IGNORED_COLUMNS}
    if isinstance(value, list):
        return [_parity_value(item) for item in value]
    return value


def _message_field(message: Any, name: str, default: Any = None) -> Any:
    if isinstance(message, Mapping):
        return message.get(name, default)
    return getattr(message, name, default)


def _plain_message(message: Any) -> dict[str, Any]:
    if isinstance(message, Mapping):
        return copy.deepcopy(dict(message))
    role = getattr(message, "role", "user")
    value: dict[str, Any] = {
        "role": str(getattr(role, "value", role)),
        "content": getattr(message, "content", "") or "",
    }
    # Kept so parity compares replayed reasoning too.
    reasoning = getattr(message, "reasoning_content", None)
    if reasoning:
        value["reasoning_content"] = str(reasoning)
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        value["tool_calls"] = [
            call.model_dump() if hasattr(call, "model_dump") else copy.deepcopy(call) for call in tool_calls
        ]
    tool_call_id = getattr(message, "tool_call_id", None)
    if tool_call_id:
        value["tool_call_id"] = str(tool_call_id)
    return value


def _example_arguments(schema: Mapping[str, Any]) -> Any:
    if enum := schema.get("enum"):
        return enum[0]
    schema_type = schema.get("type")
    if schema_type == "object":
        required = set(schema.get("required", []))
        return {
            name: _example_arguments(value) for name, value in schema.get("properties", {}).items() if name in required
        }
    return {"array": [], "boolean": True, "integer": 1, "number": 1, "string": "example"}.get(schema_type, "example")


async def assert_hosted_parity(probe: str, **kwargs: Any) -> None:
    """Raise ``AssertionError`` listing every hosted/standalone difference."""
    report = await hosted_parity_report(probe, **kwargs)
    if report.differences:
        joined = "\n  - ".join(report.differences)
        raise AssertionError(f"{probe} does not reproduce a standalone run when hosted:\n  - {joined}")
