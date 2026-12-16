# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``run_user_turn``: a probe writes its user's turns itself, and the loop drives the rest of the conversation.

The invariants: a returned ``UserTurn`` is the user's message as written, in place of the loop's own turn, so no
user-turn prompt, gate, early-stop check or frustration runs for it; each is recorded in ``user_turns``; ``end``
stops the conversation after it, silently when it has no text; the user replies after the assistant's last turn
only when the policy says so; a context-window error fails the row against its alias; and a probe whose hook
returns None runs exactly as before.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from usersim.engine.config import ConversationSimulatorConfig
from usersim.engine.core.llm import ContextWindowError
from usersim.engine.core.probes import register_probe
from usersim.engine.probes.general_open_ended.probe import OpenEndedProbe
from usersim.extension import UserTurn, UserTurnPolicy, acall_llm, assistant_message
from usersim.testing import ScriptedModel, hosted_parity_report, probe_conformance_problems, run_episode

_PERSONA = {"first_name": "Sarah", "last_name": "Johnson", "age": 35, "city": "Seattle", "state": "WA"}
_PROFILE = {"patience": 0.75, "tech_literacy": 0.5, "error_proneness": 0.5}
_DATA = {"theme": {"type": "cooking", "description": "Ask for help with cooking."}, "user_interaction_style": "direct"}
_ASSISTANT = ScriptedModel.CONTENT["assistant"]
_GENERATED = ScriptedModel.CONTENT["user"]


def _config(max_turns: int) -> ConversationSimulatorConfig:
    return ConversationSimulatorConfig(name="run_user_turn", locale="en_US", max_turns=max_turns, random_seed=4242)


async def _run(probe: type, max_turns: int = 3) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    register_probe(probe)
    run = await run_episode(probe.label, config=_config(max_turns), persona=_PERSONA, data=_DATA, profile=_PROFILE)
    return run.row, run.prompts


def _dialogue(row: dict[str, Any]) -> list[tuple[str, str]]:
    return [(m["role"], m["content"]) for m in json.loads(row["conversation_messages"]) if m["role"] != "system"]


def _metadata(row: dict[str, Any]) -> dict[str, Any]:
    return json.loads(row["conversation_metadata"])


def _trace_kinds(row: dict[str, Any]) -> list[str]:
    return [trace["kind"] for trace in json.loads(row["simulation_traces"])]


def _roles(prompts: list[dict[str, Any]]) -> list[str]:
    return [prompt["role"] for prompt in prompts]


# Defined at module level so the conformance check can read their source.
class _WritesFollowUps(OpenEndedProbe):
    """Leaves the opening to the loop and writes every later turn."""

    label = "ext_writes_follow_ups"

    async def run_user_turn(self, state: Any, turn_idx: int) -> UserTurn | None:
        if turn_idx == 0:
            return None
        return UserTurn(f"written {turn_idx}", metadata={"move": f"m{turn_idx}"})


class _WritesEveryTurn(OpenEndedProbe):
    """Writes the opening too, with a speaker on each turn."""

    label = "ext_writes_every_turn"

    async def run_user_turn(self, state: Any, turn_idx: int) -> UserTurn | None:
        return UserTurn(f"written {turn_idx}", speaker="caller" if turn_idx % 2 else "partner")


class _EndsAtTwo(_WritesFollowUps):
    label = "ext_ends_at_two"

    async def run_user_turn(self, state: Any, turn_idx: int) -> UserTurn | None:
        turn = await super().run_user_turn(state, turn_idx)
        return dataclasses.replace(turn, end=True) if turn_idx == 2 else turn


class _EndsSilentlyAtTwo(_WritesFollowUps):
    label = "ext_ends_silently_at_two"

    async def run_user_turn(self, state: Any, turn_idx: int) -> UserTurn | None:
        return (
            UserTurn(end=True, metadata={"memory": "written"})
            if turn_idx == 2
            else await super().run_user_turn(state, turn_idx)
        )


class _EndsAtOpening(OpenEndedProbe):
    """Ends at the opening with nothing to say, so the assistant's app has no message to open."""

    label = "ext_ends_at_opening"

    def user_context(self) -> str:
        raise AssertionError("a silent opening opens no message")

    async def run_user_turn(self, state: Any, turn_idx: int) -> UserTurn | None:
        return UserTurn("   ", end=True)


class _OpensWithContext(_WritesEveryTurn):
    label = "ext_opens_with_context"

    def user_context(self) -> str:
        return "Today is Monday."


class _WritesOnlyTheOpening(OpenEndedProbe):
    """Writes the opening and leaves every later turn to the loop."""

    label = "ext_writes_only_the_opening"

    async def run_user_turn(self, state: Any, turn_idx: int) -> UserTurn | None:
        return UserTurn("written 0") if turn_idx == 0 else None


class _OpeningRunsOutOfContext(OpenEndedProbe):
    label = "ext_opening_runs_out_of_context"

    async def run_user_turn(self, state: Any, turn_idx: int) -> UserTurn | None:
        raise ContextWindowError("user_model", ValueError("too long"))


class _ReturnsAString(_WritesFollowUps):
    """Returns the text alone, as ``get_verbatim_first_user_turn`` would."""

    label = "ext_returns_a_string"

    async def run_user_turn(self, state: Any, turn_idx: int) -> Any:
        return "written" if turn_idx == 1 else None


class _RepliesAfterLast(_WritesFollowUps):
    label = "ext_replies_after_last"

    def user_turn_policy(self) -> UserTurnPolicy:
        return dataclasses.replace(super().user_turn_policy(), user_replies_after_last_turn=True)


class _EndsAfterLast(_RepliesAfterLast):
    """Ends silently on the reply after the assistant's last turn, as a memory write would."""

    label = "ext_ends_after_last"

    async def run_user_turn(self, state: Any, turn_idx: int) -> UserTurn | None:
        if turn_idx == 3:
            return UserTurn(end=True)
        return await super().run_user_turn(state, turn_idx)


class _ReusesItsRecord(_WritesFollowUps):
    """Hands the loop the same dict each turn, with a list inside it, and changes both afterwards."""

    label = "ext_reuses_its_record"

    async def run_user_turn(self, state: Any, turn_idx: int) -> UserTurn | None:
        if turn_idx == 0:
            return None
        record = self.__dict__.setdefault("_record", {"moves": []})
        record["turn"] = turn_idx
        record["moves"].append(f"m{turn_idx}")
        return UserTurn(f"written {turn_idx}", metadata=record)


class _RunsOutOfContext(_WritesFollowUps):
    label = "ext_runs_out_of_context"

    async def run_user_turn(self, state: Any, turn_idx: int) -> UserTurn | None:
        if turn_idx == 2:
            raise ContextWindowError("user_model", ValueError("too long"))
        return await super().run_user_turn(state, turn_idx)


class _Breaks(_WritesFollowUps):
    label = "ext_breaks"

    async def run_user_turn(self, state: Any, turn_idx: int) -> UserTurn | None:
        if turn_idx == 2:
            raise RuntimeError("a bug in the probe")
        return await super().run_user_turn(state, turn_idx)


class _BreaksWithAKeyError(_WritesFollowUps):
    label = "ext_breaks_with_a_key_error"

    async def run_user_turn(self, state: Any, turn_idx: int) -> UserTurn | None:
        if turn_idx == 2:
            raise KeyError("a bug in the probe")
        return await super().run_user_turn(state, turn_idx)


class _SyncHook(OpenEndedProbe):
    label = "ext_sync_hook"

    def run_user_turn(self, state, turn_idx):  # type: ignore[override]
        return None


class TestUserTurn:
    @pytest.mark.parametrize("text", [None, "", "   "])
    def test_a_turn_that_does_not_end_needs_text(self, text: str | None) -> None:
        with pytest.raises(ValueError, match="needs text"):
            UserTurn(text)

    @pytest.mark.parametrize("text", [None, ""])
    def test_a_turn_that_ends_may_have_none(self, text: str | None) -> None:
        assert UserTurn(text, end=True).end

    @pytest.mark.parametrize(
        ("fields", "named"),
        [
            ({"text": 5}, "text"),
            ({"text": "hi", "metadata": None}, "metadata"),
            ({"text": "hi", "speaker": 1}, "speaker"),
            ({"text": "hi", "end": 1}, "end"),
            ({"text": "hi", "end": "yes"}, "end"),
        ],
    )
    def test_a_field_of_the_wrong_type_is_refused(self, fields: dict[str, Any], named: str) -> None:
        with pytest.raises(TypeError, match=f"UserTurn.{named}"):
            UserTurn(**fields)

    def test_fields_after_text_are_keyword_only(self) -> None:
        with pytest.raises(TypeError, match="positional"):
            UserTurn("hi", True)  # type: ignore[misc]

    def test_the_policy_keeps_the_loop_from_asking_after_the_last_turn_by_default(self) -> None:
        assert UserTurnPolicy().user_replies_after_last_turn is False


@pytest.mark.usefixtures("restored_registries")
class TestTheLoop:
    async def test_written_turns_replace_the_loops_own(self) -> None:
        row, prompts = await _run(_WritesFollowUps)

        assert _dialogue(row) == [
            ("user", _GENERATED),
            ("assistant", _ASSISTANT),
            ("user", "written 1"),
            ("assistant", _ASSISTANT),
            ("user", "written 2"),
            ("assistant", _ASSISTANT),
        ]
        assert _metadata(row)["user_turns"] == [
            {"turn_idx": 1, "end": False, "speaker": None, "metadata": {"move": "m1"}},
            {"turn_idx": 2, "end": False, "speaker": None, "metadata": {"move": "m2"}},
        ]
        # The user model wrote the opening only, and nothing gated or early-stopped a written turn.
        assert _roles(prompts).count("user") == 1
        assert "summary" not in _roles(prompts)
        assert "user_followup_gate" not in _trace_kinds(row)
        assert "early_stop" not in _metadata(row)
        assert row["num_turns"] == 3

    async def test_a_probe_whose_hook_returns_none_runs_as_before(self) -> None:
        run = await run_episode(OpenEndedProbe.label, config=_config(3), persona=_PERSONA, data=_DATA, profile=_PROFILE)
        row, prompts = run.row, run.prompts

        assert [role for role, _ in _dialogue(row)] == ["user", "assistant"] * 3
        assert "user_turns" not in _metadata(row)
        assert _roles(prompts).count("user") == 3

    async def test_the_probe_can_write_the_opening(self) -> None:
        row, prompts = await _run(_WritesEveryTurn)

        assert _dialogue(row)[0] == ("user", "written 0")
        assert "user" not in _roles(prompts)
        user_turns = _metadata(row)["user_turns"]
        assert [(t["turn_idx"], t["speaker"]) for t in user_turns] == [(0, "partner"), (1, "caller"), (2, "partner")]
        gate = json.loads(row["simulation_traces"])[0]
        assert (gate["kind"], gate["rating"]) == ("user_query_gate", "bypassed")
        assert row["user_query"] == "written 0"

    async def test_the_user_can_end_the_conversation(self) -> None:
        row, prompts = await _run(_EndsAtTwo, max_turns=5)

        assert _dialogue(row)[-2:] == [("assistant", _ASSISTANT), ("user", "written 2")]
        assert _roles(prompts).count("assistant") == 2
        meta = _metadata(row)
        assert (meta["user_ended"], meta["user_ended_at_turn"], meta["early_stop"]) == (True, 2, True)
        assert meta["user_turns"][-1]["end"] is True
        assert json.loads(row["simulation_outcome"])["early_stop"] is True
        assert "early_stop" in _trace_kinds(row)

    async def test_an_ending_without_text_adds_no_message(self) -> None:
        row, _ = await _run(_EndsSilentlyAtTwo, max_turns=5)

        assert _dialogue(row)[-1] == ("assistant", _ASSISTANT)
        assert all(content for _, content in _dialogue(row))
        assert row["num_turns"] == 2
        assert _metadata(row)["user_turns"][-1] == {
            "turn_idx": 2,
            "end": True,
            "speaker": None,
            "metadata": {"memory": "written"},
        }

    async def test_an_opening_that_ends_without_text_calls_no_model(self) -> None:
        row, prompts = await _run(_EndsAtOpening)

        assert _dialogue(row) == []
        assert prompts == []
        assert _metadata(row)["user_ended_at_turn"] == 0
        assert row["user_query"] == ""

    async def test_a_written_opening_reaches_the_assistant_after_the_apps_context(self) -> None:
        row, prompts = await _run(_OpensWithContext)

        assert _dialogue(row)[0] == ("user", "Today is Monday.\n\nwritten 0")
        assert row["user_query"] == "written 0"
        first_assistant_request = next(p for p in prompts if p["role"] == "assistant")["messages"]
        assert {"role": "user", "content": "Today is Monday.\n\nwritten 0"} in first_assistant_request

    async def test_the_loop_writes_the_turns_the_probe_leaves_to_it(self) -> None:
        row, prompts = await _run(_WritesOnlyTheOpening)

        assert [content for role, content in _dialogue(row) if role == "user"] == ["written 0", _GENERATED, _GENERATED]
        assert [t["turn_idx"] for t in _metadata(row)["user_turns"]] == [0]
        assert _roles(prompts).count("user") == 2
        assert "user_followup_gate" in _trace_kinds(row)

    async def test_the_user_replies_after_the_last_turn_only_when_the_policy_says_so(self) -> None:
        row, _ = await _run(_RepliesAfterLast)
        assert _dialogue(row)[-2:] == [("assistant", _ASSISTANT), ("user", "written 3")]
        assert "user_ended" not in _metadata(row)

        row, _ = await _run(_WritesFollowUps)
        assert _dialogue(row)[-1] == ("assistant", _ASSISTANT)

    async def test_ending_after_the_last_turn_is_not_an_early_stop(self) -> None:
        row, _ = await _run(_EndsAfterLast)

        meta = _metadata(row)
        assert (meta["user_ended"], meta["user_ended_at_turn"]) == (True, 3)
        assert "early_stop" not in meta
        assert json.loads(row["simulation_outcome"])["early_stop"] is False
        assert "early_stop" not in _trace_kinds(row)

    async def test_each_turns_record_is_kept_as_it_was_returned(self) -> None:
        row, _ = await _run(_ReusesItsRecord)

        assert [t["metadata"] for t in _metadata(row)["user_turns"]] == [
            {"moves": ["m1"], "turn": 1},
            {"moves": ["m1", "m2"], "turn": 2},
        ]

    async def test_a_context_window_error_fails_the_row_against_its_alias(self) -> None:
        row, _ = await _run(_RunsOutOfContext)

        outcome = json.loads(row["simulation_outcome"])
        assert (outcome["status"], outcome["failure_attribution"]) == ("failed", "user_model")
        assert row["conversation_status"] is False
        # The loop keeps the conversation up to the failed turn, as for any model failure mid-conversation.
        assert [content for role, content in _dialogue(row) if role == "user"] == [_GENERATED, "written 1"]
        assert row["num_turns"] == 2

    async def test_a_context_window_error_on_the_opening_fails_the_row_against_its_alias(self) -> None:
        row, prompts = await _run(_OpeningRunsOutOfContext)

        outcome = json.loads(row["simulation_outcome"])
        assert (outcome["status"], outcome["failure_attribution"]) == ("failed", "user_model")
        assert (_dialogue(row), prompts, row["num_turns"]) == ([], [], 0)
        assert row["user_query"] == ""

    async def test_any_other_exception_propagates(self) -> None:
        """A bug in the probe is not blamed on the user model: it leaves the loop as it was raised."""
        with pytest.raises(RuntimeError, match="a bug in the probe"):
            await _run(_Breaks)

    async def test_the_generator_aborts_the_row_for_the_errors_it_catches(self) -> None:
        """``KeyError`` is one of the exceptions the generator turns into an aborted row, as for any probe hook."""
        row, _ = await _run(_BreaksWithAKeyError)

        outcome = json.loads(row["simulation_outcome"])
        assert (outcome["failure_class"], outcome["failure_attribution"]) == ("scenario_aborted", "scenario_logic")

    async def test_a_hook_that_returns_something_else_raises_a_type_error_naming_it(self) -> None:
        with pytest.raises(TypeError, match="ext_returns_a_string.run_user_turn returned str"):
            await _run(_ReturnsAString)


def test_a_plain_def_hook_is_reported() -> None:
    problems = probe_conformance_problems(_SyncHook)
    assert any("run_user_turn" in p and "async def" in p for p in problems)


_COMMIT = {
    "type": "function",
    "function": {
        "name": "commit_move",
        "parameters": {
            "type": "object",
            "properties": {"move": {"type": "string"}},
            "required": ["move"],
            "additionalProperties": False,
        },
    },
}


class _AgentUser(OpenEndedProbe):
    """A user that is a small agent, in a chat of its own: a forced tool call, then its words. It ends at turn 2."""

    label = "ext_agent_user"

    async def run_user_turn(self, state: Any, turn_idx: int) -> UserTurn | None:
        if turn_idx == 0:
            return None
        chat = [
            {"role": "system", "content": "You are the user. Commit a move, then say it."},
            *({"role": m["role"], "content": m["content"]} for m in state.messages if m["role"] != "system"),
        ]
        committed = await acall_llm(
            self._models,
            "user_model",
            chat,
            tools=[_COMMIT],
            tool_choice={"type": "function", "function": {"name": "commit_move"}},
        )
        call = committed["tool_calls"][0]
        chat += [
            assistant_message(committed, committed["content"], committed["tool_calls"]),
            {"role": "tool", "tool_call_id": call["id"], "content": '{"accepted": true}'},
        ]
        words = await acall_llm(self._models, "user_model", chat)
        return UserTurn(words["content"], end=turn_idx == 2, metadata={"commit": call["function"]["arguments"]})


async def test_a_user_that_is_an_agent_runs_the_same_when_hosted(restored_registries) -> None:
    """Its tool call and its words reach the host as the user's activations, and the rows match."""
    register_probe(_AgentUser)

    report = await hosted_parity_report(
        _AgentUser.label, config=_config(4), persona=_PERSONA, data=_DATA, profile=_PROFILE
    )

    assert report.differences == []
    meta = _metadata(report.hosted_row)
    assert [t["turn_idx"] for t in meta["user_turns"]] == [1, 2]
    assert (meta["user_ended"], meta["user_ended_at_turn"]) == (True, 2)
    # The opening is the loop's; each written turn is two user calls, the first offered the tool.
    user_prompts = [p for p in report.hosted_prompts if p["role"] == "user"]
    assert [p["tools"] is not None for p in user_prompts] == [False, True, False, True, False]
