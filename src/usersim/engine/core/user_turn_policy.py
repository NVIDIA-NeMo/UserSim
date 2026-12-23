# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How the conversation loop treats a probe's simulated user turns and the model's history.

A probe returns a :class:`UserTurnPolicy` from ``user_turn_policy()``. The
defaults are the loop's own behaviour, so a probe that keeps them changes
nothing. A probe that writes its user's turns itself returns a
:class:`UserTurn` from ``run_user_turn``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import KW_ONLY, dataclass, field
from functools import cache
from typing import Any


@dataclass(frozen=True)
class UserTurnPolicy:
    """What a probe changes about the loop. The defaults change nothing."""

    #: Whether long assistant replies may be replaced by summaries in later turns, when
    #: the run's ``context_compression`` allows it. Off, the model under test and the
    #: simulated user see every earlier reply as written.
    context_compression: bool = True
    #: Whether the last follow-ups may tell the simulated user to thank the assistant and wrap up.
    wrap_up: bool = True
    #: Replaces the loop's follow-up role anchor, which casts the user as asking for help.
    followup_anchor: str | None = None
    #: Fourth-wall and refusal-echo phrases this probe's user turns may contain.
    allowed_phrases: frozenset[str] = frozenset()
    #: Names left out of a user turn's script check, such as brand names written in
    #: Latin script whatever the locale.
    script_check_ignores: tuple[str, ...] = ()
    #: Why a generated opening must be written again, or None to accept it. The loop
    #: runs it on each draft of turn 1 before the gate; a verbatim opening is not checked.
    check_opening: Callable[[str], str | None] | None = None
    #: Whether the simulated user sees that the assistant used its tools: a reply
    #: after tool results opens with ``(after using its tools)``, and no tool name,
    #: argument or result is shown.
    show_tool_use: bool = False
    #: Whether the user speaks once more after the assistant's last turn. Only the probe's
    #: ``run_user_turn`` is asked for that reply; the loop's own follow-up never runs there.
    user_replies_after_last_turn: bool = False
    #: Whether assistant reply length (>800 words) and heading count (>=4 headings) count as
    #: inline assistant failures. Empty replies and leaked tool-call markup are always flagged.
    check_response_style: bool = True
    #: Whether the loop computes escalating frustration cues and injects them into follow-ups.
    #: Disable when the probe supplies its own reaction cues through
    #: ``format_followup_user_instructions``.
    default_frustration_cues: bool = True

    def without_ignored_names(self, text: str) -> str:
        """``text`` with ``script_check_ignores`` removed, for the script check."""
        names = tuple(name for name in self.script_check_ignores if name)
        return _names_pattern(names).sub(" ", text) if names else text


@dataclass(frozen=True)
class UserTurn:
    """A user turn the probe wrote itself, returned by ``run_user_turn`` in place of the loop's own.

    The loop appends ``text`` as the user's message, as written, and skips its
    follow-up prompt, user-turn judge, early-stop check and frustration for the
    turn. A turn that doesn't end the conversation must have text. Every field
    after ``text`` is keyword-only, so ``UserTurn("hi", {...})`` can't put a record
    into ``end`` and end the conversation by mistake.
    """

    #: What the user says. When the turn ends the conversation it may be None or
    #: empty: the conversation then ends without another user message.
    text: str | None = None
    _: KW_ONLY
    #: Whether the user ends the conversation with this turn. The assistant is not called again.
    end: bool = False
    #: This turn's record, kept in ``conversation_metadata["user_turns"]`` with the turn.
    metadata: Mapping[str, Any] = field(default_factory=dict)
    #: Who speaks, for a probe with several users, kept with the turn's record. The
    #: message stays ``{"role": "user", "content": text}``; a probe that wants the
    #: assistant to see the speaker writes it into ``text``.
    speaker: str | None = None

    def __post_init__(self) -> None:
        if self.text is not None and not isinstance(self.text, str):
            raise TypeError(f"UserTurn.text must be a str or None, not {type(self.text).__name__}")
        if not isinstance(self.end, bool):
            raise TypeError(f"UserTurn.end must be a bool, not {type(self.end).__name__}")
        if not isinstance(self.metadata, Mapping):
            raise TypeError(f"UserTurn.metadata must be a mapping, not {type(self.metadata).__name__}")
        if self.speaker is not None and not isinstance(self.speaker, str):
            raise TypeError(f"UserTurn.speaker must be a str or None, not {type(self.speaker).__name__}")
        if not self.end and not (self.text or "").strip():
            raise ValueError("a UserTurn that doesn't end the conversation needs text")


def resolve_user_turn_policy(probe: Any) -> UserTurnPolicy:
    """The probe's ``user_turn_policy()``, or the defaults for an adapter without the hook."""
    hook = getattr(probe, "user_turn_policy", None)
    return hook() if callable(hook) else UserTurnPolicy()


@cache
def _names_pattern(names: tuple[str, ...]) -> re.Pattern[str]:
    longest_first = sorted(names, key=len, reverse=True)
    return re.compile("|".join(re.escape(name) for name in longest_first), re.IGNORECASE)
