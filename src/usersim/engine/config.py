# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified ConversationSimulatorConfig for all probe types."""

from __future__ import annotations

from typing import Any, Collection, Literal

from data_designer.config.base import SingleColumnConfig
from pydantic import Field, field_validator, model_validator

from usersim.engine.core.columns import CORE_RESULT_COLUMNS
from usersim.engine.core.probes import (
    declared_model_aliases,
    declared_output_columns,
    probes_require_api_response_model,
    run_probes,
)

MODEL_USER = "user_model"
MODEL_ASSISTANT = "assistant_model"
MODEL_API_RESPONSE = "api_response_model"
MODEL_JUDGE = "judge_model"
MODEL_SUMMARY = "summary_model"

#: Every chat alias the simulator resolves from the model registry.
MODEL_ALIASES = [
    MODEL_USER,
    MODEL_ASSISTANT,
    MODEL_API_RESPONSE,
    MODEL_JUDGE,
    MODEL_SUMMARY,
]

#: The subset a run cannot start without. ``MODEL_SUMMARY`` is absent
#: because the engine falls back to ``MODEL_USER`` for summaries, and the
#: embedding alias because dense retrieval falls back to lexical.
REQUIRED_MODEL_ALIASES = [
    MODEL_USER,
    MODEL_ASSISTANT,
    MODEL_API_RESPONSE,
    MODEL_JUDGE,
]


def simulator_model_aliases(
    config: ConversationSimulatorConfig,
    available_aliases: Collection[str],
) -> tuple[str, ...]:
    """The aliases from ``available_aliases`` that a simulator run with ``config`` uses.

    Includes every required alias from :meth:`ConversationSimulatorConfig.get_model_aliases`,
    plus ``summary_model`` and each probe's ``model_aliases`` when declared in
    ``available_aliases``. Scoping serialized Data Designer configs to this set
    keeps unrelated aliases (such as ``evaluator_model`` or asset-generation
    models) out of remote submissions.
    """
    available = set(available_aliases)
    ordered: dict[str, None] = dict.fromkeys(config.get_model_aliases())
    if MODEL_SUMMARY in available:
        ordered[MODEL_SUMMARY] = None
    for alias in declared_model_aliases(config):
        if alias in available:
            ordered[alias] = None
    return tuple(ordered)


class ConversationSimulatorConfig(SingleColumnConfig):
    """Configuration for the unified conversation simulator plugin.

    Dispatches to probe-specific generators based on the probe_type column.
    A probe's own settings are in ``probe_options``.
    """

    column_type: Literal["conversation-simulator"] = "conversation-simulator"

    model_alias: str = "user_model"

    # Shared input columns
    persona_column: str = "persona"
    probe_type_column: str = "probe_type"
    theme_column: str = "theme"

    # Locale (set per pipeline run, not per row)
    locale: str = "en_US"
    assets_dir: str | None = None

    # Simulation parameters
    max_turns: int = 5
    max_steps: int = 10
    max_query_attempts: int = 3

    # Assistant-turn resampling budget (judge-gated). ``1`` (default)
    # preserves the original behavior: one assistant attempt per turn,
    # with the per-turn quality judge acting as a flag only. Values > 1
    # discard a judge-rejected assistant candidate and regenerate it
    # within this budget; only the final candidate enters the
    # transcript. Intended for SDG-style runs where the assistant is a
    # data generator rather than a model under test — leave at 1 for
    # pure-capability evaluation. A discarded candidate is undone, keeping
    # only the judge's verdict; probes whose turn changes state the loop
    # can't undo opt out via ``supports_assistant_resampling = False`` and
    # are capped to one attempt regardless of this setting. Gate semantics: ``warn``
    # counts as a pass (only ``failure`` triggers a resample), and a
    # judge reply with no parseable rating is re-asked once on the same
    # candidate instead of being charged against the budget. Failure
    # attribution is unchanged at any budget: only errors from the
    # assistant call itself are attributed to the assistant model.
    max_assistant_attempts: int = 1
    # Whether the per-turn assistant judge runs. On by default: it records a
    # verdict per turn (``assistant_judge_ratings``), which drives the
    # simulated user's frustration and, above one attempt, gates resampling.
    # False saves a judge call per turn, as for training runs that score the
    # assistant only afterwards; it cannot be combined with
    # ``max_assistant_attempts`` above 1.
    assistant_judge: bool = True

    # User-model language enforcement. The user-LLM is simulation
    # infrastructure; when it emits a turn in the wrong script (e.g.
    # romanized/Latin Hindi in an hi_Deva_IN run) or the wrong language
    # (e.g. romanized Hindi in an en_IN run) the turn is regenerated within
    # the existing ``max_query_attempts`` budget. The script check is
    # deterministic (Unicode script ranges) and a no-op for Latin-script
    # locales; the language check is a rule in the user-turn judge gate,
    # which every registered locale gets, at no extra model call.
    enforce_user_language: bool = True
    # Minimum fraction of letter codepoints that must fall in the
    # locale's expected script. 0.6 (not 1.0) tolerates Latin loanwords /
    # brand names / digits inside an otherwise-native turn while still
    # rejecting fully-transliterated output. Codes (runs of printable ASCII
    # holding a digit, such as a key or an order number) are left out first.
    user_language_min_script_compliance: float = 0.6
    # Skip the gate for very short turns (letter count below this), where
    # the script signal is too weak to act on (bare numbers, "OK", etc.).
    user_language_min_letters: int = 8

    # Sim2Real gap mitigations
    incremental_disclosure_ratio: float = 0.6
    # Default 1.0 = every trajectory's first user turn incorporates
    # persona-specific details. The whole point of this framework is
    # persona-driven simulation; running with generic queries
    # defeats it. Lower the ratio to introduce a generic-query
    # control arm (useful for ablation / matched-pair studies that
    # need a "what if the user query was persona-agnostic" baseline).
    persona_grounding_ratio: float = 1.0

    # Context compression: summarize older assistant responses to bound context growth
    context_compression: bool = True
    compression_window: int = Field(
        default=1,
        ge=1,
        description="Keep the last N summarized assistant responses verbatim.",
    )

    # Keep the assistant's thinking trace (``reasoning_content``) on the
    # assistant message when the model emits one. Default True: capturing
    # it is the point of running a reasoning model, and a trace that was
    # not stored cannot be recovered without re-simulating. Turn it off to
    # keep trajectories narrow: traces dominate the stored text rather than
    # merely adding to it, so an eval-only run that will never read them
    # pays a large size cost for nothing. Replaying traces needs them kept
    # (``replay_assistant_reasoning``).
    store_reasoning: bool = True

    # Send the assistant model the reasoning of its own earlier messages, for
    # a model trained to receive it ("preserved thinking"); set from
    # ``replay_reasoning`` on ``assistant_model`` in the models file. Off,
    # every earlier turn's reasoning is dropped before a request. During a
    # simulation no other model receives the assistant's reasoning: their
    # requests show the conversation as text. Needs ``store_reasoning``. The
    # assistant's history is not compressed while it is on, so it sees what
    # it produced rather than a summary beside the original reasoning. A run
    # with it on has its own trajectory ids, like any other model change.
    replay_assistant_reasoning: bool = False

    # Logging verbosity: 0=quiet, 1=normal (default), 2=detailed per-call timing
    verbosity: int = 1

    # Each probe's settings for the run, by label: ``{"<label>": {"<name>":
    # value}}``. A probe declares the settings it takes in its ``Options``;
    # the run checks them before any model call, and the probe reads them as
    # ``self.options``. A probe left out runs on its defaults.
    probe_options: dict[str, dict[str, Any]] = Field(default_factory=dict)

    # The labels of the probes in the run's mix. A run declares the output
    # columns and resolves the extra models of these probes only; a config
    # that names none counts every registered probe.
    probes: list[str] = Field(default_factory=list)

    # The columns of the seed table the run attaches. Data Designer gives every
    # row one row of that table; a row of a probe that reads no seed table
    # gets these columns empty, so it neither sees nor records a seed row its
    # conversation never used.
    seed_dataset_columns: list[str] = Field(default_factory=list)

    # Reproducibility
    random_seed: int | None = None

    def get_model_aliases(self) -> list[str]:
        """The aliases a run cannot start without.

        Every conversation needs ``user_model``, ``assistant_model`` and
        ``judge_model``. ``api_response_model`` is included when a probe in the
        run's mix (or any registered probe when ``probes`` is empty) declares
        ``requires_api_response_model = True``. Declaring them here means an
        unreachable endpoint or a typo surfaces in startup validation rather
        than partway through a run.

        ``summary_model`` and the optional aliases probes name in
        ``model_aliases`` are left out on purpose. Summaries fall back to the
        user model, and each probe handles a missing alias of its own.
        """
        if probes_require_api_response_model(self):
            return list(REQUIRED_MODEL_ALIASES)
        return [MODEL_USER, MODEL_ASSISTANT, MODEL_JUDGE]

    @field_validator("probe_options")
    @classmethod
    def _leave_out_probes_given_no_setting(cls, probe_options: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        # Such a probe runs on its defaults either way, and stored rows, which
        # carry this config, cannot hold an empty mapping in parquet.
        return {label: values for label, values in probe_options.items() if values}

    @model_validator(mode="after")
    def _replay_needs_stored_reasoning(self) -> "ConversationSimulatorConfig":
        # A trace that is not stored is gone before the next request, so
        # there would be nothing to replay.
        if self.replay_assistant_reasoning and not self.store_reasoning:
            raise ValueError("replay_assistant_reasoning needs store_reasoning: an unstored trace cannot be replayed")
        return self

    @model_validator(mode="after")
    def _resampling_needs_the_assistant_judge(self) -> "ConversationSimulatorConfig":
        if not self.assistant_judge and self.max_assistant_attempts > 1:
            raise ValueError(
                "max_assistant_attempts above 1 needs assistant_judge: resampling acts on the judge's verdicts"
            )
        return self

    @property
    def required_columns(self) -> list[str]:
        return [
            self.persona_column,
            self.probe_type_column,
            self.theme_column,
        ]

    @property
    def side_effect_columns(self) -> list[str]:
        """The columns a run keeps besides the configured one.

        The core columns the engine writes for every probe, then the
        ``output_columns`` of each probe in the run (``probes``, or every
        registered probe when it names none). A run writes back only these
        and drops any other key a probe returns (the generator logs a
        warning), so an undeclared column never reaches the scorer that
        reads it.
        """
        return [*CORE_RESULT_COLUMNS, *declared_output_columns(run_probes(self))]
