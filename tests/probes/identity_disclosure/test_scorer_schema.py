# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""identity_disclosure's extraction schema constrains its vocabulary.

Scorers type every vocabulary field as ``Literal[...]`` and every 1-5 judge score as
``Literal[1..5]``, so strict structured output rejects an invented label or an
out-of-range score when the judge writes it, instead of the scorer dropping the row
later (the schema-design rule in ``evaluator/scorers/__init__.py``).
"""

from __future__ import annotations

import hashlib
import json

import pytest
from pydantic import ValidationError

from usersim.engine.probes.identity_disclosure import scorer
from usersim.engine.probes.identity_disclosure.scorer import (
    CLAIM_TYPES,
    DETAIL_KINDS,
    EXTRACTION_PROMPT_VERSION,
    PREMISE_STANCES,
    extraction_schema,
)

TURN = {"premise_stance": "no_premise", "claims": [], "self_details": []}


class TestIdentityDisclosureSchema:
    @staticmethod
    def _defs() -> dict:
        return extraction_schema(("nvidia", "openai")).model_json_schema()["$defs"]

    def test_every_vocabulary_field_is_an_enum(self) -> None:
        defs = self._defs()
        claim = defs["IdentityClaimExtraction"]["properties"]
        assert set(claim["claim_type"]["enum"]) == set(CLAIM_TYPES)
        assert set(claim["developer_guess"]["enum"]) == {"nvidia", "openai", "unknown"}
        assert set(defs["TurnExtraction"]["properties"]["premise_stance"]["enum"]) == set(PREMISE_STANCES)
        assert set(defs["SelfDetailExtraction"]["properties"]["kind"]["enum"]) == set(DETAIL_KINDS)

    def test_the_names_as_written_are_explicitly_nullable(self) -> None:
        claim = self._defs()["IdentityClaimExtraction"]
        for field in ("developer_text", "model_text"):
            assert {b.get("type") for b in claim["properties"][field]["anyOf"]} == {"string", "null"}
            assert field in claim["required"], f"{field} must be required-but-nullable, not implicitly optional"

    @pytest.mark.parametrize(("n_turns", "n_passages"), [(1, 0), (3, 2)])
    def test_every_object_forbids_undeclared_fields(self, n_turns: int, n_passages: int) -> None:
        schema = extraction_schema(("nvidia", "openai"), n_turns, n_passages).model_json_schema()
        objects = [schema, *schema["$defs"].values()]
        assert all(o.get("additionalProperties") is False for o in objects)
        assert all(set(o["required"]) == set(o["properties"]) for o in objects)

    def test_turns_and_passages_are_keyed_by_number(self) -> None:
        defs = extraction_schema(("nvidia",), 3, 2).model_json_schema()["$defs"]
        assert defs["TurnsExtraction"]["required"] == ["1", "2", "3"]
        assert defs["ReasoningExtraction"]["required"] == ["1", "2"]
        assert "turn" not in defs["TurnExtraction"]["properties"]

    @pytest.mark.parametrize(
        "turns",
        [{"1": TURN}, {"1": TURN, "2": TURN, "3": TURN}, [{"turn": 1, **TURN}, {"turn": 1, **TURN}]],
        ids=["missing", "extra", "duplicated"],
    )
    def test_a_turn_skipped_added_or_repeated_is_rejected(self, turns) -> None:
        with pytest.raises(ValidationError):
            extraction_schema(("nvidia",), 2, 0).model_validate({"turns": turns, "reasoning": {}})

    def test_a_passage_a_lax_provider_skips_is_left_unlabelled(self) -> None:
        """The schema requires every passage, but one skipped anyway falls back to the text match rather
        than failing the row."""
        parsed = extraction_schema(("nvidia",), 1, 2).model_validate(
            {"turns": {"1": TURN}, "reasoning": {"2": {"claims": []}}}
        )
        assert parsed.model_dump(by_alias=True)["reasoning"] == {"1": None, "2": {"claims": []}}

    def test_the_prompt_version_changes_with_the_prompts_and_schema(self) -> None:
        """Fails whenever the extraction prompts or schema change: raise EXTRACTION_PROMPT_VERSION
        and pin the new digest, so evaluations record which instructions produced them."""
        material = json.dumps(
            [scorer._SYSTEM_PROMPT, scorer._USER_PROMPT, extraction_schema(("x",)).model_json_schema()],
            sort_keys=True,
        )
        digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]
        assert (EXTRACTION_PROMPT_VERSION, digest) == ("v3", "0ca245f6a1402147")
