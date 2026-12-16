# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``usersim.engine.external``: a host imports from one public module the objects the engine itself uses.

The invariants: each host-side name is the object its home module defines, so catching or constructing it
there is catching or constructing the engine's own; and rows a host writes with ``run_subroot`` and
``write_partitioned_dataset`` are the run the readers ``usersim eval`` uses find.
"""

from __future__ import annotations

import importlib

import pandas as pd
import pytest

import usersim.engine.external as external
import usersim.extension

#: The host-side names and the module each is defined in.
_HOMES = {
    "ConfigError": "usersim.engine.errors",
    "ConversationSimulatorConfig": "usersim.engine.config",
    "ConversationSimulatorGenerator": "usersim.engine.generator",
    "run_subroot": "usersim.engine.core.storage",
    "write_partitioned_dataset": "usersim.engine.core.storage",
}


@pytest.mark.parametrize("name", sorted(_HOMES))
def test_each_host_name_is_the_object_the_engine_uses(name: str) -> None:
    assert name in external.__all__
    assert getattr(external, name) is getattr(importlib.import_module(_HOMES[name]), name)


def test_the_extension_api_exports_the_same_config_error() -> None:
    assert usersim.extension.ConfigError is external.ConfigError


def test_rows_written_under_a_run_are_the_run_the_readers_find(tmp_path) -> None:
    rows = pd.DataFrame(
        [
            {"trajectory_id": "t1", "locale": "en_US", "probe_family": "ext_host_probe", "num_turns": 2},
            {"trajectory_id": "t2", "locale": "fr_FR", "probe_family": "ext_host_probe", "num_turns": 3},
        ]
    )

    external.write_partitioned_dataset(rows, external.run_subroot(tmp_path, "1800000000"))

    assert usersim.extension.latest_run_id(tmp_path) == "1800000000"
    read = usersim.extension.read_partitioned_dataset(tmp_path, run="1800000000")
    by_id = {row["trajectory_id"]: row for row in read.to_dict("records")}
    assert {t: (r["locale"], r["probe_family"], r["num_turns"]) for t, r in by_id.items()} == {
        "t1": ("en_US", "ext_host_probe", 2),
        "t2": ("fr_FR", "ext_host_probe", 3),
    }


def test_a_row_without_a_partition_column_is_refused(tmp_path) -> None:
    rows = pd.DataFrame([{"trajectory_id": "t1", "locale": "en_US"}])

    with pytest.raises(ValueError, match="probe_family"):
        external.write_partitioned_dataset(rows, external.run_subroot(tmp_path, "1800000000"))
