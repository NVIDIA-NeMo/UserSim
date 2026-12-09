# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Fern link-checker and local-preview helper scripts."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[1]
_FERN_SCRIPTS = _REPO / "fern" / "scripts"


def _load_script(name: str):
    path = _FERN_SCRIPTS / name
    module_name = f"fern_script_{path.stem.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_LINKS = _load_script("check-internal-links.py")
_PREVIEW = _load_script("serve-local-docs-preview.py")


def _write_minimal_fern(root: Path, page_body: str = "# Welcome\n\n## Install\n") -> Path:
    fern = root / "fern"
    (fern / "versions" / "latest" / "pages").mkdir(parents=True)
    (fern / "styles").mkdir(parents=True)
    (fern / "components").mkdir(parents=True)
    (fern / "styles" / "local-preview.css").write_text(":root {}\n", encoding="utf-8")
    (fern / "components" / "BadgeLinks.tsx").write_text("export const BadgeLinks = () => null;\n", encoding="utf-8")
    (fern / "docs.yml").write_text(
        yaml.safe_dump(
            {
                "instances": [
                    {
                        "url": "usersim.docs.buildwithfern.com/nemo/usersim",
                        "custom-domain": "docs.nvidia.com/nemo/usersim",
                    }
                ],
                "title": "NVIDIA NeMo User Sim",
                "global-theme": "nvidia",
                "logo": {"href": "/nemo/usersim/getting-started/welcome", "right-text": "NeMo User Sim"},
                "versions": [{"display-name": "Latest", "path": "versions/latest.yml", "slug": "latest"}],
                "redirects": [
                    {
                        "source": "/nemo/usersim/getting-started",
                        "destination": "/nemo/usersim/getting-started/welcome",
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (fern / "versions" / "latest.yml").write_text(
        yaml.safe_dump(
            {
                "navigation": [
                    {
                        "section": "Getting Started",
                        "slug": "getting-started",
                        "contents": [
                            {"page": "Welcome", "slug": "welcome", "path": "./latest/pages/index.mdx"},
                        ],
                    }
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (fern / "versions" / "latest" / "pages" / "index.mdx").write_text(page_body, encoding="utf-8")
    return fern


class TestCheckInternalLinks:
    def test_valid_internal_links_and_fragments_pass(self, tmp_path: Path) -> None:
        fern = _write_minimal_fern(
            tmp_path,
            "# Welcome\n\n## Install\n\nSee [Install](#install), [Home](/getting-started/welcome), "
            "[Redirect](/getting-started), and "
            "[Hosted](https://docs.nvidia.com/nemo/usersim/getting-started/welcome#install).\n",
        )
        index = _LINKS.build_index(fern, {"latest"})
        assert _LINKS.validate_links(index) == []

    def test_broken_route_and_fragment_are_reported(self, tmp_path: Path) -> None:
        fern = _write_minimal_fern(
            tmp_path,
            "# Welcome\n\nSee [Missing](/getting-started/nope) and [BadAnchor](#missing-anchor).\n",
        )
        index = _LINKS.build_index(fern, {"latest"})
        errors = _LINKS.validate_links(index)
        messages = [error.message for error in errors]
        assert any("/getting-started/nope" in msg for msg in messages)
        assert any("#missing-anchor" in msg for msg in messages)

    def test_shipped_fern_site_passes_internal_link_check(self) -> None:
        index = _LINKS.build_index(_REPO / "fern", {"latest"})
        assert index.pages, "fern/versions/latest.yml should register at least one page"
        assert _LINKS.validate_links(index) == []


class TestServeLocalDocsPreview:
    def test_build_preview_root_strips_global_theme_and_adds_local_css(self, tmp_path: Path) -> None:
        fern = _write_minimal_fern(tmp_path)
        preview = tmp_path / "preview"
        preview.mkdir()

        state = _PREVIEW.build_preview_root(fern, preview)
        assert Path("docs.yml") in state

        rendered = yaml.safe_load((preview / "docs.yml").read_text(encoding="utf-8"))
        assert "global-theme" not in rendered
        assert "./styles/local-preview.css" in rendered["css"]
        assert rendered["colors"]["accent-primary"]["dark"] == "#76B900"
        assert (preview / "components" / "BadgeLinks").is_file()

    def test_sync_preview_root_propagates_edits_and_deletions(self, tmp_path: Path) -> None:
        fern = _write_minimal_fern(tmp_path)
        preview = tmp_path / "preview"
        preview.mkdir()
        state = _PREVIEW.build_preview_root(fern, preview)

        extra = fern / "components" / "Figure.tsx"
        extra.write_text("export const Figure = () => null;\n", encoding="utf-8")
        state = _PREVIEW.sync_preview_root(fern, preview, state)
        assert (preview / "components" / "Figure.tsx").is_file()
        assert (preview / "components" / "Figure").is_file()

        extra.unlink()
        _PREVIEW.sync_preview_root(fern, preview, state)
        assert not (preview / "components" / "Figure.tsx").exists()
        assert not (preview / "components" / "Figure").exists()
