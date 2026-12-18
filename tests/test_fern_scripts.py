# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Fern helper scripts."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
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
_GLOBE = _load_script("build-natural-earth-globe.py")
_PUBLISHED = _load_script("fern-published-branch.py")
_RELEASE = _load_script("fern-release-version.py")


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


def _decode_ring(encoded: str, precision: int) -> list[tuple[float, float]]:
    """Mirror globe-kit.ts decodeRing so tests verify the wire contract."""
    out: list[tuple[float, float]] = []
    idx = 0
    lon = 0
    lat = 0

    def next_delta() -> int:
        nonlocal idx
        shift = 0
        result = 0
        while True:
            b = ord(encoded[idx]) - 63
            idx += 1
            result |= (b & 0x1F) << shift
            shift += 5
            if b < 0x20:
                break
        return ~(result >> 1) if (result & 1) else (result >> 1)

    while idx < len(encoded):
        lon += next_delta()
        lat += next_delta()
        out.append((lon / precision, lat / precision))
    return out


class TestBuildNaturalEarthGlobe:
    def test_encode_ring_round_trips_at_declared_precision(self) -> None:
        ring = [[-99.1, 39.25], [-98.5, 39.25], [-98.5, 38.75], [-99.1, 38.75]]
        encoded = _GLOBE.encode_ring(ring)
        decoded = _decode_ring(encoded, _GLOBE.PRECISION)
        assert decoded == [(pytest.approx(lon), pytest.approx(lat)) for lon, lat in ring]

    def test_encode_ring_drops_degenerate_rings(self) -> None:
        assert _GLOBE.encode_ring([[10.0, 20.0], [10.01, 20.01]]) == ""

    def test_all_rings_flattens_polygon_and_multipolygon_with_holes(self) -> None:
        poly = {"type": "Polygon", "coordinates": [[[0, 0], [4, 0], [4, 4], [0, 4]], [[1, 1], [2, 1], [2, 2], [1, 2]]]}
        multi = {
            "type": "MultiPolygon",
            "coordinates": [
                [[[10, 10], [12, 10], [12, 12], [10, 12]]],
                [[[20, 20], [22, 20], [22, 22], [20, 22]]],
            ],
        }
        assert len(_GLOBE.all_rings(poly)) == 2
        assert len(_GLOBE.all_rings(multi)) == 2

    def test_main_replaces_india_pov_sorts_by_a3_and_records_checksums(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        world = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"ADM0_A3": "USA", "NAME": "United States"},
                    "geometry": {"type": "Polygon", "coordinates": [[[-100, 30], [-90, 30], [-90, 40], [-100, 40]]]},
                },
                {
                    "type": "Feature",
                    "properties": {"ADM0_A3": "IND", "NAME": "India"},
                    "geometry": {"type": "Polygon", "coordinates": [[[70, 10], [80, 10], [80, 20], [70, 20]]]},
                },
            ],
        }
        india_pov = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"ADM0_A3": "IND", "NAME": "India"},
                    "geometry": {"type": "Polygon", "coordinates": [[[68, 8], [97, 8], [97, 37], [68, 37]]]},
                }
            ],
        }
        countries_path = tmp_path / "world.geojson"
        india_path = tmp_path / "india_pov.geojson"
        out_path = tmp_path / "natural-earth-110m.ts"
        countries_path.write_text(json.dumps(world), encoding="utf-8")
        india_path.write_text(json.dumps(india_pov), encoding="utf-8")

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "build-natural-earth-globe.py",
                "--countries",
                str(countries_path),
                "--india",
                str(india_path),
                "--out",
                str(out_path),
            ],
        )
        _GLOBE.main()

        generated = out_path.read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: Apache-2.0" in generated
        assert _GLOBE.sha256(countries_path)[:16] in generated
        assert _GLOBE.sha256(india_path)[:16] in generated
        assert generated.index('"IND"') < generated.index('"USA"')
        # Verify the POV ring (reaching 37N) replaced the base ring (20N)
        ind_line = next(line for line in generated.splitlines() if '"IND"' in line)
        ring_literal = ind_line.split("rings: [")[1].split("]")[0].strip()
        decoded = _decode_ring(json.loads(ring_literal), _GLOBE.PRECISION)
        assert max(lat for _, lat in decoded) == pytest.approx(37.0)


class TestFernReleaseAndPublishScripts:
    def test_prepare_and_check_release_version(self, tmp_path: Path) -> None:
        fern = _write_minimal_fern(tmp_path)
        args = _RELEASE.build_parser().parse_args(["--root", str(fern), "prepare", "--version", "v0.4.0"])
        assert args.func(args) == 0

        assert (fern / "versions" / "v0.4.0.yml").is_file()
        assert (fern / "versions" / "v0.4.0" / "pages" / "index.mdx").is_file()

        check_args = _RELEASE.build_parser().parse_args(
            ["--root", str(fern), "check", "--version", "0.4.0", "--require-latest-matches-release"]
        )
        assert check_args.func(check_args) == 0

    def test_check_flags_future_as_of_version_in_frozen_snapshot(self, tmp_path: Path) -> None:
        fern = _write_minimal_fern(tmp_path, "# Welcome\n\nAs of NeMo User Sim v0.5.0 this feature ships.\n")
        prepare_args = _RELEASE.build_parser().parse_args(["--root", str(fern), "prepare", "--version", "v0.4.0"])
        assert prepare_args.func(prepare_args) == 0

        errors = _RELEASE.check_release(fern, "v0.4.0", require_latest_matches_release=True)
        assert any("v0.5.0" in err for err in errors)

    def test_sync_source_bootstraps_empty_published_branch_and_preserves_prior_releases(self, tmp_path: Path) -> None:
        source_root = tmp_path / "source"
        _write_minimal_fern(source_root, "# Welcome v0.4.0\n")
        published_root = tmp_path / "website"
        published_root.mkdir()

        # First publish onto an empty (orphan) docs-website tree + freeze v0.4.0
        sync1 = _PUBLISHED.build_parser().parse_args(
            [
                "sync-source",
                "--source-root",
                str(source_root),
                "--published-root",
                str(published_root),
                "--metadata-source-repository",
                "NVIDIA-NeMo/UserSim",
                "--metadata-source-ref",
                "v0.4.0",
                "--metadata-source-sha",
                "a" * 40,
                "--metadata-release-tag",
                "v0.4.0",
                "--metadata-published-branch",
                "docs-website",
            ]
        )
        assert sync1.func(sync1) == 0
        prep = _RELEASE.build_parser().parse_args(
            ["--root", str(published_root / "fern"), "prepare", "--version", "v0.4.0", "--force"]
        )
        assert prep.func(prep) == 0

        # Second publish from updated latest without a release tag must keep v0.4.0 intact
        (source_root / "fern" / "versions" / "latest" / "pages" / "index.mdx").write_text(
            "# Welcome Latest\n", encoding="utf-8"
        )
        sync2 = _PUBLISHED.build_parser().parse_args(
            [
                "sync-source",
                "--source-root",
                str(source_root),
                "--published-root",
                str(published_root),
                "--metadata-source-repository",
                "NVIDIA-NeMo/UserSim",
                "--metadata-source-ref",
                "refs/heads/main",
                "--metadata-source-sha",
                "b" * 40,
                "--metadata-published-branch",
                "docs-website",
            ]
        )
        assert sync2.func(sync2) == 0

        assert (published_root / "fern" / "versions" / "v0.4.0.yml").is_file()
        assert (published_root / "fern" / "versions" / "v0.4.0" / "pages" / "index.mdx").read_text(
            encoding="utf-8"
        ) == "# Welcome v0.4.0\n"
        assert (published_root / "fern" / "versions" / "latest" / "pages" / "index.mdx").read_text(
            encoding="utf-8"
        ) == "# Welcome Latest\n"
        docs_text = (published_root / "fern" / "docs.yml").read_text(encoding="utf-8")
        assert "slug: v0.4.0" in docs_text
        assert "slug: latest" in docs_text
        meta = json.loads((published_root / "fern" / "publish-metadata.json").read_text(encoding="utf-8"))
        assert meta["action"] == "latest-sync"
        assert meta["source"]["sha"] == "b" * 40
