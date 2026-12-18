# Fern Documentation

This folder holds the Fern documentation site for NeMo User Sim, deployed at `docs.nvidia.com/nemo/usersim` (Fern instance `usersim.docs.buildwithfern.com/nemo/usersim`).

## Prerequisites

Local preview and validation use Node.js (22 LTS or newer) and `jq`:

```bash
node -v
jq --version
```

The `Makefile` targets invoke the pinned `fern-api` version from `fern/fern.config.json` through `npx`.

## Common Commands

| Command | Purpose |
|---|---|
| `make check-fern-links` | Validate internal routes and heading fragments in `fern/versions/latest.yml` |
| `make check-fern-docs` | Validate internal links and run `fern check` (no Fern token required) |
| `make serve-fern-docs-locally` | Serve a live-reloading preview at `http://localhost:3000` |
| `make check-fern-theme-access` | Check whether your local Fern auth can load NVIDIA's global theme |

`make serve-fern-docs-locally` uses NVIDIA's canonical global theme when authenticated (`cd fern && npx -y fern-api@$(jq -r .version fern.config.json) login`). Without Fern auth, it serves a close NVIDIA-style local fallback theme through `fern/scripts/serve-local-docs-preview.py` with live reload.

## Branding and Component Styling

NVIDIA branding (logo, favicon, palette, fonts, footer, base CSS/JS) comes from the canonical [NVIDIA Fern global theme](https://github.com/NVIDIA/fern-components) via `global-theme: nvidia` in `docs.yml`.

Do not add a `css:` block to `fern/docs.yml`. Under `global-theme`, Fern replaces `css:` with the global theme's stylesheets at publish time and drops local entries. Product and component styles belong inside each component in `fern/components/*.tsx` via a static `<style dangerouslySetInnerHTML>` tag.

`fern/styles/local-preview.css` is used only by `serve-local-docs-preview.py` when the global theme is inaccessible locally.

## Custom MDX Components and SSR Rules

- Fern uses the automatic JSX runtime. Do not import default `React`; use named hook or type-only imports (`import { useState } from "react"`, `import type { ReactNode } from "react"`).
- Keep initial render deterministic for SSR: do not call `Math.random()`, `Date.now()`, `window`, `document`, or `navigator` during render. Run browser-only or randomized logic inside `useEffect` or event handlers.
- Scope all component CSS classes under a `us-*` prefix and respect `@media (prefers-reduced-motion: reduce)` and both light and dark themes.

## Editorial Style

- Open each page with a concise 1-2 sentence takeaway explaining what problem it solves.
- Show a concrete example or copy-pasteable command before exhaustive configuration tables.
- Label commands that make live, billable model calls separately from free, offline commands.
- Use explicit `slug:` keys in `fern/versions/latest.yml` so editing display titles does not break published URLs.
- Use active, clear, natural prose with positive and accurate framing. Avoid em dashes and avoid internal development history.

## Folder Layout

```text
fern/
├── README.md                  # This guide
├── docs.yml                   # global-theme, instance, custom domain, versions, redirects
├── fern.config.json           # organization and pinned fern-api version
├── tsconfig.json              # TypeScript config for custom TSX components
├── components/                # React MDX components (each injects its own scoped CSS)
├── scripts/
│   ├── build-natural-earth-globe.py # Writes the globe's country shapes from Natural Earth
│   ├── check-internal-links.py      # Route and anchor validator
│   ├── fern-published-branch.py     # Syncs authoring content into docs-website while preserving releases
│   ├── fern-release-version.py      # Freezes and validates versioned release snapshots
│   └── serve-local-docs-preview.py  # Local NVIDIA-style fallback preview server
├── styles/
│   └── local-preview.css      # Local fallback theme CSS (not referenced in docs.yml)
└── versions/
    ├── latest.yml             # Authoring sidebar navigation
    └── latest/pages/          # Authoring MDX content
```
