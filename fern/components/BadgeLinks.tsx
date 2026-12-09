/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Horizontal badge row for shields.io links.
 *
 * Uses a flex container so badges sit side-by-side without Fern's external-link
 * icon overlay. Pass `badges` explicitly so links are always intentional.
 *
 * NOTE: Fern's custom component pipeline uses the automatic JSX runtime.
 * Do not import default `React`.
 *
 * Usage in MDX:
 *   import { BadgeLinks } from "@/components/BadgeLinks";
 *
 *   <BadgeLinks
 *     badges={[
 *       {
 *         href: "https://github.com/NVIDIA-NeMo/UserSim",
 *         src: "https://img.shields.io/badge/github-repo-952fc6?logo=github",
 *         alt: "GitHub",
 *       },
 *     ]}
 *   />
 */
export type BadgeItem = {
  href: string;
  src: string;
  alt: string;
};

/**
 * Styles ship inside the component rather than via docs.yml `css:`. Under
 * `global-theme: nvidia`, Fern replaces local `css:` entries at publish time.
 */
const BADGE_LINKS_CSS = `
.us-badge-links .fern-mdx-link svg {
  display: none;
}
`;

export function BadgeLinks({ badges }: { badges: BadgeItem[] }) {
  return (
    <div
      className="us-badge-links"
      style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}
    >
      {/* Static CSS string literal with no interpolated user input. */}
      <style dangerouslySetInnerHTML={{ __html: BADGE_LINKS_CSS }} />
      {badges.map((badge) => (
        <a key={badge.href} href={badge.href} target="_blank" rel="noreferrer">
          <img src={badge.src} alt={badge.alt} />
        </a>
      ))}
    </div>
  );
}
