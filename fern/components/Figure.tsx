/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { ReactNode } from "react";

/**
 * Centered figure with an optional caption.
 *
 * NOTE: Fern's custom component pipeline uses the automatic JSX runtime.
 * Only type-only imports from "react" are used here (erased at compile time).
 *
 * Usage in MDX:
 *   import { Figure } from "@/components/Figure";
 *
 *   <Figure src="/images/architecture.jpg" alt="..." width={800}>
 *     Four-layer architecture from personas to capability reports.
 *   </Figure>
 */
const FIGURE_CSS = `
.us-figure {
  text-align: center;
  margin: 1.25rem 0;
}
.us-figure__img {
  max-width: 100%;
  height: auto;
  border-radius: 6px;
}
.us-figure__caption {
  display: block;
  margin-top: 0.5rem;
  color: var(--accent, #76b900);
  font-size: 0.85em;
  font-style: italic;
  line-height: 1.4;
}
`;

export interface FigureProps {
  /** Image source path (for example, "/images/architecture.jpg"). */
  src: string;
  /** Accessible alt text. */
  alt: string;
  /** Optional explicit width in pixels or any CSS length. */
  width?: number | string;
  /** Optional caption rendered below the image. */
  children?: ReactNode;
}

export function Figure({ src, alt, width, children }: FigureProps) {
  return (
    <figure className="us-figure">
      {/* Static CSS string literal with no interpolated user input. */}
      <style dangerouslySetInnerHTML={{ __html: FIGURE_CSS }} />
      <img className="us-figure__img" src={src} alt={alt} width={width} />
      {children && <figcaption className="us-figure__caption">{children}</figcaption>}
    </figure>
  );
}
