/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The globe style's canvas colours, in a module of their own so the CSS-only components need not load the globe.
// The canvases follow the site theme like the rest of the page: Fern puts "light" or "dark" on <html>.

export interface GlobePalette {
  /** rgb triplets for dots */
  land: string;
  sea: string;
  border: string;
  rim: string;
  ink: string;
  dim: string;
  /** the fill behind faces and the agent's screen */
  card: string;
  /** the country being talked to: its label, and its dots and outline as an rgb triplet */
  accent: string;
  accentRgb: string;
  /** the other User Sim countries: quieter than the one being talked to */
  otherRgb: string;
  /** how strongly the country being talked to glows */
  halo: number;
  user: string;
  userRgb: string;
  agent: string;
  agentRgb: string;
  judge: string;
}

export const GLOBE_COLORS_DARK: GlobePalette = {
  land: "150,184,212",
  sea: "60,90,120",
  border: "rgba(150,184,212,0.26)",
  rim: "rgba(143,179,207,0.16)",
  ink: "#eef4ea",
  dim: "#a9b8cc",
  card: "#0f1a27",
  accent: "#9be22b",
  accentRgb: "155,226,43",
  otherRgb: "90,143,0", // NVIDIA dark green
  halo: 0.16,
  user: "#38bdf8",
  userRgb: "56,189,248",
  agent: "#f87171",
  agentRgb: "248,113,113",
  judge: "#a78bfa",
};

export const GLOBE_COLORS_LIGHT: GlobePalette = {
  land: "38,56,48",
  sea: "38,56,48",
  border: "rgba(38,56,48,0.22)",
  rim: "rgba(30,50,40,0.18)",
  ink: "#14201a",
  dim: "#56635c",
  card: "#ffffff",
  accent: "#3f8a00",
  accentRgb: "118,185,0", // NVIDIA green
  otherRgb: "160,205,100",
  halo: 0.3,
  // the role colours match the U, A and J badges, which are the same in both themes
  user: "#38bdf8",
  userRgb: "56,189,248",
  agent: "#f87171",
  agentRgb: "248,113,113",
  judge: "#a78bfa",
};

/** The palette for the site's current theme; dark when there is no page (SSR) or no theme class. */
export function globeColors(): GlobePalette {
  return typeof document !== "undefined" && document.documentElement.classList.contains("light") ? GLOBE_COLORS_LIGHT : GLOBE_COLORS_DARK;
}

/** The dark palette; its role colours (user, agent, judge) hold in both themes. */
export const GLOBE_COLORS = GLOBE_COLORS_DARK;
