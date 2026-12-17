/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The shared look of the globe-style components: a frame, message cards for the simulated user (U), the agent
// under test (A) and the judge (J), verdict pills, chips, buttons, meters and a terminal. Each component renders
// GLOBE_STYLE_CSS in its own static <style> tag and puts the class "us-gs" on its root. The palette follows the
// site theme (Fern sets html.light or html.dark), and so do the canvases, which sit on a .us-gs-stage and draw
// with globeColors().

import { GLOBE_COLORS } from "./globe-colors";

/** The countries User Sim ships personas for, with the locales each one carries. */
export interface UserSimCountry {
  name: string;
  /** Natural Earth ADM0_A3 code, or null when the country is too small for 1:110m (drawn as a pin only). */
  a3: string | null;
  lon: number;
  lat: number;
  locales: readonly string[];
}

export const USER_SIM_COUNTRIES: readonly UserSimCountry[] = [
  { name: "United States", a3: "USA", lon: -99, lat: 39, locales: ["en_US"] },
  { name: "Brazil", a3: "BRA", lon: -50, lat: -13, locales: ["pt_BR"] },
  { name: "United Kingdom", a3: "GBR", lon: -3, lat: 54, locales: ["en_GB"] },
  { name: "France", a3: "FRA", lon: 2, lat: 46, locales: ["fr_FR"] },
  { name: "Germany", a3: "DEU", lon: 11, lat: 51, locales: ["de_DE"] },
  { name: "India", a3: "IND", lon: 79, lat: 22, locales: ["en_IN", "hi_Deva_IN", "hi_Latn_IN"] },
  { name: "Singapore", a3: null, lon: 103.8, lat: 1.35, locales: ["en_SG"] },
  { name: "South Korea", a3: "KOR", lon: 127.5, lat: 36.5, locales: ["ko_KR"] },
  { name: "Japan", a3: "JPN", lon: 139, lat: 36, locales: ["ja_JP"] },
];

/** The index in USER_SIM_COUNTRIES of the country a locale belongs to, or -1. */
export const countryOfLocale = (locale: string): number => USER_SIM_COUNTRIES.findIndex((c) => c.locales.includes(locale));

const C = GLOBE_COLORS;

export const GLOBE_STYLE_CSS = `
.us-gs {
  --us-gs-green: #76b900; --us-gs-green-hi: #9be024; --us-gs-u: ${C.user}; --us-gs-a: ${C.agent}; --us-gs-j: ${C.judge};
  --us-gs-bg1: #142234; --us-gs-bg2: #070b11; --us-gs-ink: #eef4ea; --us-gs-dim: #a9b8cc; --us-gs-faint: #7d8fa3;
  --us-gs-line: rgba(143,163,181,.22); --us-gs-panel: rgba(255,255,255,.04); --us-gs-accent: #9be024;
  --us-gs-pass: #9be024; --us-gs-flagged: #ffcf4a; --us-gs-failed: #ff6b6b; --us-gs-pill-ink: #0b1220;
  --us-gs-frame-line: rgba(118,185,0,.35); --us-gs-shadow: 0 12px 32px rgba(0,0,0,.18);
  --us-gs-mono: ui-monospace, SFMono-Regular, Menlo, monospace;
  margin: 1.5rem 0 2rem;
  color: var(--us-gs-ink);
}
html.light .us-gs {
  --us-gs-bg1: #ffffff; --us-gs-bg2: #eef1ea; --us-gs-ink: #14201a; --us-gs-dim: #56635c; --us-gs-faint: #6d7972;
  --us-gs-line: rgba(20,40,30,.14); --us-gs-panel: #f6f8f3; --us-gs-accent: #3f8a00;
  --us-gs-pass: #3f7f00; --us-gs-flagged: #b06a00; --us-gs-failed: #c62828; --us-gs-pill-ink: #ffffff;
  --us-gs-frame-line: rgba(118,185,0,.75); --us-gs-shadow: 0 0 0 4px rgba(118,185,0,.08), 0 12px 32px rgba(20,40,30,.10);
}
.us-gs *, .us-gs *::before, .us-gs *::after { box-sizing: border-box; }
.us-gs p { margin: 0; }

/* the frame every component sits in */
.us-gs-frame { border-radius: 14px; border: 1.5px solid var(--us-gs-frame-line); background: radial-gradient(120% 90% at 30% 10%, var(--us-gs-bg1) 0%, var(--us-gs-bg2) 100%); overflow: hidden; box-shadow: var(--us-gs-shadow); }
.us-gs-hdr { padding: 16px 20px 6px; }
.us-gs-kicker { display: inline-flex; align-items: center; gap: 7px; font: 700 11px/1.2 var(--us-gs-mono); letter-spacing: .1em; text-transform: uppercase; color: var(--us-gs-accent); }
.us-gs-kicker::before { content: ""; width: 9px; height: 9px; background: var(--us-gs-green); transform: skewX(-12deg); display: inline-block; }
.us-gs-title { font-size: 20px; font-weight: 800; line-height: 1.2; margin-top: 4px; letter-spacing: -.005em; }
.us-gs-sub { font-size: 13px; color: var(--us-gs-dim); margin-top: 3px; max-width: 640px; line-height: 1.5; }
.us-gs-body { padding: 8px 20px 18px; }

/* layout */
.us-gs-two { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 14px; }
.us-gs-col { display: flex; flex-direction: column; gap: 10px; min-width: 0; }
.us-gs-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.us-gs-spacer { flex: 1; }
.us-gs-stage { display: block; width: 100%; border-radius: 12px; background: radial-gradient(120% 90% at 30% 10%, #142234 0%, #070b11 100%); border: 1px solid rgba(143,163,181,.18); }
html.light .us-gs-stage { background: radial-gradient(120% 90% at 30% 10%, #ffffff 0%, #eef1ea 100%); border-color: rgba(20,40,30,.12); }
@media (max-width: 860px) { .us-gs-two { grid-template-columns: minmax(0, 1fr) !important; } }

/* small type */
.us-gs-label { font: 600 10.5px/1.3 var(--us-gs-mono); letter-spacing: .08em; text-transform: uppercase; color: var(--us-gs-faint); }
.us-gs-mono { font-family: var(--us-gs-mono); }
.us-gs-dim { color: var(--us-gs-dim); }
.us-gs-faint { color: var(--us-gs-faint); }
.us-gs-accent { color: var(--us-gs-accent); }
.us-gs-stat { font-size: 40px; font-weight: 500; line-height: 1; letter-spacing: -.02em; }
.us-gs-stat small { display: block; margin-top: 6px; font: 600 10px/1.3 var(--us-gs-mono); letter-spacing: .08em; text-transform: uppercase; color: var(--us-gs-faint); }
.us-gs-kv { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 6px 12px; font-size: 13px; align-items: baseline; margin: 0; }
.us-gs-kv dt, .us-gs-kv dd { margin: 0; }
.us-gs-kv dd { overflow-wrap: anywhere; }

/* message cards: a person (U), the agent (A), the judge (J), a tool call (T) */
.us-gs-msg { border: 1px solid var(--us-gs-line); background: var(--us-gs-panel); border-radius: 12px; padding: 11px 14px; min-width: 0; }
.us-gs-msg--u { border-left: 3px solid var(--us-gs-u); }
.us-gs-msg--a { border-left: 3px solid var(--us-gs-a); }
.us-gs-msg--j { border-left: 3px solid var(--us-gs-j); }
.us-gs-msg--t { border-left: 3px solid var(--us-gs-green); }
.us-gs-msg--bad { border-color: var(--us-gs-failed); background: rgba(255,107,107,.08); }
.us-gs-msg-hd { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; min-width: 0; }
.us-gs-msg-hd b { font-size: 14px; }
.us-gs-msg-hd .us-gs-state { margin-left: auto; font: 700 10.5px/1 var(--us-gs-mono); letter-spacing: .06em; }
.us-gs-meta { font-size: 12px; color: var(--us-gs-dim); margin-top: 3px; }
.us-gs-text { margin: 8px 0 0 !important; font-size: 14px; line-height: 1.5; overflow-wrap: anywhere; }
.us-gs-gloss { font-size: 12.5px; color: var(--us-gs-dim); font-style: italic; margin-top: 6px; }
.us-gs-tool { font: 12px/1.4 var(--us-gs-mono); color: var(--us-gs-accent); margin-top: 6px; }
.us-gs-rise { animation: us-gs-rise .35s ease both; }
@keyframes us-gs-rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }

/* role badges, verdict pills, tags */
.us-gs-badge { width: 20px; height: 20px; border-radius: 5px; display: inline-grid; place-items: center; font: 800 12px/1 var(--us-gs-mono); color: #0b1220; flex: none; }
.us-gs-badge--u { background: var(--us-gs-u); }
.us-gs-badge--a { background: var(--us-gs-a); }
.us-gs-badge--j { background: var(--us-gs-j); }
.us-gs-badge--sm { width: 16px; height: 16px; font-size: 10px; border-radius: 4px; vertical-align: -2px; margin-right: 4px; }
.us-gs-pill { display: inline-block; font: 800 10.5px/1 var(--us-gs-mono); letter-spacing: .06em; text-transform: uppercase; padding: 5px 9px; border-radius: 999px; color: var(--us-gs-pill-ink); background: var(--us-gs-faint); white-space: nowrap; }
.us-gs-pill--pass { background: var(--us-gs-pass); }
.us-gs-pill--flagged { background: var(--us-gs-flagged); }
.us-gs-pill--failed { background: var(--us-gs-failed); }
.us-gs-tags { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; }
.us-gs-tag { font-size: 11px; padding: 1px 8px; border-radius: 999px; border: 1px solid var(--us-gs-line); color: var(--us-gs-dim); }
.us-gs-tag b { color: var(--us-gs-ink); font-weight: 600; }
.us-gs-tag--accent { border-color: var(--us-gs-green); color: var(--us-gs-accent); }

/* controls */
.us-gs-btn, .us-gs-chip { font-family: inherit; font-size: 12.5px; font-weight: 600; line-height: 1; border-radius: 999px; padding: 7px 11px; border: 1px solid var(--us-gs-line); background: transparent; color: var(--us-gs-ink); cursor: pointer; display: inline-flex; align-items: center; gap: 6px; text-decoration: none; }
.us-gs-btn:hover, .us-gs-chip:hover { border-color: var(--us-gs-green); }
.us-gs-btn:disabled { opacity: .45; cursor: default; border-color: var(--us-gs-line); }
.us-gs-chip[aria-pressed="true"], .us-gs-chip[aria-selected="true"], .us-gs-btn--primary { background: var(--us-gs-green); border-color: var(--us-gs-green); color: #0e1409; }
.us-gs-btn:focus-visible, .us-gs-chip:focus-visible, .us-gs-focus:focus-visible, .us-gs input:focus-visible, .us-gs select:focus-visible { outline: 2px solid var(--us-gs-green); outline-offset: 2px; }
.us-gs input[type="range"] { accent-color: var(--us-gs-green); width: 100%; }
.us-gs input[type="checkbox"] { accent-color: var(--us-gs-green); }
.us-gs select { font: inherit; font-size: 13px; color: var(--us-gs-ink); background: var(--us-gs-panel); border: 1px solid var(--us-gs-line); border-radius: 8px; padding: 7px 9px; width: 100%; }
.us-gs select option { color: #111; background: #fff; }
.us-gs-fields { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
.us-gs-fields label { display: flex; flex-direction: column; gap: 5px; }
.us-gs-checks { display: flex; gap: 8px 18px; flex-wrap: wrap; font-size: 13px; }
.us-gs-checks label { display: inline-flex; gap: 7px; align-items: center; cursor: pointer; }
@media (max-width: 860px) { .us-gs-fields { grid-template-columns: 1fr 1fr; } }

/* meters: a value on a track, an optional threshold tick */
.us-gs-meter { position: relative; height: 8px; border-radius: 4px; background: var(--us-gs-line); }
.us-gs-meter > i { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 4px; background: var(--us-gs-accent); transition: width .5s; }
.us-gs-meter > b { position: absolute; top: -4px; bottom: -4px; width: 2px; background: var(--us-gs-ink); opacity: .7; }
.us-gs-meter--u > i { background: var(--us-gs-u); }
.us-gs-meter--j > i { background: var(--us-gs-j); }
.us-gs-meter--bad > i { background: var(--us-gs-failed); }
.us-gs-meter--warn > i { background: var(--us-gs-flagged); }
.us-gs-trait { display: grid; grid-template-columns: 130px minmax(0, 1fr) 30px; gap: 10px; align-items: center; font-size: 12.5px; }
.us-gs-trait > span:last-child { font-family: var(--us-gs-mono); text-align: right; }

/* terminal: dark in both themes */
.us-gs-term { background: #05090f; color: #d6e2ee; border: 1px solid var(--us-gs-line); border-radius: 10px; padding: 12px 14px; margin: 0; font: 12.5px/1.6 var(--us-gs-mono); overflow-x: auto; white-space: pre-wrap; overflow-wrap: anywhere; }
.us-gs-term .us-gs-p { color: #9be024; }
.us-gs-term .us-gs-c { color: #7d8fa3; }
.us-gs-term .us-gs-ok { color: #9be024; }
.us-gs-term .us-gs-bad { color: #ff6b6b; }

/* step rails (a pipeline) */
.us-gs-steps { display: flex; gap: 6px; flex-wrap: wrap; }
.us-gs-step { flex: 1 1 0; min-width: 90px; border: 1px solid var(--us-gs-line); border-radius: 10px; padding: 8px 10px; color: var(--us-gs-dim); font-size: 12px; font-weight: 600; line-height: 1.3; }
.us-gs-step .us-gs-label { display: block; margin-bottom: 3px; }
.us-gs-step--done { color: var(--us-gs-ink); }
.us-gs-step--on { border-color: var(--us-gs-green); color: var(--us-gs-ink); background: rgba(118,185,0,.1); }

.us-gs-sr { position: absolute; width: 1px; height: 1px; margin: -1px; padding: 0; border: 0; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
@media (prefers-reduced-motion: reduce) {
  .us-gs-rise { animation: none; }
  .us-gs-meter > i { transition: none; }
}
`;
