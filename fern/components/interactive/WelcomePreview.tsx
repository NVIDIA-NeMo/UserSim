/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { clamp, createGlobe, drawAgent, drawFlow, drawPerson, phaseAt, prefersReducedMotion } from "./globe-kit";
import type { Globe, GlobeStop, Timeline } from "./globe-kit";
import { USER_SIM_COUNTRIES } from "./globe-style";
import { makePersonLook } from "./pixel-art";
import { getWelcomeTrajectory } from "./story-data";
import type { WelcomeMapLocale } from "./story-data";

interface MapAvatarNode extends GlobeStop {
  locale: WelcomeMapLocale;
}

const WELCOME_LOCALE_BY_COUNTRY: Record<string, WelcomeMapLocale> = {
  "United States": "en_US",
  Brazil: "pt_BR",
  "United Kingdom": "en_GB",
  France: "fr_FR",
  Germany: "de_DE",
  India: "hi_Deva_IN",
  Singapore: "en_SG",
  "South Korea": "ko_KR",
  Japan: "ja_JP",
};

// The User Sim countries on the globe, west to east, derived from USER_SIM_COUNTRIES.
const MAP_AVATARS: readonly MapAvatarNode[] = USER_SIM_COUNTRIES.map((country) => ({
  name: country.name,
  a3: country.a3,
  lon: country.lon,
  lat: country.lat,
  locale: WELCOME_LOCALE_BY_COUNTRY[country.name] ?? "en_US",
}));

const TOUR_PATH = "/nemo/usersim/getting-started/interactive-tour";

// One user's turn, in ms: they type promptly, the message travels to the agent, the agent reads, thinks and replies
const TL: Timeline & { end: number } = { say: 200, sayDur: 1600, fly: 2000, flyDur: 650, reply: 3100, replyDur: 1800, end: 7000 };
// with reduced motion, how long auto-play shows each user before moving on
const REDUCED_DWELL_MS = 4600;

const WELCOME_PREVIEW_CSS = `
.us-hero-sim {
  margin: 1.5rem 0 2rem;
  border-radius: 14px;
  --us-hs-bg: radial-gradient(120% 90% at 30% 20%, #142234 0%, #0b111a 60%, #070b11 100%);
  --us-hs-frame: rgba(118, 185, 0, 0.35);
  --us-hs-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
  --us-hs-ink: #eef4ea;
  --us-hs-title: #ffffff;
  --us-hs-msg: #f3f7ef;
  --us-hs-amsg: #c7d3e0;
  --us-hs-dim: #a9b8cc;
  --us-hs-hint: #8ea1b8;
  --us-hs-faint: #6f8297;
  --us-hs-accent: #9be024;
  --us-hs-pill-ink: #d6f5a3;
  --us-hs-card: rgba(11, 17, 24, 0.82);
  --us-hs-bar: rgba(7, 11, 17, 0.65);
  --us-hs-line: rgba(148, 163, 184, 0.16);
  --us-hs-btn: rgba(255, 255, 255, 0.06);
  --us-hs-btn-line: rgba(148, 163, 184, 0.32);
  border: 1px solid var(--us-hs-frame);
  background: var(--us-hs-bg);
  color: var(--us-hs-ink);
  overflow: hidden;
  box-shadow: var(--us-hs-shadow);
}
html.light .us-hero-sim {
  --us-hs-bg: radial-gradient(120% 90% at 30% 20%, #ffffff 0%, #f6f8f3 60%, #eef1ea 100%);
  --us-hs-frame: rgba(118, 185, 0, 0.75);
  --us-hs-shadow: 0 0 0 4px rgba(118, 185, 0, 0.08), 0 12px 32px rgba(20, 40, 30, 0.1);
  --us-hs-ink: #14201a;
  --us-hs-title: #14201a;
  --us-hs-msg: #14201a;
  --us-hs-amsg: #3d4a43;
  --us-hs-dim: #56635c;
  --us-hs-hint: #6d7972;
  --us-hs-faint: #6d7972;
  --us-hs-accent: #3f8a00;
  --us-hs-pill-ink: #2f6a00;
  --us-hs-card: #ffffff;
  --us-hs-bar: #f6f8f3;
  --us-hs-line: rgba(20, 40, 30, 0.12);
  --us-hs-btn: #ffffff;
  --us-hs-btn-line: rgba(20, 40, 30, 0.2);
}
.us-hero-sim__hdr {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 0.75rem;
  flex-wrap: wrap;
  padding: 1rem 1.25rem 0.35rem;
}
.us-hero-sim__kicker {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--us-hs-accent);
}
.us-hero-sim__kicker i {
  width: 9px;
  height: 9px;
  background: #76b900;
  display: inline-block;
  transform: skewX(-12deg);
}
.us-hero-sim__title {
  font-size: 1.25rem;
  font-weight: 800;
  line-height: 1.2;
  color: var(--us-hs-title);
  margin-top: 0.2rem;
}
.us-hero-sim__sub {
  font-size: 0.82rem;
  color: var(--us-hs-dim);
  margin-top: 0.2rem;
}
.us-hero-sim__legend {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 0.22rem;
  font-size: 0.72rem;
  color: var(--us-hs-dim);
}
.us-hero-sim__legend-row {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
}
.us-hero-sim__line {
  width: 14px;
  height: 0;
  border-top: 2px solid #76b900;
  display: inline-block;
}
.us-hero-sim__body {
  display: grid;
  grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
  align-items: center;
}
.us-hero-sim__stage {
  position: relative;
  min-width: 0;
}
.us-hero-sim__canvas {
  display: block;
  width: 100%;
  height: 430px;
  cursor: grab;
  touch-action: pan-y;
}
.us-hero-sim__canvas:active { cursor: grabbing; }
.us-hero-sim__canvas:focus-visible { outline: 2px solid #76b900; outline-offset: -2px; }
.us-hero-sim__hint {
  font-size: 0.72rem;
  color: var(--us-hs-hint);
}
.us-hero-sim__stage .us-hero-sim__hint {
  position: absolute;
  left: 1.25rem;
  bottom: 0.6rem;
  pointer-events: none;
}
.us-hero-sim__panel {
  padding: 0.5rem 1.25rem 1rem 0.25rem;
  min-width: 0;
}
.us-hero-sim__card {
  border-radius: 10px;
  border: 1px solid rgba(56, 189, 248, 0.4);
  border-left: 3px solid #38bdf8;
  background: var(--us-hs-card);
  padding: 0.65rem 0.8rem;
}
.us-hero-sim__card--agent {
  margin-top: 0.55rem;
  border-color: rgba(248, 113, 113, 0.35);
  border-left-color: #f87171;
  transition: opacity 0.25s ease;
}
.us-hero-sim__card--wait { opacity: 0.45; }
.us-hero-sim__bhead {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.72rem;
  font-weight: 700;
  color: var(--us-hs-accent);
  margin-bottom: 0.25rem;
}
.us-hero-sim__badge {
  width: 18px;
  height: 18px;
  border-radius: 5px;
  display: inline-grid;
  place-items: center;
  font: 800 11px/1 ui-monospace, SFMono-Regular, Menlo, monospace;
  color: #0b1220;
  flex: none;
}
.us-hero-sim__state {
  margin-left: auto;
  font: 700 0.62rem ui-monospace, SFMono-Regular, Menlo, monospace;
  letter-spacing: 0.06em;
}
.us-hero-sim__who {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  margin-bottom: 0.4rem;
}
.us-hero-sim__face {
  width: 46px;
  height: 46px;
  flex: none;
}
.us-hero-sim__bwho {
  font-size: 0.73rem;
  color: var(--us-hs-dim);
}
.us-hero-sim__bmsg {
  font-size: 0.85rem;
  line-height: 1.45;
  color: var(--us-hs-msg);
  min-height: 2.9em;
}
.us-hero-sim__btr {
  margin-top: 0.3rem;
  font-size: 0.72rem;
  color: var(--us-hs-dim);
  font-style: italic;
  transition: opacity 0.25s ease;
}
.us-hero-sim__bpills {
  display: flex;
  flex-wrap: wrap;
  gap: 0.3rem;
  margin-top: 0.42rem;
}
.us-hero-sim__bpill {
  font-size: 0.67rem;
  padding: 1px 7px;
  border-radius: 999px;
  background: rgba(118, 185, 0, 0.16);
  border: 1px solid rgba(118, 185, 0, 0.42);
  color: var(--us-hs-pill-ink);
}
.us-hero-sim__amsg {
  font-size: 0.78rem;
  color: var(--us-hs-amsg);
}
.us-hero-sim__bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.65rem;
  flex-wrap: wrap;
  padding: 0.7rem 1.25rem 0.9rem;
  border-top: 1px solid var(--us-hs-line);
  background: var(--us-hs-bar);
}
.us-hero-sim__ctrls {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  flex-wrap: wrap;
}
.us-hero-sim__btn {
  border: 1px solid var(--us-hs-btn-line);
  background: var(--us-hs-btn);
  color: var(--us-hs-ink);
  border-radius: 7px;
  padding: 0.35rem 0.72rem;
  font-size: 0.77rem;
  font-weight: 600;
  cursor: pointer;
}
.us-hero-sim__btn:hover {
  border-color: #76b900;
}
.us-hero-sim__btn--primary {
  background: #76b900;
  border-color: #76b900;
  color: #0e1409;
  text-decoration: none;
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
}
.us-hero-sim__btn--primary:hover {
  background: #89d108;
  color: #0e1409;
}
.us-hero-sim__credit {
  display: block;
  padding: 0 1.25rem 0.7rem;
  font-size: 0.66rem;
  color: var(--us-hs-faint);
  background: var(--us-hs-bar);
}
@media (max-width: 820px) {
  .us-hero-sim__body { grid-template-columns: 1fr; }
  .us-hero-sim__canvas { height: 320px; }
  .us-hero-sim__panel { padding: 0 1rem 0.9rem; }
  .us-hero-sim__legend { align-items: flex-start; }
}
@media (prefers-reduced-motion: reduce) {
  .us-hero-sim__card--agent,
  .us-hero-sim__btr { transition: none; }
}
`;

// leave room round the globe for the agent's orbit and its labels
const layout = (w: number, h: number) => {
  const gap = 36;
  return { R: Math.max(60, Math.min(w / 2 - gap - 30, h / 2 - gap - 40)), cx: w / 2, cy: h / 2 + 4, gap, agentMinY: 58 };
};

// useLayoutEffect warns under SSR; the effect only matters in the browser
const useBrowserLayoutEffect = typeof window === "undefined" ? useEffect : useLayoutEffect;

// split into user-perceived characters, so a script like Devanagari never shows half a conjunct while typing
const graphemeCache = new Map<string, string[]>();
const graphemes = (text: string): string[] => {
  const hit = graphemeCache.get(text);
  if (hit) return hit;
  const Seg = (Intl as unknown as { Segmenter?: new (l?: string, o?: { granularity: string }) => { segment: (t: string) => Iterable<{ segment: string }> } }).Segmenter;
  const out = Seg ? Array.from(new Seg(undefined, { granularity: "grapheme" }).segment(text), (x) => x.segment) : Array.from(text);
  graphemeCache.set(text, out);
  return out;
};

const AGENT_STATE = { idle: "", wait: "", read: "READING", think: "THINKING", write: "WRITING" } as const;

export function WelcomePreview() {
  const [cursor, setCursor] = useState({ idx: 0, bump: 0 });
  const [paused, setPaused] = useState(false);
  const [agentState, setAgentState] = useState("");
  const activeIdx = cursor.idx;
  const drawBump = cursor.bump;

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const msgRef = useRef<HTMLDivElement | null>(null);
  const trRef = useRef<HTMLDivElement | null>(null);
  const userStateRef = useRef<HTMLSpanElement | null>(null);
  const faceRef = useRef<HTMLCanvasElement | null>(null);
  const globeRef = useRef<Globe | null>(null);
  // t0 drives what is drawn; nextAt is when auto-play moves on
  const live = useRef({ active: 0, bump: 0, paused: false, t0: 0, nextAt: Infinity, typed: -1, typing: false, used: MAP_AVATARS.map(() => 0) });

  const node = MAP_AVATARS[activeIdx % MAP_AVATARS.length];
  const sample = getWelcomeTrajectory(node.locale, drawBump);

  // The globe and its animation loop live for the component's lifetime; React state reaches the loop through `live`.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const L = live.current;
    const globe = createGlobe(canvas, MAP_AVATARS, {
      layout,
      onPick: (i) => {
        setCursor((c) => (i === c.idx ? { idx: c.idx, bump: c.bump + 1 } : { idx: i, bump: c.bump }));
        setPaused(true);
      },
      onInteract: () => setPaused(true),
    });
    globeRef.current = globe;
    let rafId = 0;
    let onScreen = true;
    let lastState = "";
    const reduced = prefersReducedMotion();

    // auto-play picks the country heard from longest ago, preferring those already in view for a whole turn
    // (under reduced motion the globe snaps to each country, so every country is fair game)
    const nextAuto = (): number => {
      let best = -1;
      MAP_AVATARS.forEach((_, i) => {
        if (i === L.active || (!reduced && globe.visibleFor(i, TL.end + 1500) < 0.18)) return;
        if (best < 0 || L.used[i] < L.used[best]) best = i;
      });
      return best < 0 ? (L.active + 1) % MAP_AVATARS.length : best;
    };

    const frame = (now: number) => {
      if (now > L.nextAt && !L.paused) {
        L.nextAt = Infinity;
        setCursor((c) => ({ idx: nextAuto(), bump: c.bump }));
      }
      const tt = clamp(now - L.t0, 0, TL.end);
      const A = globe.agentAt(L.active, now);
      globe.clear();
      globe.draw(now, { active: L.active, lit: clamp((tt - 550) / 500, 0, 1), threadsTo: [A[0], A[1]], spin: !L.paused });
      const item = MAP_AVATARS[L.active];
      const s = getWelcomeTrajectory(item.locale, L.bump);
      const q = globe.project(L.active);
      if (q[2] > 0) drawFlow(globe.ctx, [q[0], q[1]], [A[0], A[1]], tt, TL, 14);
      const phase = phaseAt(tt, TL);
      drawAgent(globe.ctx, A[0], A[1], phase, now, { labelsAbove: A[2] < -0.5 });

      // the user's message types into the card while it is written on the globe
      const k = reduced ? 1 : clamp((tt - TL.say) / TL.sayDur, 0, 1);
      const chars = graphemes(s.userMessage);
      const n = Math.round(chars.length * k);
      if (n !== L.typed && msgRef.current) {
        L.typed = n;
        msgRef.current.textContent = chars.slice(0, n).join("");
        if (trRef.current) trRef.current.style.opacity = n > 0 ? "1" : "0";
      }
      const talking = k > 0 && k < 1;
      if (talking !== L.typing && userStateRef.current) {
        L.typing = talking;
        userStateRef.current.textContent = talking ? "TYPING" : "";
      }
      // their face in the card: drawn on the card, not the globe, so small countries stay readable
      const fc = faceRef.current;
      const fg = fc?.getContext("2d");
      if (fc && fg) {
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        const size = fc.clientWidth || 44;
        if (fc.width !== Math.round(size * dpr)) {
          fc.width = Math.round(size * dpr);
          fc.height = Math.round(size * dpr);
        }
        fg.setTransform(dpr, 0, 0, dpr, 0, 0);
        fg.clearRect(0, 0, size, size);
        drawPerson(fg, size / 2, size / 2, makePersonLook(item.locale, L.bump, s.age), now, size / 2 - 7, talking, L.active);
      }
      const st = phase === "idle" && tt > TL.reply ? "REPLIED" : AGENT_STATE[phase];
      if (st !== lastState) {
        lastState = st;
        setAgentState(st);
      }
      rafId = onScreen ? requestAnimationFrame(frame) : 0;
    };
    rafId = requestAnimationFrame(frame);
    // stop drawing while the component is scrolled out of view. It watches the whole component, not the canvas,
    // because the same loop fills the message card, which stays on screen below the globe on narrow layouts
    const io =
      typeof IntersectionObserver !== "undefined"
        ? new IntersectionObserver(([entry]) => {
            onScreen = entry.isIntersecting;
            if (onScreen && !rafId) rafId = requestAnimationFrame(frame);
          })
        : null;
    io?.observe(canvas.closest(".us-hero-sim") ?? canvas);
    return () => {
      io?.disconnect();
      cancelAnimationFrame(rafId);
      globe.destroy();
      globeRef.current = null;
    };
  }, []);

  // A new user, or another sample from the same country: turn their country into view and start typing promptly.
  // A layout effect, so the new message is cleared before the browser paints it in full.
  useBrowserLayoutEffect(() => {
    const L = live.current;
    L.active = activeIdx;
    L.bump = drawBump;
    L.typed = -1;
    const reduced = prefersReducedMotion();
    if (msgRef.current && !reduced) msgRef.current.textContent = "";
    if (trRef.current) trRef.current.style.opacity = reduced ? "1" : "0";
    L.used[activeIdx] = performance.now();
    const globe = globeRef.current;
    // a country near the rim is hard to read (small European countries most of all), so bring it well into view
    const lead = globe && (reduced || globe.visibleFor(activeIdx, TL.end) < 0.5) ? globe.turnTo(activeIdx) : 0;
    L.t0 = performance.now() + (reduced ? -TL.end : Math.min(300, lead * 0.15));
    // under reduced motion a turn is shown settled at once, so auto-play just moves on after a reading pause
    L.nextAt = reduced ? performance.now() + REDUCED_DWELL_MS : Math.max(L.t0 + TL.end, performance.now() + lead + 2400);
  }, [activeIdx, drawBump]);

  useEffect(() => {
    live.current.paused = paused;
  }, [paused]);

  return (
    <div className="us-hero-sim">
      {/* Static CSS string literal with no interpolated user input. */}
      <style dangerouslySetInnerHTML={{ __html: WELCOME_PREVIEW_CSS }} />

      <div className="us-hero-sim__hdr">
        <div>
          <div className="us-hero-sim__kicker">
            <i aria-hidden="true" />
            NVIDIA NeMo User Sim
          </div>
          <div className="us-hero-sim__title">Test your AI agent on thousands of simulated people</div>
          <div className="us-hero-sim__sub">
            Census-grounded users from around the world talk to your model. Click a country on the globe to hear from someone there.
          </div>
        </div>
        <div className="us-hero-sim__legend">
          <span className="us-hero-sim__legend-row">
            <span className="us-hero-sim__line" />
            11 shipped locales (9 countries) + 22 India variants
          </span>
        </div>
      </div>

      <div className="us-hero-sim__body">
        <div className="us-hero-sim__stage">
          <canvas
            ref={canvasRef}
            className="us-hero-sim__canvas"
            tabIndex={0}
            role="application"
            aria-roledescription="globe"
            aria-label="Globe of the User Sim countries. Drag or use the arrow keys to turn it; click a country to hear from a simulated user there."
          />
          <span className="us-hero-sim__hint">Drag to turn · click a country</span>
        </div>

        <div className="us-hero-sim__panel">
          <div className="us-hero-sim__card">
            <div className="us-hero-sim__bhead">
              <span className="us-hero-sim__badge" style={{ background: "#38bdf8" }}>
                U
              </span>
              <span>
                {sample.flag} {sample.country} · Language: {sample.language}
              </span>
              <span className="us-hero-sim__state" style={{ color: "#38bdf8" }} ref={userStateRef} />
            </div>
            <div className="us-hero-sim__who">
              <canvas ref={faceRef} className="us-hero-sim__face" aria-hidden="true" />
              <div className="us-hero-sim__bwho">
                {sample.name}, {sample.age} · {sample.occupation} · {sample.city}
              </div>
            </div>
            <div className="us-hero-sim__bmsg" ref={msgRef}>
              {sample.userMessage}
            </div>
            {sample.englishTranslation && (
              <div className="us-hero-sim__btr" ref={trRef}>
                English translation: {sample.englishTranslation}
              </div>
            )}
            <div className="us-hero-sim__bpills">
              <span className="us-hero-sim__bpill">Probe: {sample.probeLabel}</span>
              <span className="us-hero-sim__bpill">Interaction style: {sample.interactionStyle}</span>
              <span className="us-hero-sim__bpill">Disclosure: {sample.disclosureStyle}</span>
            </div>
          </div>
          <div className={`us-hero-sim__card us-hero-sim__card--agent${agentState ? "" : " us-hero-sim__card--wait"}`}>
            <div className="us-hero-sim__bhead" style={{ color: "#f87171", marginBottom: 0 }}>
              <span className="us-hero-sim__badge" style={{ background: "#f87171" }}>
                A
              </span>
              <span>Your agent</span>
              <span className="us-hero-sim__state" style={{ color: "#f87171" }}>
                {agentState}
              </span>
            </div>
            <div className="us-hero-sim__amsg">The model under test answers; a judge grades the conversation when it ends.</div>
          </div>
        </div>
      </div>

      <div className="us-hero-sim__bar">
        <div className="us-hero-sim__ctrls">
          <button type="button" className="us-hero-sim__btn" onClick={() => setPaused((p) => !p)}>
            {paused ? "Play" : "Pause"}
          </button>
          <button
            type="button"
            className="us-hero-sim__btn"
            onClick={() => {
              setCursor((c) => {
                const next = (c.idx + 1) % MAP_AVATARS.length;
                return { idx: next, bump: next === 0 ? c.bump + 1 : c.bump };
              });
            }}
          >
            Next user &rarr;
          </button>
          <span className="us-hero-sim__hint">Click a country again for another user from there</span>
        </div>

        <a className="us-hero-sim__btn us-hero-sim__btn--primary" href={TOUR_PATH}>
          Start the Interactive Tour &rarr;
        </a>
      </div>
      <span className="us-hero-sim__credit">Country shapes: Natural Earth (public domain).</span>
    </div>
  );
}
