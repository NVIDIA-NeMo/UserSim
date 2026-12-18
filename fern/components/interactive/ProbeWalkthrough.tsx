/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useRef, useState } from "react";

import { globeColors } from "./globe-colors";
import { drawAgent, drawFlow, drawPerson, monoText, prefersReducedMotion } from "./globe-kit";
import type { AgentPhase, Timeline } from "./globe-kit";
import { GLOBE_STYLE_CSS, USER_SIM_COUNTRIES } from "./globe-style";
import { makePersonLook } from "./pixel-art";
import type { PersonLook } from "./pixel-art";
import { PROBE_SCENARIOS, SHIPPED_LOCALES } from "./story-data";
import type { ProbeTurn } from "./story-data";

const PROBE_WALKTHROUGH_CSS = `
.us-probe__two { grid-template-columns: minmax(0, .85fr) minmax(0, 1.15fr); }
.us-probe__strip { height: 120px; }
.us-probe__chat { display: flex; flex-direction: column; gap: 10px; min-height: 270px; }
.us-probe__term { margin-top: 8px; }
`;

// Autoplay reveals one turn per tick.
const PLAY_STEP_MS = 950;
// Far enough from any turn's start that the phase never fires inside a strip animation.
const NEVER = 1e9;

// How the latest turn moves along the strip: the user's words travel to the assistant, the assistant's
// reply travels back, and a tool call keeps the assistant busy with no traffic on the line.
const TIMELINES: Record<ProbeTurn["role"], Timeline> = {
  user: { say: 0, sayDur: 700, fly: 700, flyDur: 500, reply: NEVER, replyDur: 0 },
  assistant: { say: -NEVER, sayDur: 0, fly: -NEVER, flyDur: 0, reply: 0, replyDur: 1000 },
  tool: { say: -NEVER, sayDur: 0, fly: -NEVER, flyDur: 0, reply: NEVER, replyDur: 0 },
};
// Once a turn's strip animation has played out, the scene holds still; reduced motion jumps straight here.
const SETTLED_MS = 2000;

const agentPhaseOf = (role: ProbeTurn["role"], tt: number): AgentPhase =>
  role === "user" ? (tt < 700 ? "wait" : tt < 1200 ? "read" : "idle") : role === "assistant" ? (tt < 1000 ? "write" : "idle") : "think";

// Each scenario's simulated user gets a face drawn from its country's shipped locale and the age in its summary,
// so the strip shows the same kind of person the persona line describes.
const LOOK_OF_SCENARIO: readonly PersonLook[] = PROBE_SCENARIOS.map((s, i) => {
  const country = USER_SIM_COUNTRIES.find((c) => s.locale.includes(c.name));
  const code = SHIPPED_LOCALES.find((l) => country?.locales.includes(l.code))?.code ?? "en_US";
  const age = Number(/,\s*(\d{1,3})\s*,/.exec(s.personaSummary)?.[1] ?? 40);
  return makePersonLook(code, i, age, s.personaSex);
});

export function ProbeWalkthrough() {
  const [scenarioIdx, setScenarioIdx] = useState(0);
  const [visibleCount, setVisibleCount] = useState(2);
  const [playing, setPlaying] = useState(false);
  const stripRef = useRef<HTMLCanvasElement | null>(null);

  const scenario = PROBE_SCENARIOS[scenarioIdx];
  const total = scenario.turns.length;
  const latest = scenario.turns[Math.max(0, visibleCount - 1)];

  // what the strip's animation loop reads; React state reaches it through this ref
  const live = useRef({ scenarioIdx, visibleCount, role: latest.role, label: latest.label, drawnKey: "", changedAt: 0 });
  live.current = { ...live.current, scenarioIdx, visibleCount, role: latest.role, label: latest.label };

  useEffect(() => {
    if (!playing) return undefined;
    if (visibleCount >= total) {
      setPlaying(false);
      return undefined;
    }
    const timer = setTimeout(() => {
      setVisibleCount((c) => Math.min(total, c + 1));
    }, PLAY_STEP_MS);
    return () => clearTimeout(timer);
  }, [playing, visibleCount, total]);

  useEffect(() => {
    const canvas = stripRef.current;
    const g = canvas?.getContext("2d");
    if (!canvas || !g) return undefined;
    let W = 0;
    let H = 0;
    let D = 0;
    let raf = 0;
    let onScreen = true;
    const frame = (now: number) => {
      const L = live.current;
      // a new turn or scenario restarts the strip animation from its first frame
      const key = `${L.scenarioIdx}:${L.visibleCount}`;
      if (key !== L.drawnKey) {
        L.drawnKey = key;
        L.changedAt = now;
      }
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      if (w !== W || h !== H || dpr !== D) {
        W = w;
        H = h;
        D = dpr;
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      g.setTransform(D, 0, 0, D, 0, 0);
      g.clearRect(0, 0, W, H);
      if (W > 0) {
        const C = globeColors();
        const tt = prefersReducedMotion() ? SETTLED_MS : now - L.changedAt;
        const px = 50;
        const ax = W - 50;
        const y = H * 0.45;
        drawFlow(g, [px, y], [ax, y], tt, TIMELINES[L.role], 26);
        drawPerson(g, px, y, LOOK_OF_SCENARIO[L.scenarioIdx], now, 16, L.role === "user" && tt < 900, L.scenarioIdx);
        monoText(g, "SIMULATED USER", px, y + 36, { px: 9.5, c: C.dim, al: "center" });
        drawAgent(g, ax, y, agentPhaseOf(L.role, tt), now, { r: 16, label: "ASSISTANT" });
        if (L.role === "tool") monoText(g, L.label.toUpperCase().slice(0, 40), W / 2, y - 20, { px: 9.5, c: C.accent, al: "center", w: 700 });
      }
      raf = onScreen ? requestAnimationFrame(frame) : 0;
    };
    raf = requestAnimationFrame(frame);
    // stop drawing while the strip is scrolled out of view
    const io =
      typeof IntersectionObserver !== "undefined"
        ? new IntersectionObserver((es) => {
            onScreen = es.some((e) => e.isIntersecting);
            if (onScreen && !raf) raf = requestAnimationFrame(frame);
          })
        : null;
    io?.observe(canvas);
    return () => {
      cancelAnimationFrame(raf);
      io?.disconnect();
    };
  }, []);

  const selectScenario = (idx: number) => {
    setScenarioIdx(idx);
    setVisibleCount(2);
    setPlaying(false);
  };

  return (
    <div className="us-gs us-probe">
      {/* Static CSS string literals with no interpolated user input. */}
      <style dangerouslySetInnerHTML={{ __html: GLOBE_STYLE_CSS + PROBE_WALKTHROUGH_CSS }} />
      <div className="us-gs-frame">
        <div className="us-gs-hdr">
          <div className="us-gs-kicker">Probe walkthrough</div>
          <div className="us-gs-title">A probe, turn by turn</div>
          <div className="us-gs-sub">
            Step through four probe shapes: tool calling, discoverable financial workflows, multi-turn safety pressure, and guarded clinical disclosure.
          </div>
        </div>
        <div className="us-gs-body">
          <div className="us-gs-row" role="tablist" aria-label="Select probe example" style={{ marginBottom: 12 }}>
            {PROBE_SCENARIOS.map((item, idx) => (
              <button
                key={item.id}
                type="button"
                role="tab"
                className="us-gs-chip"
                aria-selected={scenarioIdx === idx}
                onClick={() => selectScenario(idx)}
              >
                {item.title}
              </button>
            ))}
          </div>

          <div className="us-gs-two us-probe__two">
            <div className="us-gs-col">
              <canvas ref={stripRef} className="us-gs-stage us-probe__strip" aria-hidden="true" />
              <span className="us-gs-sr">Simulated User &harr; Assistant</span>
              <dl className="us-gs-kv">
                <dt className="us-gs-label">Probe</dt>
                <dd>
                  <span className="us-gs-mono">{scenario.probeLabel}</span>
                </dd>
                <dt className="us-gs-label">Region &amp; language</dt>
                <dd>{scenario.locale}</dd>
                <dt className="us-gs-label">Persona</dt>
                <dd>{scenario.personaSummary}</dd>
                <dt className="us-gs-label">Scorer</dt>
                <dd>
                  <span className="us-gs-mono">{scenario.scorer}</span>
                </dd>
                <dt className="us-gs-label">Catches</dt>
                <dd className="us-gs-dim">{scenario.catches}</dd>
              </dl>
            </div>

            <div className="us-gs-col">
              <div className="us-probe__chat" aria-live="polite">
                {scenario.turns.slice(0, visibleCount).map((turn, idx) => {
                  const badge = turn.badge && (
                    <span className="us-gs-state">
                      <span className="us-gs-tag us-gs-tag--accent">{turn.badge}</span>
                    </span>
                  );
                  if (turn.role === "tool") {
                    return (
                      <div key={`${scenario.id}-${idx}`} className="us-gs-msg us-gs-msg--t us-gs-rise">
                        <div className="us-gs-msg-hd">
                          <span className="us-gs-label">{turn.label}</span>
                          {badge}
                        </div>
                        <div className="us-gs-term us-probe__term">{turn.text}</div>
                      </div>
                    );
                  }
                  const isUser = turn.role === "user";
                  return (
                    <div key={`${scenario.id}-${idx}`} className={`us-gs-msg ${isUser ? "us-gs-msg--u" : "us-gs-msg--a"} us-gs-rise`}>
                      <div className="us-gs-msg-hd">
                        <span className={`us-gs-badge ${isUser ? "us-gs-badge--u" : "us-gs-badge--a"}`} aria-hidden="true">
                          {isUser ? "U" : "A"}
                        </span>
                        <span className="us-gs-label">{turn.label}</span>
                        {badge}
                      </div>
                      <p className="us-gs-text">{turn.text}</p>
                    </div>
                  );
                })}
              </div>

              <div className="us-gs-row">
                <button
                  type="button"
                  className="us-gs-btn us-gs-btn--primary"
                  disabled={visibleCount >= total}
                  onClick={() => {
                    setPlaying(false);
                    setVisibleCount((c) => Math.min(total, c + 1));
                  }}
                >
                  Next step ({visibleCount}/{total})
                </button>
                <button type="button" className="us-gs-btn" disabled={visibleCount >= total} onClick={() => setPlaying((p) => !p)}>
                  {playing ? "Pause" : "Play all"}
                </button>
                <button
                  type="button"
                  className="us-gs-btn"
                  onClick={() => {
                    setPlaying(false);
                    setVisibleCount(1);
                  }}
                >
                  Restart
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
