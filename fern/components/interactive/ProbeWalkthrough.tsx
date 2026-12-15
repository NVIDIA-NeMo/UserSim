/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useState } from "react";

import { PROBE_SCENARIOS } from "./story-data";

const PROBE_WALKTHROUGH_CSS = `
.us-probe {
  margin: 1.5rem 0 2rem;
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.22));
  border-radius: 12px;
  padding: 1.2rem;
  background: var(--grayscale-1, rgba(128, 128, 128, 0.03));
}
.us-probe__tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  margin-bottom: 1rem;
}
.us-probe__tab {
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.25));
  background: transparent;
  color: inherit;
  border-radius: 8px;
  padding: 0.42rem 0.8rem;
  font-size: 0.82rem;
  font-weight: 600;
  cursor: pointer;
}
.us-probe__tab[aria-selected="true"] {
  border-color: #76b900;
  background: rgba(118, 185, 0, 0.14);
}
.us-probe__grid {
  display: grid;
  grid-template-columns: minmax(0, 0.9fr) minmax(0, 1.35fr);
  gap: 1rem;
  align-items: start;
}
.us-probe__meta {
  border: 1.5px solid #76b900;
  border-radius: 10px;
  padding: 0.95rem 1rem;
  background: var(--grayscale-2, rgba(128, 128, 128, 0.04));
  font-size: 0.82rem;
}
.us-probe__duo {
  display: grid;
  grid-template-columns: 1fr auto 1fr;
  gap: 0.5rem;
  align-items: center;
  margin-bottom: 0.8rem;
}
.us-probe__actor {
  text-align: center;
  border-radius: 8px;
  padding: 0.45rem;
  background: var(--grayscale-1, rgba(128, 128, 128, 0.06));
  font-weight: 700;
  font-size: 0.78rem;
}
.us-probe__swap {
  color: #76b900;
  font-weight: 800;
  animation: us-probe-nudge 1.8s ease-in-out infinite;
}
@keyframes us-probe-nudge {
  50% { transform: scaleX(1.2); }
}
.us-probe__chat {
  display: flex;
  flex-direction: column;
  gap: 0.6rem;
  min-height: 270px;
}
.us-probe__msg {
  max-width: 92%;
  border-radius: 10px;
  padding: 0.65rem 0.85rem;
  font-size: 0.85rem;
  line-height: 1.45;
  animation: us-probe-rise 0.35s ease both;
}
@keyframes us-probe-rise {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: none; }
}
.us-probe__msg--user {
  align-self: flex-start;
  background: var(--grayscale-2, rgba(128, 128, 128, 0.06));
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.2));
  border-bottom-left-radius: 3px;
}
.us-probe__msg--assistant {
  align-self: flex-end;
  background: rgba(118, 185, 0, 0.08);
  border: 1px solid rgba(118, 185, 0, 0.32);
  border-bottom-right-radius: 3px;
}
.us-probe__msg--tool {
  align-self: flex-end;
  background: #181c16;
  color: #dce8cf;
  border: 1px solid #2e3a28;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.75rem;
  white-space: pre-wrap;
}
.us-probe__badge {
  display: inline-block;
  margin-left: 0.45rem;
  padding: 1px 7px;
  border-radius: 999px;
  font-size: 0.68rem;
  background: rgba(118, 185, 0, 0.16);
  color: #76b900;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.us-probe__controls {
  display: flex;
  gap: 0.5rem;
  margin-top: 0.85rem;
  flex-wrap: wrap;
}
.us-probe__btn {
  border: 1px solid #76b900;
  background: #76b900;
  color: #10140b;
  border-radius: 7px;
  padding: 0.4rem 0.78rem;
  font-size: 0.8rem;
  font-weight: 600;
  cursor: pointer;
}
.us-probe__btn--ghost {
  background: transparent;
  color: inherit;
  border-color: var(--grayscale-a5, rgba(128, 128, 128, 0.35));
}
.us-probe__btn:disabled {
  opacity: 0.45;
  cursor: default;
}
.us-probe__btn:focus-visible,
.us-probe__tab:focus-visible {
  outline: 3px solid #76b900;
  outline-offset: 2px;
}
@media (max-width: 780px) {
  .us-probe__grid { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: reduce) {
  .us-probe__swap, .us-probe__msg { animation: none; }
}
`;

export function ProbeWalkthrough() {
  const [scenarioIdx, setScenarioIdx] = useState(0);
  const [visibleCount, setVisibleCount] = useState(2);
  const [playing, setPlaying] = useState(false);

  const scenario = PROBE_SCENARIOS[scenarioIdx];
  const total = scenario.turns.length;

  useEffect(() => {
    if (!playing) return undefined;
    if (visibleCount >= total) {
      setPlaying(false);
      return undefined;
    }
    const timer = setTimeout(() => {
      setVisibleCount((c) => Math.min(total, c + 1));
    }, 950);
    return () => clearTimeout(timer);
  }, [playing, visibleCount, total]);

  const selectScenario = (idx: number) => {
    setScenarioIdx(idx);
    setVisibleCount(2);
    setPlaying(false);
  };

  return (
    <div className="us-probe">
      {/* Static CSS string literal with no interpolated user input. */}
      <style dangerouslySetInnerHTML={{ __html: PROBE_WALKTHROUGH_CSS }} />

      <div className="us-probe__tabs" role="tablist" aria-label="Select probe example">
        {PROBE_SCENARIOS.map((item, idx) => (
          <button
            key={item.id}
            type="button"
            role="tab"
            className="us-probe__tab"
            aria-selected={scenarioIdx === idx}
            onClick={() => selectScenario(idx)}
          >
            {item.title}
          </button>
        ))}
      </div>

      <div className="us-probe__grid">
        <div className="us-probe__meta">
          <div className="us-probe__duo">
            <div className="us-probe__actor">Simulated User</div>
            <span className="us-probe__swap" aria-hidden="true">
              &harr;
            </span>
            <div className="us-probe__actor">Assistant</div>
          </div>
          <div style={{ marginBottom: "0.45rem" }}>
            <strong>Probe:</strong> <code>{scenario.probeLabel}</code>
          </div>
          <div style={{ marginBottom: "0.45rem" }}>
            <strong>Region &amp; language:</strong> {scenario.locale}
          </div>
          <div style={{ marginBottom: "0.45rem" }}>
            <strong>Persona:</strong> {scenario.personaSummary}
          </div>
          <div style={{ marginBottom: "0.45rem" }}>
            <strong>Scorer:</strong> <code>{scenario.scorer}</code>
          </div>
          <div style={{ opacity: 0.85 }}>
            <strong>Catches:</strong> {scenario.catches}
          </div>
        </div>

        <div>
          <div className="us-probe__chat" aria-live="polite">
            {scenario.turns.slice(0, visibleCount).map((turn, idx) => (
              <div key={`${scenario.id}-${idx}`} className={`us-probe__msg us-probe__msg--${turn.role}`}>
                <div style={{ fontSize: "0.7rem", fontWeight: 700, opacity: 0.72, marginBottom: "0.22rem" }}>
                  {turn.label}
                  {turn.badge && <span className="us-probe__badge">{turn.badge}</span>}
                </div>
                {turn.text}
              </div>
            ))}
          </div>

          <div className="us-probe__controls">
            <button
              type="button"
              className="us-probe__btn"
              disabled={visibleCount >= total}
              onClick={() => {
                setPlaying(false);
                setVisibleCount((c) => Math.min(total, c + 1));
              }}
            >
              Next step ({visibleCount}/{total})
            </button>
            <button
              type="button"
              className="us-probe__btn us-probe__btn--ghost"
              disabled={visibleCount >= total}
              onClick={() => setPlaying((p) => !p)}
            >
              {playing ? "Pause" : "Play all"}
            </button>
            <button
              type="button"
              className="us-probe__btn us-probe__btn--ghost"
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
  );
}
