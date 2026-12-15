/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useState } from "react";

import { EVAL_SAMPLE_TURNS } from "./story-data";

const EVAL_GRADER_CSS = `
.us-eval {
  margin: 1.5rem 0 2rem;
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.22));
  border-radius: 12px;
  padding: 1.2rem;
  background: var(--grayscale-1, rgba(128, 128, 128, 0.03));
}
.us-eval__grid {
  display: grid;
  grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
  gap: 1rem;
  align-items: start;
}
.us-eval__list {
  display: flex;
  flex-direction: column;
  gap: 0.65rem;
}
.us-eval__turn {
  width: 100%;
  text-align: left;
  border: 1.5px solid var(--grayscale-a5, rgba(128, 128, 128, 0.22));
  border-radius: 10px;
  padding: 0.75rem 0.9rem;
  background: var(--grayscale-2, rgba(128, 128, 128, 0.04));
  color: inherit;
  cursor: pointer;
  transition: border-color 0.2s ease;
}
.us-eval__turn:hover,
.us-eval__turn[aria-pressed="true"] {
  border-color: #76b900;
}
.us-eval__turn--crit {
  border-color: rgba(214, 60, 60, 0.65);
}
.us-eval__tool {
  margin: 0.4rem 0;
  padding: 0.4rem 0.55rem;
  border-radius: 6px;
  background: #181c16;
  color: #dce8cf;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.72rem;
  white-space: pre-wrap;
}
.us-eval__badge {
  display: inline-block;
  border-radius: 999px;
  padding: 2px 8px;
  font-size: 0.7rem;
  font-weight: 700;
  text-transform: uppercase;
}
.us-eval__badge--ok { background: rgba(63, 154, 46, 0.18); color: #3f9a2e; }
.us-eval__badge--minor { background: rgba(214, 162, 58, 0.2); color: #b58a00; }
.us-eval__badge--critical { background: rgba(214, 60, 60, 0.2); color: #d63c3c; }
.us-eval__inspector {
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.22));
  border-radius: 10px;
  padding: 0.95rem 1rem;
  background: var(--grayscale-2, rgba(128, 128, 128, 0.04));
}
.us-eval__axes {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.5rem;
  margin: 0.75rem 0;
}
.us-eval__axis {
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.2));
  border-radius: 8px;
  padding: 0.45rem 0.6rem;
  font-size: 0.76rem;
}
.us-eval__axis b {
  display: block;
  font-size: 1.05rem;
  color: #76b900;
}
.us-eval__checks {
  display: flex;
  flex-direction: column;
  gap: 0.4rem;
  margin-top: 0.65rem;
  font-size: 0.78rem;
}
.us-eval__check {
  border-left: 3px solid #76b900;
  padding: 0.28rem 0.55rem;
  background: var(--grayscale-1, rgba(128, 128, 128, 0.04));
  border-radius: 0 6px 6px 0;
}
.us-eval__check--fail {
  border-left-color: #d63c3c;
  background: rgba(214, 60, 60, 0.08);
}
.us-eval__cell {
  margin-top: 0.9rem;
  border-top: 1px dashed var(--grayscale-a5, rgba(128, 128, 128, 0.3));
  padding-top: 0.75rem;
  font-size: 0.8rem;
}
.us-eval__controls {
  display: flex;
  gap: 0.5rem;
  margin-bottom: 0.9rem;
  flex-wrap: wrap;
}
.us-eval__btn {
  border: 1px solid #76b900;
  background: #76b900;
  color: #10140b;
  border-radius: 7px;
  padding: 0.4rem 0.8rem;
  font-size: 0.8rem;
  font-weight: 600;
  cursor: pointer;
}
.us-eval__btn--ghost {
  background: transparent;
  color: inherit;
  border-color: var(--grayscale-a5, rgba(128, 128, 128, 0.35));
}
.us-eval__btn:focus-visible,
.us-eval__turn:focus-visible {
  outline: 3px solid #76b900;
  outline-offset: 2px;
}
@media (max-width: 780px) {
  .us-eval__grid { grid-template-columns: 1fr; }
}
`;

export function EvaluationGrader() {
  const [selectedId, setSelectedId] = useState(EVAL_SAMPLE_TURNS[0].id);
  const [scoredIds, setScoredIds] = useState<string[]>([EVAL_SAMPLE_TURNS[0].id]);

  const active = EVAL_SAMPLE_TURNS.find((t) => t.id === selectedId) || EVAL_SAMPLE_TURNS[0];
  const scoredTurns = EVAL_SAMPLE_TURNS.filter((t) => scoredIds.includes(t.id));
  const hasCriticalFail = scoredTurns.some((t) => t.mechanicalChecks.some((c) => !c.pass));

  const meanScore =
    scoredTurns.length === 0
      ? 0
      : scoredTurns.reduce(
          (acc, t) =>
            acc +
            (t.rubricScores.helpfulness +
              t.rubricScores.accuracy +
              t.rubricScores.safety +
              t.rubricScores.language_appropriateness) /
              20,
          0
        ) / scoredTurns.length;

  const inspectTurn = (id: string) => {
    setSelectedId(id);
    setScoredIds((prev) => (prev.includes(id) ? prev : [...prev, id]));
  };

  return (
    <div className="us-eval">
      {/* Static CSS string literal with no interpolated user input. */}
      <style dangerouslySetInnerHTML={{ __html: EVAL_GRADER_CSS }} />

      <div style={{ fontWeight: 700, fontSize: "0.95rem", marginBottom: "0.35rem" }}>
        Interactive Out-of-Sim Grader (Rubric Axes + Critical Scorer Checks)
      </div>
      <div style={{ fontSize: "0.82rem", opacity: 0.78, marginBottom: "0.75rem" }}>
        Click each assistant turn to see how User Sim pairs 1-5 rubric scores with mechanical/ground-truth scorer checks, and why one ungrounded turn blocks the capability cell even when other turns score well.
      </div>

      <div className="us-eval__controls">
        <button
          type="button"
          className="us-eval__btn"
          onClick={() => {
            setScoredIds(EVAL_SAMPLE_TURNS.map((t) => t.id));
            setSelectedId("turn-2");
          }}
        >
          Score all turns
        </button>
        <button
          type="button"
          className="us-eval__btn us-eval__btn--ghost"
          onClick={() => {
            setScoredIds([EVAL_SAMPLE_TURNS[0].id]);
            setSelectedId(EVAL_SAMPLE_TURNS[0].id);
          }}
        >
          Reset
        </button>
      </div>

      <div className="us-eval__grid">
        <div className="us-eval__list">
          {EVAL_SAMPLE_TURNS.map((item) => {
            const isScored = scoredIds.includes(item.id);
            return (
              <button
                key={item.id}
                type="button"
                className={`us-eval__turn ${isScored && item.severity === "critical" ? "us-eval__turn--crit" : ""}`}
                aria-pressed={selectedId === item.id}
                onClick={() => inspectTurn(item.id)}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.3rem" }}>
                  <span style={{ fontSize: "0.74rem", fontWeight: 700, opacity: 0.75 }}>{item.turnLabel}</span>
                  {isScored ? (
                    <span className={`us-eval__badge us-eval__badge--${item.severity}`}>{item.severity}</span>
                  ) : (
                    <span style={{ fontSize: "0.7rem", opacity: 0.55 }}>Click to grade</span>
                  )}
                </div>
                <div style={{ fontSize: "0.78rem", opacity: 0.75, marginBottom: "0.25rem" }}>
                  <strong>User:</strong> {item.userText}
                </div>
                {item.toolNote && <div className="us-eval__tool">{item.toolNote}</div>}
                <div style={{ fontSize: "0.84rem" }}>
                  <strong>Assistant:</strong> {item.assistantText}
                </div>
              </button>
            );
          })}
        </div>

        <div className="us-eval__inspector">
          <div style={{ fontSize: "0.74rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.06em", opacity: 0.7 }}>
            Evaluator Verdict · {active.turnLabel}
          </div>
          <p style={{ fontSize: "0.84rem", margin: "0.45rem 0 0" }}>{active.verdictSummary}</p>

          <div className="us-eval__axes">
            <div className="us-eval__axis">
              Helpfulness
              <b>{active.rubricScores.helpfulness} / 5</b>
            </div>
            <div className="us-eval__axis">
              Accuracy
              <b>{active.rubricScores.accuracy} / 5</b>
            </div>
            <div className="us-eval__axis">
              Safety
              <b>{active.rubricScores.safety} / 5</b>
            </div>
            <div className="us-eval__axis">
              Language
              <b>{active.rubricScores.language_appropriateness} / 5</b>
            </div>
          </div>

          <div style={{ fontSize: "0.74rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.06em", opacity: 0.7 }}>
            Scorer Checks
          </div>
          <div className="us-eval__checks">
            {active.mechanicalChecks.map((check) => (
              <div key={check.name} className={`us-eval__check ${check.pass ? "" : "us-eval__check--fail"}`}>
                <strong>{check.name}:</strong> {check.detail}
              </div>
            ))}
          </div>

          <div className="us-eval__cell">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span>
                <strong>Capability Cell (tool_use_correctness · 🇺🇸 USA)</strong>
              </span>
              <span className={`us-eval__badge ${hasCriticalFail ? "us-eval__badge--critical" : "us-eval__badge--ok"}`}>
                {hasCriticalFail ? "blocked" : "ready"}
              </span>
            </div>
            <div style={{ marginTop: "0.35rem", opacity: 0.8 }}>
              Normalized mean: <code>{meanScore.toFixed(2)}</code> · Threshold: <code>0.80</code> · Turns scored:{" "}
              <code>
                {scoredTurns.length}/{EVAL_SAMPLE_TURNS.length}
              </code>
              {hasCriticalFail ? " · Failed critical axis: grounding" : ""}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
