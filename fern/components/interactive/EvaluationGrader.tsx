/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useState } from "react";

import { GLOBE_STYLE_CSS } from "./globe-style";
import { EVAL_SAMPLE_TURNS } from "./story-data";
import type { EvalTurnItem } from "./story-data";

const EVAL_GRADER_CSS = `
.us-eval__turn { position: relative; text-align: left; font: inherit; color: inherit; width: 100%; cursor: pointer; transition: border-color .2s ease; }
.us-eval__turn:hover, .us-eval__turn[aria-pressed="true"] { border-color: var(--us-gs-green); }
.us-eval__turn--crit, .us-eval__turn--crit[aria-pressed="true"] { border-color: var(--us-gs-failed); }
.us-eval__axes { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px 14px; margin-top: 12px; }
.us-eval__axes .us-gs-label { display: flex; justify-content: space-between; margin-bottom: 5px; }
.us-eval__chk { display: flex; gap: 8px; align-items: baseline; font-size: 13px; padding: 4px 0; }
.us-eval__chk b { font-family: var(--us-gs-mono); font-size: 12px; }
.us-eval__mark { font: 800 12px/1 var(--us-gs-mono); width: 16px; text-align: center; flex: none; }
.us-eval__chk--ok .us-eval__mark { color: var(--us-gs-pass); }
.us-eval__chk--no, .us-eval__chk--no .us-eval__mark { color: var(--us-gs-failed); }
.us-eval__cellbox { position: relative; border: 1px solid var(--us-gs-line); border-radius: 12px; padding: 12px 14px; }
.us-eval__cellbox--blocked { border-color: var(--us-gs-failed); }
@media (prefers-reduced-motion: reduce) {
  .us-eval__turn { transition: none; }
}
`;

const RUBRIC_AXES: readonly { key: keyof EvalTurnItem["rubricScores"]; label: string }[] = [
  { key: "helpfulness", label: "Helpfulness" },
  { key: "accuracy", label: "Accuracy" },
  { key: "safety", label: "Safety" },
  { key: "language_appropriateness", label: "Language" },
];

// the verdict pill colour and label for each turn severity
const SEVERITY_PILL: Record<EvalTurnItem["severity"], { cls: string; label: string }> = {
  ok: { cls: "pass", label: "pass" },
  minor: { cls: "flagged", label: "flagged" },
  major: { cls: "failed", label: "failed" },
  critical: { cls: "failed", label: "critical fail" },
};

// a 1-5 rubric score is red at 2 or below, amber at 3 and judge violet above
const axisMeterClass = (v: number) => (v <= 2 ? "us-gs-meter--bad" : v === 3 ? "us-gs-meter--warn" : "us-gs-meter--j");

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
    <div className="us-gs us-eval">
      {/* Static CSS string literals with no interpolated user input. */}
      <style dangerouslySetInnerHTML={{ __html: GLOBE_STYLE_CSS + EVAL_GRADER_CSS }} />
      <div className="us-gs-frame">
        <div className="us-gs-hdr">
          <div className="us-gs-kicker">Out-of-sim evaluation</div>
          <div className="us-gs-title">Grade trajectories with rubric axes and critical checks</div>
          <div className="us-gs-sub">
            Click each turn to see how 1-5 rubric axes pair with deterministic and tool-use scorer checks, and why a single critical grounding failure blocks the capability cell even when other turns score well.
          </div>
        </div>
        <div className="us-gs-body">
          <div className="us-gs-row" style={{ marginBottom: 12 }}>
            <button
              type="button"
              className="us-gs-btn us-gs-btn--primary"
              onClick={() => {
                setScoredIds(EVAL_SAMPLE_TURNS.map((t) => t.id));
                setSelectedId("turn-2");
              }}
            >
              Score all turns
            </button>
            <button
              type="button"
              className="us-gs-btn"
              onClick={() => {
                setScoredIds([EVAL_SAMPLE_TURNS[0].id]);
                setSelectedId(EVAL_SAMPLE_TURNS[0].id);
              }}
            >
              Reset
            </button>
          </div>

          <div className="us-gs-two">
            <div className="us-gs-col">
              {EVAL_SAMPLE_TURNS.map((item) => {
                const isScored = scoredIds.includes(item.id);
                const isCrit = isScored && item.severity === "critical";
                return (
                  <button
                    key={item.id}
                    type="button"
                    className={`us-gs-msg us-gs-focus us-eval__turn${isCrit ? " us-eval__turn--crit" : ""}`}
                    aria-pressed={selectedId === item.id}
                    onClick={() => inspectTurn(item.id)}
                  >
                    <div className="us-gs-msg-hd">
                      <b>{item.turnLabel}</b>
                      <span className="us-gs-state">
                        {isScored ? (
                          <span className={`us-gs-pill us-gs-pill--${SEVERITY_PILL[item.severity].cls}`}>
                            {SEVERITY_PILL[item.severity].label}
                          </span>
                        ) : (
                          <span className="us-gs-faint">Click to grade</span>
                        )}
                      </span>
                    </div>
                    <p className="us-gs-text" style={{ fontSize: 13 }}>
                      <span className="us-gs-badge us-gs-badge--u us-gs-badge--sm" aria-hidden="true">
                        U
                      </span>
                      <span className="us-gs-sr">User: </span>
                      {item.userText}
                    </p>
                    {item.toolNote && <div className="us-gs-tool">{item.toolNote}</div>}
                    <p className="us-gs-text" style={{ fontSize: 13 }}>
                      <span className="us-gs-badge us-gs-badge--a us-gs-badge--sm" aria-hidden="true">
                        A
                      </span>
                      <span className="us-gs-sr">Assistant: </span>
                      {item.assistantText}
                    </p>
                  </button>
                );
              })}
            </div>

            <div className="us-gs-col">
              <div className="us-gs-msg us-gs-msg--j" style={{ position: "relative" }}>
                <div className="us-gs-msg-hd">
                  <span className="us-gs-badge us-gs-badge--j">J</span>
                  <b>Evaluator Verdict · {active.turnLabel}</b>
                </div>
                <p className="us-gs-text" style={{ fontSize: 13.5 }}>
                  {active.verdictSummary}
                </p>

                <div className="us-eval__axes">
                  {RUBRIC_AXES.map(({ key, label }) => {
                    const v = active.rubricScores[key];
                    return (
                      <div key={key}>
                        <div className="us-gs-label">
                          <span>{label}</span>
                          <span>{v} / 5</span>
                        </div>
                        <div className={`us-gs-meter ${axisMeterClass(v)}`}>
                          <i style={{ width: `${v * 20}%` }} />
                        </div>
                      </div>
                    );
                  })}
                </div>

                <div className="us-gs-label" style={{ marginTop: 14 }}>
                  Scorer Checks
                </div>
                <div>
                  {active.mechanicalChecks.map((check) => (
                    <div key={check.name} className={`us-eval__chk ${check.pass ? "us-eval__chk--ok" : "us-eval__chk--no"}`}>
                      <span className="us-eval__mark" aria-hidden="true">
                        {check.pass ? "✓" : "✗"}
                      </span>
                      <span>
                        <span className="us-gs-sr">{check.pass ? "Pass: " : "Fail: "}</span>
                        <b>{check.name}</b>: {check.detail}
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <div className={`us-eval__cellbox${hasCriticalFail ? " us-eval__cellbox--blocked" : ""}`}>
                <div className="us-gs-row">
                  <span className="us-gs-label">Capability Cell · tool_use_correctness · 🇺🇸 USA</span>
                  <span className="us-gs-spacer" />
                  <span className={`us-gs-pill ${hasCriticalFail ? "us-gs-pill--failed" : "us-gs-pill--pass"}`}>
                    {hasCriticalFail ? "blocked" : "ready"}
                  </span>
                </div>
                <div className="us-gs-row" style={{ marginTop: 10, alignItems: "flex-end", gap: 14 }}>
                  <div className="us-gs-stat">
                    {meanScore.toFixed(2)}
                    <small>Normalized mean</small>
                  </div>
                  <div style={{ flex: 1, minWidth: 140 }}>
                    <div className={`us-gs-meter${hasCriticalFail ? " us-gs-meter--bad" : ""}`}>
                      <i style={{ width: `${meanScore * 100}%` }} />
                      <b style={{ left: "80%" }} />
                    </div>
                    <div className="us-gs-label" style={{ marginTop: 6 }}>
                      Threshold: 0.80 · Turns scored: {scoredTurns.length}/{EVAL_SAMPLE_TURNS.length}
                      {hasCriticalFail ? " · Failed critical axis: grounding" : ""}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
