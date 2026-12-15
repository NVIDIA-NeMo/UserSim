/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useState } from "react";

import { SHIPPED_LOCALES } from "./story-data";
import type { LocaleCode } from "./story-data";

const PROBE_CHOICES = [
  { id: "tool_calling", label: "tool_calling", scorer: "tool_use" },
  { id: "financial_services", label: "financial_services", scorer: "financial_services" },
  { id: "sov_ai_facts", label: "sov_ai_facts", scorer: "sov_ai_facts" },
  { id: "safety_chat_pressure", label: "safety_chat_pressure", scorer: "safety_chat_pressure" },
  { id: "identity_disclosure", label: "identity_disclosure", scorer: "identity_disclosure" },
] as const;

const SIM_LAUNCHER_CSS = `
.us-sim {
  margin: 1.5rem 0 2rem;
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.22));
  border-radius: 12px;
  padding: 1.2rem;
  background: var(--grayscale-1, rgba(128, 128, 128, 0.03));
}
.us-sim__cfg {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.75rem;
  margin-bottom: 1rem;
}
.us-sim__box {
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.2));
  border-radius: 9px;
  padding: 0.65rem 0.75rem;
  background: var(--grayscale-2, rgba(128, 128, 128, 0.04));
  font-size: 0.78rem;
}
.us-sim__box label {
  display: block;
  font-size: 0.7rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  opacity: 0.7;
  margin-bottom: 0.35rem;
}
.us-sim__select {
  width: 100%;
  padding: 0.35rem 0.45rem;
  border-radius: 6px;
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.35));
  background: var(--grayscale-1, transparent);
  color: inherit;
  font-size: 0.8rem;
}
.us-sim__toggles {
  display: flex;
  gap: 1rem;
  flex-wrap: wrap;
  margin-bottom: 0.9rem;
  font-size: 0.82rem;
}
.us-sim__toggles label {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  cursor: pointer;
}
.us-sim__arena {
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.22));
  border-radius: 10px;
  padding: 0.9rem 1rem;
  background: var(--grayscale-2, rgba(128, 128, 128, 0.04));
  margin-bottom: 0.95rem;
}
.us-sim__lanes {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.5rem;
  margin: 0.75rem 0;
}
.us-sim__lane {
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.2));
  border-radius: 8px;
  padding: 0.5rem;
  text-align: center;
  font-size: 0.74rem;
  transition: border-color 0.25s ease, background-color 0.25s ease;
}
.us-sim__lane--active {
  border-color: #76b900;
  background: rgba(118, 185, 0, 0.14);
}
.us-sim__bar {
  height: 8px;
  border-radius: 4px;
  background: var(--grayscale-a5, rgba(128, 128, 128, 0.22));
  overflow: hidden;
  margin: 0.5rem 0;
}
.us-sim__bar span {
  display: block;
  height: 100%;
  background: #76b900;
  transition: width 0.25s linear;
}
.us-sim__term {
  position: relative;
  border-radius: 10px;
  background: #181c16;
  color: #dce8cf;
  padding: 0.9rem 1rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.78rem;
  line-height: 1.55;
  overflow-x: auto;
  white-space: pre;
}
.us-sim__actions {
  display: flex;
  gap: 0.55rem;
  align-items: center;
  flex-wrap: wrap;
  margin-bottom: 0.75rem;
}
.us-sim__btn {
  border: 1px solid #76b900;
  background: #76b900;
  color: #10140b;
  border-radius: 7px;
  padding: 0.42rem 0.85rem;
  font-size: 0.8rem;
  font-weight: 600;
  cursor: pointer;
}
.us-sim__btn--ghost {
  background: transparent;
  color: inherit;
  border-color: var(--grayscale-a5, rgba(128, 128, 128, 0.35));
}
@media (max-width: 780px) {
  .us-sim__cfg { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .us-sim__lanes { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (prefers-reduced-motion: reduce) {
  .us-sim__bar span, .us-sim__lane { transition: none; }
}
`;

const PIPELINE_STAGES = ["Sample Personas", "User Turn + Gate", "Assistant + Tools", "Parquet Store", "Out-of-Sim Eval"];

export function SimulationLauncher() {
  const [locale, setLocale] = useState<LocaleCode>("en_US");
  const [probe, setProbe] = useState<string>("tool_calling");
  const [numRows, setNumRows] = useState<number>(30);
  const [maxTurns, setMaxTurns] = useState<number>(6);
  const [noAssistantJudge, setNoAssistantJudge] = useState<boolean>(false);
  const [abReplay, setAbReplay] = useState<boolean>(false);
  const [running, setRunning] = useState<boolean>(false);
  const [completed, setCompleted] = useState<number>(0);
  const [copied, setCopied] = useState<boolean>(false);

  useEffect(() => {
    if (!running) return undefined;
    if (completed >= numRows) {
      setRunning(false);
      return undefined;
    }
    const step = Math.max(1, Math.ceil(numRows / 12));
    const timer = setTimeout(() => {
      setCompleted((c) => Math.min(numRows, c + step));
    }, 180);
    return () => clearTimeout(timer);
  }, [running, completed, numRows]);

  const pct = numRows > 0 ? Math.round((completed / numRows) * 100) : 0;
  const activeStage = !running && completed === 0 ? -1 : completed >= numRows ? 4 : Math.min(3, Math.floor((pct / 100) * 4));

  const judgeFlag = noAssistantJudge ? " \\\n  --no-assistant-judge" : "";
  const commandText = abReplay
    ? [
        `# 1. Materialize identical personas and probe inputs offline`,
        `usersim simulate --locale ${locale} --num-rows ${numRows} --max-turns ${maxTurns} \\`,
        `  --probe-mix "${probe}=1.0" --materialize-inputs --out rows.jsonl`,
        ``,
        `# 2. Run both candidate models over the exact same rows (paired on input_id)`,
        `usersim simulate --inputs rows.jsonl --models assistant_a.toml${judgeFlag} --out output/trajectories`,
        `usersim simulate --inputs rows.jsonl --models assistant_b.toml${judgeFlag} --out output/trajectories`,
        ``,
        `# 3. Score out of sim and build the capability dashboard`,
        `usersim eval --trajectories output/trajectories --out output/evaluations --scorers auto`,
        `usersim report --trajectories output/trajectories --evaluations output/evaluations --out output/report/`,
      ].join("\n")
    : [
        `# 1. Simulate multi-turn trajectories`,
        `usersim simulate --locale ${locale} --num-rows ${numRows} --max-turns ${maxTurns} \\`,
        `  --probe-mix "${probe}=1.0"${judgeFlag} --out output/trajectories`,
        ``,
        `# 2. Score out of sim (rubric judge + rule-based + probe default_scorers)`,
        `usersim eval --trajectories output/trajectories --out output/evaluations --scorers auto`,
        ``,
        `# 3. Render the offline capability dashboard`,
        `usersim report --trajectories output/trajectories --evaluations output/evaluations --out output/report/`,
      ].join("\n");

  const handleCopy = () => {
    if (typeof navigator !== "undefined" && navigator.clipboard) {
      navigator.clipboard.writeText(commandText).then(
        () => {
          setCopied(true);
          setTimeout(() => setCopied(false), 1600);
        },
        () => {}
      );
    }
  };

  return (
    <div className="us-sim">
      {/* Static CSS string literal with no interpolated user input. */}
      <style dangerouslySetInnerHTML={{ __html: SIM_LAUNCHER_CSS }} />

      <div style={{ fontWeight: 700, fontSize: "0.95rem", marginBottom: "0.75rem" }}>
        Interactive Run Configurator &amp; Command Builder
      </div>

      <div className="us-sim__cfg">
        <div className="us-sim__box">
          <label htmlFor="us-sim-locale">Locale</label>
          <select
            id="us-sim-locale"
            className="us-sim__select"
            value={locale}
            onChange={(e) => {
              setLocale(e.target.value as LocaleCode);
              setCompleted(0);
              setRunning(false);
            }}
          >
            {SHIPPED_LOCALES.map((loc) => (
              <option key={loc.code} value={loc.code}>
                {loc.flag} {loc.shortLabel} ({loc.code})
              </option>
            ))}
          </select>
        </div>

        <div className="us-sim__box">
          <label htmlFor="us-sim-probe">Probe</label>
          <select
            id="us-sim-probe"
            className="us-sim__select"
            value={probe}
            onChange={(e) => {
              setProbe(e.target.value);
              setCompleted(0);
              setRunning(false);
            }}
          >
            {PROBE_CHOICES.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
          </select>
        </div>

        <div className="us-sim__box">
          <label htmlFor="us-sim-rows">Users (--num-rows)</label>
          <select
            id="us-sim-rows"
            className="us-sim__select"
            value={numRows}
            onChange={(e) => {
              setNumRows(Number(e.target.value));
              setCompleted(0);
              setRunning(false);
            }}
          >
            <option value={10}>10 rows (smoke)</option>
            <option value={30}>30 rows (standard)</option>
            <option value={100}>100 rows (benchmark)</option>
          </select>
        </div>

        <div className="us-sim__box">
          <label htmlFor="us-sim-turns">Max turns</label>
          <select
            id="us-sim-turns"
            className="us-sim__select"
            value={maxTurns}
            onChange={(e) => {
              setMaxTurns(Number(e.target.value));
              setCompleted(0);
              setRunning(false);
            }}
          >
            <option value={3}>3 turns</option>
            <option value={6}>6 turns</option>
            <option value={8}>8 turns</option>
          </select>
        </div>
      </div>

      <div className="us-sim__toggles">
        <label>
          <input type="checkbox" checked={abReplay} onChange={(e) => setAbReplay(e.target.checked)} />
          Controlled A/B replay (<code>--materialize-inputs</code> / <code>--inputs</code>)
        </label>
        <label>
          <input type="checkbox" checked={noAssistantJudge} onChange={(e) => setNoAssistantJudge(e.target.checked)} />
          Fast rollout mode (<code>--no-assistant-judge</code>)
        </label>
      </div>

      <div className="us-sim__arena">
        <div className="us-sim__actions">
          <button
            type="button"
            className="us-sim__btn"
            onClick={() => {
              setCompleted(0);
              setRunning(true);
            }}
          >
            {running ? "Simulating..." : completed >= numRows ? "Replay animation" : "Preview pipeline run"}
          </button>
          <button type="button" className="us-sim__btn us-sim__btn--ghost" onClick={handleCopy}>
            {copied ? "Copied commands" : "Copy CLI commands"}
          </button>
          <span style={{ fontSize: "0.78rem", opacity: 0.78, fontFamily: "ui-monospace, monospace" }}>
            {completed}/{numRows} trajectories · {locale} · {probe}
          </span>
        </div>

        <div className="us-sim__bar" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
          <span style={{ width: `${pct}%` }} />
        </div>

        <div className="us-sim__lanes">
          {PIPELINE_STAGES.map((stage, idx) => (
            <div key={stage} className={`us-sim__lane ${idx <= activeStage ? "us-sim__lane--active" : ""}`}>
              <strong>{idx + 1}.</strong> {stage}
            </div>
          ))}
        </div>
      </div>

      <pre className="us-sim__term">{commandText}</pre>
    </div>
  );
}
