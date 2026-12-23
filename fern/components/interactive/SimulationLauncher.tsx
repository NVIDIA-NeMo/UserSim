/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { Fragment, useEffect, useRef, useState } from "react";

import { GLOBE_STYLE_CSS } from "./globe-style";
import { SHIPPED_LOCALES } from "./story-data";
import type { LocaleCode } from "./story-data";

const PROBE_CHOICES = [
  { id: "tool_calling", label: "tool_calling", scorer: "tool_use" },
  { id: "financial_services", label: "financial_services", scorer: "financial_services" },
  { id: "sov_ai_facts", label: "sov_ai_facts", scorer: "sov_ai_facts" },
  { id: "safety_chat_pressure", label: "safety_chat_pressure", scorer: "safety_chat_pressure" },
  { id: "identity_disclosure", label: "identity_disclosure", scorer: "identity_disclosure" },
] as const;

// one square per trajectory, lit as the preview completes rows
const SIM_LAUNCHER_CSS = `
.us-launch__dots { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 10px; }
.us-launch__dots i { width: 9px; height: 9px; border-radius: 2px; background: var(--us-gs-line); transition: background .2s; }
.us-launch__dots i.us-launch__dot--on { background: var(--us-gs-u); }
.us-launch__status { font-size: 12px; }
@media (prefers-reduced-motion: reduce) {
  .us-launch__dots i { transition: none; }
}
`;

const PIPELINE_STAGES = ["Sample Personas", "User Turn + Gate", "Model / Agent + Tools", "Parquet Store", "Out-of-Sim Eval"];
const FINANCE_UNSUPPORTED_LOCALES: ReadonlySet<LocaleCode> = new Set(["en_SG", "pt_BR"]);

// read only from event handlers, never during render, so the first render stays SSR-deterministic
const prefersReducedMotion = () =>
  typeof window !== "undefined" && typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

export function SimulationLauncher() {
  const [locale, setLocale] = useState<LocaleCode>("en_US");
  const [probe, setProbe] = useState<string>("tool_calling");
  const [numRows, setNumRows] = useState<number>(30);
  const [maxTurns, setMaxTurns] = useState<number>(6);
  const [curateSdg, setCurateSdg] = useState<boolean>(false);
  const [abReplay, setAbReplay] = useState<boolean>(false);
  const [useSlurm, setUseSlurm] = useState<boolean>(false);
  const [running, setRunning] = useState<boolean>(false);
  const [completed, setCompleted] = useState<number>(0);
  const [copied, setCopied] = useState<boolean>(false);
  const copyTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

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

  // the "Copied commands" reset must not fire after unmount
  useEffect(
    () => () => {
      if (copyTimer.current) clearTimeout(copyTimer.current);
    },
    []
  );

  const pct = numRows > 0 ? Math.round((completed / numRows) * 100) : 0;
  const activeStage = !running && completed === 0 ? -1 : completed >= numRows ? 4 : Math.min(3, Math.floor((pct / 100) * 4));
  const allStagesDone = activeStage === 4;

  const selectBlock = curateSdg
    ? [
        ``,
        `# 4. Curate passing trajectories for SFT / post-training (offline)`,
        `usersim select --trajectories output/trajectories --evaluations output/evaluations \\`,
        `  --profile strict --stratify-by locale,probe_family --out output/curated`,
      ]
    : [];

  const slurmFlags = useSlurm ? ` --slurm-config slurm_run.yaml --wait` : ``;

  const commandText = abReplay
    ? [
        `# 1. Materialize identical personas and probe inputs offline`,
        `usersim simulate --locale ${locale} --num-rows ${numRows} --max-turns ${maxTurns} \\`,
        `  --probe-mix "${probe}=1.0" --materialize-inputs --out rows.jsonl`,
        ``,
        `# 2. Run both candidate models over the exact same rows (paired on input_id)`,
        `usersim simulate --inputs rows.jsonl --models assistant_a.toml${slurmFlags} --out output/trajectories`,
        `usersim simulate --inputs rows.jsonl --models assistant_b.toml${slurmFlags} --out output/trajectories`,
        ``,
        `# 3. Score out of sim and build the capability dashboard`,
        `usersim eval --trajectories output/trajectories${slurmFlags} --out output/evaluations --scorers auto`,
        `usersim report --trajectories output/trajectories --evaluations output/evaluations --out output/report/`,
        ...selectBlock,
      ].join("\n")
    : [
        `# 1. Simulate multi-turn trajectories${useSlurm ? " across parallel Slurm GPU shards" : ""}`,
        `usersim simulate --locale ${locale} --num-rows ${numRows} --max-turns ${maxTurns} \\`,
        `  --probe-mix "${probe}=1.0"${slurmFlags} --out output/trajectories`,
        ``,
        `# 2. Score out of sim (rubric judge + rule-based + probe default_scorers)`,
        `usersim eval --trajectories output/trajectories${slurmFlags} --out output/evaluations --scorers auto`,
        ``,
        `# 3. Render the offline capability dashboard`,
        `usersim report --trajectories output/trajectories --evaluations output/evaluations --out output/report/`,
        ...selectBlock,
      ].join("\n");

  // The terminal shows a "$" prompt before each command; the copied text stays plain so it pastes into a shell.
  const termLines = commandText.split("\n");

  const handleCopy = () => {
    if (typeof navigator !== "undefined" && navigator.clipboard) {
      navigator.clipboard.writeText(commandText).then(
        () => {
          setCopied(true);
          if (copyTimer.current) clearTimeout(copyTimer.current);
          copyTimer.current = setTimeout(() => setCopied(false), 1600);
        },
        () => {}
      );
    }
  };

  const resetPreview = () => {
    setCompleted(0);
    setRunning(false);
  };

  const startPreview = () => {
    if (prefersReducedMotion()) {
      setRunning(false);
      setCompleted(numRows);
      return;
    }
    setCompleted(0);
    setRunning(true);
  };

  return (
    <div className="us-gs us-launch">
      {/* Static CSS string literals with no interpolated user input. */}
      <style dangerouslySetInnerHTML={{ __html: GLOBE_STYLE_CSS + SIM_LAUNCHER_CSS }} />
      <div className="us-gs-frame">
        <div className="us-gs-hdr">
          <div className="us-gs-kicker">CLI workflow builder</div>
          <div className="us-gs-title">Configure a simulation and build copy-pasteable commands</div>
          <div className="us-gs-sub">Choose who to simulate and for how long; the pipeline preview shows what each command does.</div>
        </div>
        <div className="us-gs-body">
          <div className="us-gs-fields">
            <label htmlFor="us-sim-locale">
              <span className="us-gs-label">Locale</span>
              <select
                id="us-sim-locale"
                value={locale}
                onChange={(e) => {
                  const nextLocale = e.target.value as LocaleCode;
                  setLocale(nextLocale);
                  if (probe === "financial_services" && FINANCE_UNSUPPORTED_LOCALES.has(nextLocale)) {
                    setProbe("tool_calling");
                  }
                  resetPreview();
                }}
              >
                {SHIPPED_LOCALES.map((loc) => (
                  <option key={loc.code} value={loc.code}>
                    {loc.flag} {loc.shortLabel} ({loc.code})
                  </option>
                ))}
              </select>
            </label>

            <label htmlFor="us-sim-probe">
              <span className="us-gs-label">Probe</span>
              <select
                id="us-sim-probe"
                value={probe}
                onChange={(e) => {
                  setProbe(e.target.value);
                  resetPreview();
                }}
              >
                {PROBE_CHOICES.map((p) => {
                  const disabled = p.id === "financial_services" && FINANCE_UNSUPPORTED_LOCALES.has(locale);
                  return (
                    <option key={p.id} value={p.id} disabled={disabled}>
                      {disabled ? `${p.label} (no ${locale} bank yet)` : p.label}
                    </option>
                  );
                })}
              </select>
            </label>

            <label htmlFor="us-sim-rows">
              <span className="us-gs-label">Users (--num-rows)</span>
              <select
                id="us-sim-rows"
                value={numRows}
                onChange={(e) => {
                  setNumRows(Number(e.target.value));
                  resetPreview();
                }}
              >
                <option value={10}>10 rows (smoke)</option>
                <option value={30}>30 rows (standard)</option>
                <option value={100}>100 rows (benchmark)</option>
              </select>
            </label>

            <label htmlFor="us-sim-turns">
              <span className="us-gs-label">Max turns</span>
              <select
                id="us-sim-turns"
                value={maxTurns}
                onChange={(e) => {
                  setMaxTurns(Number(e.target.value));
                  resetPreview();
                }}
              >
                <option value={3}>3 turns</option>
                <option value={6}>6 turns</option>
                <option value={8}>8 turns</option>
              </select>
            </label>
          </div>

          <div className="us-gs-checks" style={{ margin: "12px 0" }}>
            <label>
              <input type="checkbox" checked={abReplay} onChange={(e) => setAbReplay(e.target.checked)} />
              <span>
                Controlled A/B replay (<span className="us-gs-mono">--materialize-inputs</span> / <span className="us-gs-mono">--inputs</span>)
              </span>
            </label>
            <label>
              <input type="checkbox" checked={curateSdg} onChange={(e) => setCurateSdg(e.target.checked)} />
              <span>
                Curate synthetic training data (<span className="us-gs-mono">usersim select --profile strict</span>)
              </span>
            </label>
            <label>
              <input type="checkbox" checked={useSlurm} onChange={(e) => setUseSlurm(e.target.checked)} />
              <span>
                Scale on Slurm (<span className="us-gs-mono">--slurm-config slurm_run.yaml --wait</span>)
              </span>
            </label>
          </div>

          <div className="us-gs-row" style={{ marginBottom: 12 }}>
            <button type="button" className="us-gs-btn us-gs-btn--primary" onClick={startPreview}>
              {running ? "Simulating…" : completed >= numRows ? "Replay animation" : "Preview pipeline run"}
            </button>
            <button type="button" className="us-gs-btn" onClick={handleCopy}>
              {copied ? "Copied commands" : "Copy CLI commands"}
            </button>
            <span className="us-gs-spacer" />
            <span className="us-gs-mono us-gs-dim us-launch__status">
              {completed}/{numRows} trajectories · {locale} · {probe}
            </span>
          </div>

          <div
            className="us-launch__dots"
            role="progressbar"
            aria-label="Trajectories completed"
            aria-valuenow={pct}
            aria-valuemin={0}
            aria-valuemax={100}
          >
            {Array.from({ length: numRows }, (_, i) => (
              <i key={i} className={i < completed ? "us-launch__dot--on" : undefined} />
            ))}
          </div>

          <div className="us-gs-steps" style={{ marginBottom: 12 }}>
            {PIPELINE_STAGES.map((stage, idx) => {
              const current = idx === activeStage && !allStagesDone;
              const state = allStagesDone || idx < activeStage ? " us-gs-step--done" : current ? " us-gs-step--on" : "";
              return (
                <div key={stage} className={`us-gs-step${state}`} aria-current={current ? "step" : undefined}>
                  <span className="us-gs-label">{idx + 1}.</span>
                  {stage}
                </div>
              );
            })}
          </div>

          <pre className="us-gs-term">
            {termLines.map((line, i) => (
              <Fragment key={i}>
                {i > 0 && "\n"}
                {line.startsWith("#") ? (
                  <span className="us-gs-c">{line}</span>
                ) : line.startsWith("usersim ") ? (
                  <>
                    <span className="us-gs-p">$</span> {line}
                  </>
                ) : (
                  line
                )}
              </Fragment>
            ))}
          </pre>
        </div>
      </div>
    </div>
  );
}
