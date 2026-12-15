/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useState } from "react";

type TrainingMode = "sft" | "dpo" | "grpo";

const MODE_COPY: Record<
  TrainingMode,
  { title: string; summary: string; command: string; keptNote: string }
> = {
  sft: {
    title: "SFT · Curate High-Quality Trajectories Offline",
    summary:
      "Filter evaluated trajectories with usersim select --profile strict so only completed, high-scoring, simulator-healthy conversations enter supervised fine-tuning.",
    command:
      "usersim select --trajectories output/trajectories --evaluations output/evaluations --profile strict --stratify-by locale,probe_family --holdout-fraction 0.1 --out output/curated_sft",
    keptNote: "Exports Parquet with selection_passed, selection_quality_score, selection_split, and funnel manifest.",
  },
  dpo: {
    title: "DPO · Build Preference Pairs on Identical Inputs",
    summary:
      "Run two models or sampling temperatures over the exact same materialized rows (--inputs), score both with usersim eval, and pair chosen vs. rejected responses by input_id.",
    command:
      "usersim simulate --inputs rows.jsonl --models candidate_a.toml --out output/trajectories\nusersim simulate --inputs rows.jsonl --models candidate_b.toml --out output/trajectories",
    keptNote: "Both runs retain input_id so preference pairs align deterministically on the identical persona and task.",
  },
  grpo: {
    title: "GRPO / RL · Train Online in NeMo Gym",
    summary:
      "Nothing to collect offline first. NeMo Gym drives User Sim directly through ProbeEpisodeRuntime, stepping the exact native probe loop and turning scorer verdicts into per-episode rewards.",
    command:
      "# Uses the native nemo_user_sim environment in NVIDIA-NeMo/Gym\n# Assistant tokens receive reward while user and tool tokens stay masked",
    keptNote: "Same turn gates, tool execution, and scoring logic used in offline evaluation with zero harness drift.",
  },
};

const TRAINING_LAB_CSS = `
.us-train {
  margin: 1.5rem 0 2rem;
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.22));
  border-radius: 12px;
  padding: 1.2rem;
  background: var(--grayscale-1, rgba(128, 128, 128, 0.03));
}
.us-train__tabs {
  display: flex;
  gap: 0.45rem;
  flex-wrap: wrap;
  margin-bottom: 1rem;
}
.us-train__tab {
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.25));
  background: transparent;
  color: inherit;
  border-radius: 8px;
  padding: 0.42rem 0.85rem;
  font-size: 0.82rem;
  font-weight: 700;
  cursor: pointer;
}
.us-train__tab[aria-selected="true"] {
  background: #76b900;
  border-color: #76b900;
  color: #10140b;
}
.us-train__mode {
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.2));
  border-radius: 10px;
  padding: 0.9rem 1rem;
  background: var(--grayscale-2, rgba(128, 128, 128, 0.04));
  margin-bottom: 1rem;
}
.us-train__cmd {
  margin: 0.65rem 0 0.45rem;
  padding: 0.7rem 0.85rem;
  border-radius: 8px;
  background: #181c16;
  color: #dce8cf;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.75rem;
  overflow-x: auto;
  white-space: pre;
}
.us-train__grid {
  display: grid;
  grid-template-columns: minmax(0, 1.1fr) minmax(0, 0.9fr);
  gap: 1rem;
  align-items: center;
}
.us-train__slider {
  display: grid;
  grid-template-columns: 112px 1fr 42px;
  gap: 0.6rem;
  align-items: center;
  font-size: 0.82rem;
  margin-bottom: 0.55rem;
}
.us-train__slider input {
  width: 100%;
  accent-color: #76b900;
}
.us-train__reward {
  border: 1.5px solid #76b900;
  border-radius: 10px;
  padding: 0.95rem 1rem;
  background: var(--grayscale-2, rgba(128, 128, 128, 0.04));
}
.us-train__reward--zero {
  border-color: #d63c3c;
}
.us-train__big {
  font-size: 2.3rem;
  font-weight: 800;
  line-height: 1.05;
  color: #76b900;
  font-variant-numeric: tabular-nums;
}
.us-train__big--zero {
  color: #d63c3c;
}
@media (max-width: 760px) {
  .us-train__grid { grid-template-columns: 1fr; }
}
`;

export function TrainingRewardLab() {
  const [mode, setMode] = useState<TrainingMode>("sft");
  const [helpfulness, setHelpfulness] = useState<number>(4);
  const [accuracy, setAccuracy] = useState<number>(5);
  const [coherence, setCoherence] = useState<number>(4);
  const [protocolCompleted, setProtocolCompleted] = useState<boolean>(true);

  const normMean = ((helpfulness - 1) / 4 + (accuracy - 1) / 4 + (coherence - 1) / 4) / 3;
  const reward = protocolCompleted ? normMean : 0.0;
  const info = MODE_COPY[mode];

  return (
    <div className="us-train">
      {/* Static CSS string literal with no interpolated user input. */}
      <style dangerouslySetInnerHTML={{ __html: TRAINING_LAB_CSS }} />

      <div style={{ fontWeight: 700, fontSize: "0.95rem", marginBottom: "0.6rem" }}>
        From Trajectories to Training Data &amp; RL Rewards
      </div>

      <div className="us-train__tabs" role="tablist" aria-label="Choose training paradigm">
        {(["sft", "dpo", "grpo"] as const).map((key) => (
          <button
            key={key}
            type="button"
            role="tab"
            className="us-train__tab"
            aria-selected={mode === key}
            onClick={() => setMode(key)}
          >
            {key.toUpperCase()}
          </button>
        ))}
      </div>

      <div className="us-train__mode">
        <div style={{ fontWeight: 700, fontSize: "0.9rem", marginBottom: "0.3rem" }}>{info.title}</div>
        <div style={{ fontSize: "0.84rem", opacity: 0.85 }}>{info.summary}</div>
        <pre className="us-train__cmd">{info.command}</pre>
        <div style={{ fontSize: "0.78rem", opacity: 0.75 }}>{info.keptNote}</div>
      </div>

      <div className="us-train__grid">
        <div>
          <div style={{ fontSize: "0.74rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.06em", opacity: 0.7, marginBottom: "0.6rem" }}>
            Interactive NeMo Gym Episode Reward Calculator
          </div>
          <div className="us-train__slider">
            <label htmlFor="us-r-help">Helpfulness</label>
            <input
              id="us-r-help"
              type="range"
              min={1}
              max={5}
              step={1}
              value={helpfulness}
              onChange={(e) => setHelpfulness(Number(e.target.value))}
            />
            <output>{helpfulness}/5</output>
          </div>
          <div className="us-train__slider">
            <label htmlFor="us-r-acc">Accuracy</label>
            <input
              id="us-r-acc"
              type="range"
              min={1}
              max={5}
              step={1}
              value={accuracy}
              onChange={(e) => setAccuracy(Number(e.target.value))}
            />
            <output>{accuracy}/5</output>
          </div>
          <div className="us-train__slider">
            <label htmlFor="us-r-coh">Coherence</label>
            <input
              id="us-r-coh"
              type="range"
              min={1}
              max={5}
              step={1}
              value={coherence}
              onChange={(e) => setCoherence(Number(e.target.value))}
            />
            <output>{coherence}/5</output>
          </div>
          <label style={{ display: "inline-flex", alignItems: "center", gap: "0.45rem", fontSize: "0.82rem", cursor: "pointer", marginTop: "0.25rem" }}>
            <input
              type="checkbox"
              checked={protocolCompleted}
              onChange={(e) => setProtocolCompleted(e.target.checked)}
            />
            <code>should_succeed(state) == True</code> (protocol gate)
          </label>
        </div>

        <div className={`us-train__reward ${protocolCompleted ? "" : "us-train__reward--zero"}`}>
          <div style={{ fontSize: "0.72rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.06em", opacity: 0.7 }}>
            Rollout Reward
          </div>
          <div className={`us-train__big ${protocolCompleted ? "" : "us-train__big--zero"}`}>{reward.toFixed(2)}</div>
          <div style={{ fontSize: "0.8rem", opacity: 0.82, marginTop: "0.4rem" }}>
            {protocolCompleted
              ? "Normalized mean across active rubric axes, applied to assistant tokens only."
              : "Failed protocol rows fail closed to 0.00 so incomplete harness episodes never reward the policy."}
          </div>
        </div>
      </div>
    </div>
  );
}
