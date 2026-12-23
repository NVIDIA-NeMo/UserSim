/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { Fragment, useId, useState } from "react";

import { GLOBE_STYLE_CSS } from "./globe-style";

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
      "# Uses rows.jsonl materialized once via --materialize-inputs\nusersim simulate --inputs rows.jsonl --models candidate_a.toml --out output/trajectories\nusersim simulate --inputs rows.jsonl --models candidate_b.toml --out output/trajectories",
    keptNote: "Both runs retain input_id so preference pairs align deterministically on the identical persona and task.",
  },
  grpo: {
    title: "GRPO / RL · Train Online in NeMo Gym",
    summary:
      "Nothing to collect offline first. NeMo Gym runs User Sim as a native environment (Environment Server + Resources Server), pairing a simulated user agent with your policy model and computing gated rewards.",
    command:
      "# Prepare canonical persona & probe tasks, then run rollouts in NVIDIA-NeMo/Gym\ngym eval prepare --config environments/nemo_user_sim/config.yaml\ngym eval run --environment nemo_user_sim --split validation --output results/nemo_user_sim.jsonl",
    keptNote: "Only assistant turns capture training tokens; policy failures score 0.00 while inconclusive or simulator errors are masked.",
  },
};

const TRAINING_LAB_CSS = `
.us-train__mode { margin-bottom: 14px; }
.us-train__mode-title { font-size: 15px; }
.us-gs .us-train__summary { margin: 6px 0 10px; font-size: 13.5px; line-height: 1.5; }
.us-gs .us-train__note { margin: 8px 0 0; font-size: 12.5px; line-height: 1.5; }
.us-train__prompt { user-select: none; }
.us-train__sliders { margin-top: 12px; gap: 12px; }
.us-train__value { font-size: 12px; }
.us-train__gate { margin-top: 12px; }
.us-train__reward { text-align: center; padding: 18px 12px; display: flex; flex-direction: column; justify-content: center; border-color: var(--us-gs-green); }
.us-train__reward .us-gs-stat { font-size: 56px; margin-top: 6px; font-variant-numeric: tabular-nums; }
.us-train__reward .us-gs-meter { margin: 12px 0 10px; }
.us-gs .us-train__caption { font-size: 12.5px; line-height: 1.5; }
.us-train__reward--zero { border-color: var(--us-gs-failed); }
.us-train__reward--zero .us-gs-stat { color: var(--us-gs-failed); }
`;

/** A command block: comment lines dim, and each `usersim` line gets a `$` prompt that is not part of the copied text. */
function CommandText({ command }: { command: string }) {
  return (
    <>
      {command.split("\n").map((line, i) => (
        <Fragment key={i}>
          {i > 0 && "\n"}
          {line.startsWith("#") ? (
            <span className="us-gs-c">{line}</span>
          ) : line.startsWith("usersim") || line.startsWith("gym ") ? (
            <>
              <span className="us-gs-p us-train__prompt" aria-hidden="true">
                ${" "}
              </span>
              {line}
            </>
          ) : (
            line
          )}
        </Fragment>
      ))}
    </>
  );
}

export function TrainingRewardLab() {
  const [mode, setMode] = useState<TrainingMode>("sft");
  const [helpfulness, setHelpfulness] = useState<number>(4);
  const [accuracy, setAccuracy] = useState<number>(5);
  const [coherence, setCoherence] = useState<number>(4);
  const [protocolCompleted, setProtocolCompleted] = useState<boolean>(true);
  // useId keeps label/input pairs unique per instance and identical between server and client renders
  const idBase = useId();

  const normMean = ((helpfulness - 1) / 4 + (accuracy - 1) / 4 + (coherence - 1) / 4) / 3;
  const reward = protocolCompleted ? normMean : 0.0;
  const info = MODE_COPY[mode];

  const axes = [
    { key: "help", label: "Helpfulness", value: helpfulness, set: setHelpfulness },
    { key: "acc", label: "Accuracy", value: accuracy, set: setAccuracy },
    { key: "coh", label: "Coherence", value: coherence, set: setCoherence },
  ];

  return (
    <div className="us-gs us-train">
      {/* Static CSS string literals with no interpolated user input. */}
      <style dangerouslySetInnerHTML={{ __html: GLOBE_STYLE_CSS + TRAINING_LAB_CSS }} />
      <div className="us-gs-frame">
        <div className="us-gs-hdr">
          <div className="us-gs-kicker">Training lab</div>
          <div className="us-gs-title">From Trajectories to Training Data &amp; RL Rewards</div>
          <div className="us-gs-sub">
            Switch between offline dataset curation (SFT, DPO) and online NeMo Gym RL, then adjust rubric axes and the protocol gate to see how rollout reward responds.
          </div>
        </div>
        <div className="us-gs-body">
          <div className="us-gs-row" role="tablist" aria-label="Choose training paradigm" style={{ marginBottom: 12 }}>
            {(["sft", "dpo", "grpo"] as const).map((key) => (
              <button
                key={key}
                type="button"
                role="tab"
                className="us-gs-chip"
                aria-selected={mode === key}
                onClick={() => setMode(key)}
              >
                {key.toUpperCase()}
              </button>
            ))}
          </div>

          <div className="us-gs-msg us-train__mode">
            <b className="us-train__mode-title">{info.title}</b>
            <p className="us-gs-dim us-train__summary">{info.summary}</p>
            <pre className="us-gs-term">
              <CommandText command={info.command} />
            </pre>
            <p className="us-gs-faint us-train__note">{info.keptNote}</p>
          </div>

          <div className="us-gs-two">
            <div className="us-gs-msg us-gs-msg--j">
              <div className="us-gs-msg-hd">
                <span className="us-gs-badge us-gs-badge--j">J</span>
                <b>Interactive NeMo Gym Episode Reward Calculator</b>
              </div>
              <div className="us-gs-col us-train__sliders">
                {axes.map((axis) => (
                  <div key={axis.key}>
                    <div className="us-gs-row">
                      <label className="us-gs-label" htmlFor={`${idBase}-${axis.key}`}>
                        {axis.label}
                      </label>
                      <span className="us-gs-spacer" />
                      <output className="us-gs-mono us-train__value" htmlFor={`${idBase}-${axis.key}`}>
                        {axis.value}/5
                      </output>
                    </div>
                    <input
                      id={`${idBase}-${axis.key}`}
                      type="range"
                      min={1}
                      max={5}
                      step={1}
                      value={axis.value}
                      onChange={(e) => axis.set(Number(e.target.value))}
                    />
                  </div>
                ))}
              </div>
              <div className="us-gs-checks us-train__gate">
                <label>
                  <input
                    type="checkbox"
                    checked={protocolCompleted}
                    onChange={(e) => setProtocolCompleted(e.target.checked)}
                  />
                  <span>
                    <span className="us-gs-mono">scenario_completed == True</span> (probe &amp; completion gate)
                  </span>
                </label>
              </div>
            </div>

            <div className={`us-gs-msg us-train__reward${protocolCompleted ? "" : " us-train__reward--zero"}`}>
              <div className="us-gs-label">Rollout Reward</div>
              <div className="us-gs-stat">{reward.toFixed(2)}</div>
              <div className={`us-gs-meter${protocolCompleted ? "" : " us-gs-meter--bad"}`} aria-hidden="true">
                <i style={{ width: `${reward * 100}%` }} />
              </div>
              <p className="us-gs-dim us-train__caption">
                {protocolCompleted
                  ? "Normalized mean across active rubric axes, applied to assistant tokens only."
                  : "Failed protocol rows fail closed to 0.00 so incomplete harness episodes never reward the policy."}
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
