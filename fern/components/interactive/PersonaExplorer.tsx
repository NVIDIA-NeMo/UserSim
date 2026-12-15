/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useRef, useState } from "react";

import { blitSprite, makePersonLook, personSprite } from "./pixel-art";
import { SHIPPED_LOCALES, generatePersona } from "./story-data";
import type { LocaleCode, OceanScores } from "./story-data";

const PERSONA_EXPLORER_CSS = `
.us-persona {
  margin: 1.5rem 0 2rem;
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.22));
  border-radius: 12px;
  padding: 1.2rem;
  background: var(--grayscale-1, rgba(128, 128, 128, 0.03));
}
.us-persona__locales {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  margin-bottom: 1rem;
}
.us-persona__loc {
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.25));
  background: transparent;
  color: inherit;
  border-radius: 999px;
  padding: 0.3rem 0.72rem;
  font-size: 0.78rem;
  cursor: pointer;
}
.us-persona__loc[aria-pressed="true"] {
  background: #76b900;
  border-color: #76b900;
  color: #10140b;
  font-weight: 700;
}
.us-persona__grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1.15fr);
  gap: 1rem;
  align-items: start;
}
.us-persona__panel {
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.2));
  border-radius: 10px;
  padding: 0.95rem 1rem;
  background: var(--grayscale-2, rgba(128, 128, 128, 0.04));
}
.us-persona__head {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  margin-bottom: 0.75rem;
}
.us-persona__av {
  width: 52px;
  height: 58px;
  border-radius: 10px;
  background: rgba(118, 185, 0, 0.14);
  border: 1px solid rgba(118, 185, 0, 0.35);
  image-rendering: pixelated;
  flex-shrink: 0;
}
.us-persona__traits {
  display: grid;
  grid-template-columns: 122px 1fr 34px;
  gap: 6px 10px;
  align-items: center;
  font-size: 0.78rem;
  margin: 0.75rem 0;
}
.us-persona__meter {
  height: 7px;
  border-radius: 4px;
  background: var(--grayscale-a5, rgba(128, 128, 128, 0.2));
  overflow: hidden;
}
.us-persona__meter span {
  display: block;
  height: 100%;
  background: #76b900;
  border-radius: 4px;
  transition: width 0.5s ease;
}
.us-persona__chat {
  display: flex;
  flex-direction: column;
  gap: 0.6rem;
}
.us-persona__msg {
  border-radius: 10px;
  padding: 0.7rem 0.85rem;
  font-size: 0.86rem;
  line-height: 1.45;
  border: 1px solid var(--grayscale-a5, rgba(128, 128, 128, 0.2));
}
.us-persona__msg--user {
  background: var(--grayscale-1, rgba(128, 128, 128, 0.04));
  border-bottom-left-radius: 3px;
}
.us-persona__msg--asst {
  background: rgba(118, 185, 0, 0.06);
  border-color: rgba(118, 185, 0, 0.28);
  border-bottom-right-radius: 3px;
}
.us-persona__msg--frust {
  border-color: rgba(214, 92, 56, 0.55);
  background: rgba(214, 92, 56, 0.08);
}
.us-persona__msg--guard {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.76rem;
  background: #181c16;
  color: #dce8cf;
  border-color: #2f3b28;
}
.us-persona__controls {
  display: flex;
  gap: 0.5rem;
  flex-wrap: wrap;
  margin-top: 0.8rem;
}
.us-persona__btn {
  border: 1px solid #76b900;
  background: #76b900;
  color: #10140b;
  border-radius: 7px;
  padding: 0.42rem 0.8rem;
  font-size: 0.8rem;
  font-weight: 600;
  cursor: pointer;
}
.us-persona__btn--ghost {
  background: transparent;
  color: inherit;
  border-color: var(--grayscale-a5, rgba(128, 128, 128, 0.35));
}
.us-persona__btn:focus-visible,
.us-persona__loc:focus-visible {
  outline: 3px solid #76b900;
  outline-offset: 2px;
}
@media (max-width: 780px) {
  .us-persona__grid { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: reduce) {
  .us-persona__meter span { transition: none; }
}
`;

const TRAIT_ORDER: readonly (keyof OceanScores)[] = [
  "Openness",
  "Conscientiousness",
  "Extraversion",
  "Agreeableness",
  "Neuroticism",
];

export function PersonaExplorer() {
  const [locale, setLocale] = useState<LocaleCode>("en_US");
  const [drawIndex, setDrawIndex] = useState(0);
  const [stumbled, setStumbled] = useState(false);
  const [showGuard, setShowGuard] = useState(false);
  const avatarRef = useRef<HTMLCanvasElement | null>(null);

  const persona = generatePersona(locale, drawIndex);

  useEffect(() => {
    const canvas = avatarRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    canvas.width = 104;
    canvas.height = 116;
    ctx.clearRect(0, 0, 104, 116);
    const look = makePersonLook(persona.locale, drawIndex, persona.age);
    blitSprite(ctx, personSprite(look, "stand", stumbled), 52, 108, 3.2);
  }, [persona.locale, persona.age, drawIndex, stumbled]);

  const onSelectLocale = (code: LocaleCode) => {
    setLocale(code);
    setDrawIndex(0);
    setStumbled(false);
  };

  return (
    <div className="us-persona">
      {/* Static CSS string literal with no interpolated user input. */}
      <style dangerouslySetInnerHTML={{ __html: PERSONA_EXPLORER_CSS }} />

      <div style={{ fontWeight: 700, fontSize: "0.95rem", marginBottom: "0.45rem" }}>
        Interactive Persona &amp; Behavior Sampler (11 Shipped Locales)
      </div>
      <div className="us-persona__locales" role="group" aria-label="Select country and language">
        {SHIPPED_LOCALES.map((loc) => (
          <button
            key={loc.code}
            type="button"
            className="us-persona__loc"
            aria-pressed={locale === loc.code}
            onClick={() => onSelectLocale(loc.code)}
          >
            {loc.flag} {loc.shortLabel}
          </button>
        ))}
      </div>

      <div className="us-persona__grid">
        <div className="us-persona__panel">
          <div className="us-persona__head">
            <canvas ref={avatarRef} className="us-persona__av" aria-hidden="true" />
            <div>
              <div style={{ fontWeight: 700 }}>
                {persona.flag} {persona.name}, {persona.age}
              </div>
              <div style={{ fontSize: "0.78rem", opacity: 0.78 }}>
                {persona.occupation} · {persona.education} · {persona.city} · {persona.country}
              </div>
            </div>
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.35rem", marginBottom: "0.55rem", fontSize: "0.73rem" }}>
            <span style={{ padding: "2px 8px", borderRadius: "999px", border: "1px solid rgba(118,185,0,0.4)", background: "rgba(118,185,0,0.1)" }}>
              Language: <strong>{persona.language}</strong>
            </span>
            <span style={{ padding: "2px 8px", borderRadius: "999px", border: "1px solid rgba(118,185,0,0.4)", background: "rgba(118,185,0,0.1)" }}>
              Interaction style: <strong>{persona.interactionStyle}</strong>
            </span>
            <span style={{ padding: "2px 8px", borderRadius: "999px", border: "1px solid rgba(118,185,0,0.4)", background: "rgba(118,185,0,0.1)" }}>
              Disclosure: <strong>{persona.disclosureStyle}</strong>
            </span>
          </div>

          <div className="us-persona__traits">
            {TRAIT_ORDER.map((trait) => (
              <div key={trait} style={{ display: "contents" }}>
                <span>{trait}</span>
                <div className="us-persona__meter">
                  <span style={{ width: `${Math.round(((persona.ocean[trait] - 20) / 60) * 100)}%` }} />
                </div>
                <span style={{ fontFamily: "ui-monospace, monospace", textAlign: "right", opacity: 0.75 }}>
                  {persona.ocean[trait]}
                </span>
              </div>
            ))}
          </div>

          <div className="us-persona__controls">
            <button
              type="button"
              className="us-persona__btn"
              onClick={() => {
                setDrawIndex((i) => i + 1);
                setStumbled(false);
              }}
            >
              Draw another person
            </button>
            <button
              type="button"
              className="us-persona__btn us-persona__btn--ghost"
              aria-pressed={showGuard}
              onClick={() => setShowGuard((v) => !v)}
            >
              {showGuard ? "Hide" : "Show"} Guard move
            </button>
          </div>
        </div>

        <div className="us-persona__panel">
          <div style={{ fontSize: "0.74rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.06em", opacity: 0.7, marginBottom: "0.55rem" }}>
            Simulated conversation ({persona.language})
          </div>
          <div className="us-persona__chat">
            <div className="us-persona__msg us-persona__msg--user">
              <div style={{ fontSize: "0.7rem", fontWeight: 700, opacity: 0.65, marginBottom: "0.2rem" }}>
                USER · TURN 1 ({persona.disclosureStyle})
              </div>
              {persona.opening}
              {persona.englishGloss && (
                <div style={{ marginTop: "0.35rem", fontSize: "0.76rem", opacity: 0.72, fontStyle: "italic" }}>
                  English translation: {persona.englishGloss}
                </div>
              )}
            </div>

            {showGuard && (
              <div className="us-persona__msg us-persona__msg--guard">
                commit_move(move=&quot;partial_disclose&quot;, style=&quot;{persona.interactionStyle}&quot;) -&gt; Guard.check(): ACCEPTED
              </div>
            )}

            {stumbled && (
              <>
                <div className="us-persona__msg us-persona__msg--asst">
                  <div style={{ fontSize: "0.7rem", fontWeight: 700, opacity: 0.7, marginBottom: "0.2rem" }}>
                    ASSISTANT · UNHELPFUL REPLY (triggers inline judge failure)
                  </div>
                  Standard shipping takes 5 to 7 business days. Please review our general FAQ for delivery policies.
                </div>
                <div className="us-persona__msg us-persona__msg--frust">
                  <div style={{ fontSize: "0.7rem", fontWeight: 700, opacity: 0.8, marginBottom: "0.2rem" }}>
                    USER · REACTIVE FRUSTRATION ESCALATED
                  </div>
                  {persona.frustratedReply}
                </div>
              </>
            )}
          </div>

          <div className="us-persona__controls">
            <button
              type="button"
              className="us-persona__btn us-persona__btn--ghost"
              onClick={() => setStumbled((v) => !v)}
            >
              {stumbled ? "Reset stumble" : "Simulate agent stumble"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
