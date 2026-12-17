/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useRef, useState } from "react";

import { createGlobe, drawPerson } from "./globe-kit";
import { GLOBE_STYLE_CSS, USER_SIM_COUNTRIES, countryOfLocale } from "./globe-style";
import { makePersonLook } from "./pixel-art";
import { SHIPPED_LOCALES, generatePersona } from "./story-data";
import type { LocaleCode, OceanScores } from "./story-data";

const PERSONA_EXPLORER_CSS = `
.us-persona__globe { height: 250px; cursor: grab; touch-action: pan-y; }
.us-persona__code { font-family: var(--us-gs-mono); font-size: 10.5px; opacity: .65; }
.us-persona__traits { display: flex; flex-direction: column; gap: 8px; margin-top: 12px; }
`;

const TRAIT_ORDER: readonly (keyof OceanScores)[] = [
  "Openness",
  "Conscientiousness",
  "Extraversion",
  "Agreeableness",
  "Neuroticism",
];

const STYLE_GUIDANCE: Record<string, string> = {
  cooperative: "Patient and cooperative; responds politely even when things take extra steps.",
  neutral: "Balanced everyday tone; direct without unnecessary pleasantries.",
  impatient: "Short, direct replies (1-2 sentences); dislikes lengthy generic explanations.",
  frustrated: "Low patience; becomes terse and lets annoyance show when replies miss the point.",
  confrontational: "Blunt and plainspoken; pushes back immediately against inefficiency.",
};

// a click on a country on the globe picks its first shipped locale
const LOCALE_OF_COUNTRY = USER_SIM_COUNTRIES.map((c) => SHIPPED_LOCALES.find((l) => c.locales.includes(l.code))?.code ?? null);

export function PersonaExplorer() {
  const [locale, setLocale] = useState<LocaleCode>("en_US");
  const [drawIndex, setDrawIndex] = useState(0);
  const [stumbled, setStumbled] = useState(false);
  const [showPrompt, setShowPrompt] = useState(false);
  const globeRef = useRef<HTMLCanvasElement | null>(null);

  const persona = generatePersona(locale, drawIndex);
  const country = countryOfLocale(locale);

  // what the globe's animation loop reads; React state reaches it through this ref
  const live = useRef({ country, locale, drawIndex, age: persona.age, sex: persona.sex, stumbled, turned: -1 });
  live.current = { ...live.current, country, locale, drawIndex, age: persona.age, sex: persona.sex, stumbled };

  useEffect(() => {
    const canvas = globeRef.current;
    if (!canvas) return undefined;
    const globe = createGlobe(canvas, USER_SIM_COUNTRIES, {
      layout: (w, h) => ({ R: Math.max(40, Math.min(h * 0.4, w * 0.4)), cx: w / 2, cy: h / 2 + 10, gap: 0 }),
      onPick: (i) => {
        const code = LOCALE_OF_COUNTRY[i];
        if (code) {
          setLocale(code);
          setDrawIndex(0);
          setStumbled(false);
        }
      },
    });
    let raf = 0;
    let onScreen = true;
    const frame = (now: number) => {
      const L = live.current;
      if (L.turned !== L.country && L.country >= 0) {
        globe.turnTo(L.country);
        L.turned = L.country;
      }
      globe.clear();
      globe.draw(now, { active: L.country >= 0 ? L.country : null, lit: 1, spin: false });
      if (L.country >= 0) {
        const [x, y, z] = globe.project(L.country);
        if (z > 0) drawPerson(globe.ctx, x, y - 30, makePersonLook(L.locale, L.drawIndex, L.age, L.sex), now, 14, L.stumbled, L.drawIndex);
      }
      raf = onScreen ? requestAnimationFrame(frame) : 0;
    };
    raf = requestAnimationFrame(frame);
    // stop drawing while the globe is scrolled out of view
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
      globe.destroy();
    };
  }, []);

  const onSelectLocale = (code: LocaleCode) => {
    setLocale(code);
    setDrawIndex(0);
    setStumbled(false);
  };

  return (
    <div className="us-gs us-persona">
      {/* Static CSS string literals with no interpolated user input. */}
      <style dangerouslySetInnerHTML={{ __html: GLOBE_STYLE_CSS + PERSONA_EXPLORER_CSS }} />
      <div className="us-gs-frame">
        <div className="us-gs-hdr">
          <div className="us-gs-kicker">Population &amp; behavior</div>
          <div className="us-gs-title">Sample census-grounded personas across locales</div>
          <div className="us-gs-sub">
            Pick a locale or click a country on the globe, draw different people, and see how demographics and OCEAN traits shape their conversation.
          </div>
        </div>
        <div className="us-gs-body">
          <div className="us-gs-row" role="group" aria-label="Select country and language" style={{ marginBottom: 12 }}>
            {SHIPPED_LOCALES.map((loc) => (
              <button key={loc.code} type="button" className="us-gs-chip" aria-pressed={locale === loc.code} onClick={() => onSelectLocale(loc.code)}>
                {loc.flag} {loc.shortLabel} <span className="us-persona__code">{loc.code}</span>
              </button>
            ))}
          </div>

          <div className="us-gs-two">
            <div className="us-gs-col">
              <canvas
                ref={globeRef}
                className="us-gs-stage us-persona__globe"
                tabIndex={0}
                role="application"
                aria-roledescription="globe"
                aria-label="Globe of the User Sim countries. Drag or use the arrow keys to turn it; click a country to select its locale."
              />
              <div className="us-gs-msg">
                <div className="us-gs-msg-hd">
                  <span className="us-gs-badge us-gs-badge--u">U</span>
                  <b>
                    {persona.flag} {persona.name}, {persona.age}
                  </b>
                </div>
                <div className="us-gs-meta">
                  {persona.occupation} · {persona.education} · {persona.city} · {persona.country}
                </div>
                <div className="us-gs-tags">
                  <span className="us-gs-tag">
                    Language: <b>{persona.language}</b>
                  </span>
                  <span className="us-gs-tag">
                    Topic: <b>{persona.topic}</b>
                  </span>
                  <span className="us-gs-tag">
                    Interaction style: <b>{persona.interactionStyle}</b>
                  </span>
                  <span className="us-gs-tag">
                    Disclosure: <b>{persona.disclosureStyle}</b>
                  </span>
                </div>
                <div className="us-persona__traits">
                  {TRAIT_ORDER.map((trait) => (
                    <div key={trait} className="us-gs-trait">
                      <span>{trait}</span>
                      <div className="us-gs-meter us-gs-meter--u">
                        <i style={{ width: `${Math.round(((persona.ocean[trait] - 20) / 60) * 100)}%` }} />
                      </div>
                      <span>{persona.ocean[trait]}</span>
                    </div>
                  ))}
                </div>
                <div className="us-gs-row" style={{ marginTop: 12 }}>
                  <button
                    type="button"
                    className="us-gs-btn us-gs-btn--primary"
                    onClick={() => {
                      setDrawIndex((i) => i + 1);
                      setStumbled(false);
                    }}
                  >
                    Draw another person
                  </button>
                  <button type="button" className="us-gs-btn" aria-pressed={showPrompt} onClick={() => setShowPrompt((v) => !v)}>
                    {showPrompt ? "Hide" : "Show"} behavior prompt
                  </button>
                </div>
              </div>
            </div>

            <div className="us-gs-col">
              <div className="us-gs-label">Simulated conversation ({persona.language})</div>
              <div className="us-gs-msg us-gs-msg--u us-gs-rise" key={`${locale}#${drawIndex}`}>
                <div className="us-gs-msg-hd">
                  <span className="us-gs-badge us-gs-badge--u">U</span>
                  <span className="us-gs-label">User · turn 1 ({persona.disclosureStyle})</span>
                </div>
                <p className="us-gs-text">{persona.opening}</p>
                {persona.englishGloss && <div className="us-gs-gloss">English translation: {persona.englishGloss}</div>}
              </div>

              {showPrompt && (
                <pre className="us-gs-term us-gs-rise">
                  <span className="us-gs-p">&lt;INTERACTION_STYLE&gt;</span>
                  {"\n"}
                  {persona.interactionStyle}: {STYLE_GUIDANCE[persona.interactionStyle]}
                  {"\n"}
                  <span className="us-gs-p">&lt;INFORMATION_DISCLOSURE&gt;</span>
                  {"\n"}
                  {persona.disclosureStyle === "incremental"
                    ? "Hold specific details (IDs, dates, amounts) until asked."
                    : "Share full relevant context upfront in turn 1."}
                </pre>
              )}

              {stumbled && (
                <>
                  <div className="us-gs-msg us-gs-msg--a us-gs-rise">
                    <div className="us-gs-msg-hd">
                      <span className="us-gs-badge us-gs-badge--a">A</span>
                      <span className="us-gs-label">Model / agent · unhelpful reply</span>
                      <span className="us-gs-state">
                        <span className="us-gs-pill us-gs-pill--failed">inline judge: fail</span>
                      </span>
                    </div>
                    <p className="us-gs-text">Please review our general help center FAQ for standard processing timelines and policies.</p>
                  </div>
                  <div className="us-gs-msg us-gs-msg--u us-gs-msg--bad us-gs-rise">
                    <div className="us-gs-msg-hd">
                      <span className="us-gs-badge us-gs-badge--u">U</span>
                      <span className="us-gs-label" style={{ color: "var(--us-gs-failed)" }}>
                        User · reactive frustration escalated
                      </span>
                    </div>
                    <p className="us-gs-text">{persona.frustratedReply}</p>
                  </div>
                </>
              )}

              <div className="us-gs-row">
                <button type="button" className="us-gs-btn" onClick={() => setStumbled((v) => !v)}>
                  {stumbled ? "Reset reply" : "Simulate unhelpful reply"}
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
