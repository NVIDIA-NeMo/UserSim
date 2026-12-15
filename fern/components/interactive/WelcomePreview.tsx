/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useRef, useState } from "react";

import {
  assistantSprite,
  blitSprite,
  getDotWorldGrid,
  makePersonLook,
  personSprite,
  projectGeoToMap,
} from "./pixel-art";
import { getWelcomeTrajectory } from "./story-data";
import type { WelcomeMapLocale } from "./story-data";

interface MapAvatarNode {
  locale: WelcomeMapLocale;
  lon: number;
  lat: number;
}

// Clickable avatars placed across the highlighted User Sim regions (natural geography)
const MAP_AVATARS: readonly MapAvatarNode[] = [
  { locale: "en_US", lon: -99, lat: 39 },
  { locale: "pt_BR", lon: -50, lat: -13 },
  { locale: "en_GB", lon: -3, lat: 54 },
  { locale: "fr_FR", lon: 2, lat: 46 },
  { locale: "de_DE", lon: 11, lat: 51 },
  { locale: "hi_Deva_IN", lon: 79, lat: 22 },
  { locale: "en_SG", lon: 104, lat: 2 },
  { locale: "ko_KR", lon: 127.5, lat: 36.5 },
  { locale: "ja_JP", lon: 139, lat: 36 },
];

const TOUR_PATH = "/nemo/usersim/getting-started/interactive-tour";

const WELCOME_PREVIEW_CSS = `
.us-hero-sim {
  margin: 1.5rem 0 2rem;
  border-radius: 14px;
  border: 1px solid rgba(118, 185, 0, 0.35);
  background: radial-gradient(120% 90% at 50% 10%, #142234 0%, #0b111a 60%, #070b11 100%);
  color: #eef4ea;
  overflow: hidden;
  box-shadow: 0 12px 32px rgba(0, 0, 0, 0.28);
}
.us-hero-sim__hdr {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 0.75rem;
  flex-wrap: wrap;
  padding: 1rem 1.25rem 0.35rem;
}
.us-hero-sim__kicker {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #9be024;
}
.us-hero-sim__kicker i {
  width: 9px;
  height: 9px;
  background: #76b900;
  display: inline-block;
  transform: skewX(-12deg);
}
.us-hero-sim__title {
  font-size: 1.25rem;
  font-weight: 800;
  line-height: 1.2;
  color: #ffffff;
  margin-top: 0.2rem;
}
.us-hero-sim__sub {
  font-size: 0.82rem;
  color: #a9b8cc;
  margin-top: 0.2rem;
}
.us-hero-sim__legend {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 0.22rem;
  font-size: 0.72rem;
  color: #a9b8cc;
}
.us-hero-sim__legend-row {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
}
.us-hero-sim__dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
}
.us-hero-sim__stage {
  position: relative;
  width: 100%;
}
.us-hero-sim__canvas {
  display: block;
  width: 100%;
  height: 390px;
  cursor: pointer;
}
.us-hero-sim__bubble {
  position: absolute;
  max-width: 335px;
  min-width: 220px;
  border-radius: 10px;
  border: 1.5px solid #76b900;
  background: rgba(11, 17, 24, 0.94);
  backdrop-filter: blur(6px);
  padding: 0.6rem 0.75rem;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55);
  pointer-events: auto;
  transition: left 0.35s ease, top 0.35s ease;
}
.us-hero-sim__bhead {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.5rem;
  font-size: 0.72rem;
  font-weight: 700;
  color: #9be024;
  margin-bottom: 0.25rem;
}
.us-hero-sim__bwho {
  font-size: 0.73rem;
  color: #a9b8cc;
  margin-bottom: 0.35rem;
}
.us-hero-sim__bmsg {
  font-size: 0.82rem;
  line-height: 1.4;
  color: #f3f7ef;
}
.us-hero-sim__btr {
  margin-top: 0.3rem;
  font-size: 0.72rem;
  color: #9eb0c4;
  font-style: italic;
}
.us-hero-sim__bpills {
  display: flex;
  flex-wrap: wrap;
  gap: 0.3rem;
  margin-top: 0.42rem;
}
.us-hero-sim__bpill {
  font-size: 0.67rem;
  padding: 1px 7px;
  border-radius: 999px;
  background: rgba(118, 185, 0, 0.16);
  border: 1px solid rgba(118, 185, 0, 0.42);
  color: #d6f5a3;
}
.us-hero-sim__bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.65rem;
  flex-wrap: wrap;
  padding: 0.7rem 1.25rem 0.9rem;
  border-top: 1px solid rgba(148, 163, 184, 0.16);
  background: rgba(7, 11, 17, 0.65);
}
.us-hero-sim__ctrls {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  flex-wrap: wrap;
}
.us-hero-sim__btn {
  border: 1px solid rgba(148, 163, 184, 0.32);
  background: rgba(255, 255, 255, 0.06);
  color: #eef4ea;
  border-radius: 7px;
  padding: 0.35rem 0.72rem;
  font-size: 0.77rem;
  font-weight: 600;
  cursor: pointer;
}
.us-hero-sim__btn:hover {
  border-color: #76b900;
}
.us-hero-sim__btn--primary {
  background: #76b900;
  border-color: #76b900;
  color: #0e1409;
  text-decoration: none;
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
}
.us-hero-sim__btn--primary:hover {
  background: #89d108;
  color: #0e1409;
}
.us-hero-sim__hint {
  font-size: 0.74rem;
  color: #8ea1b8;
}
@media (max-width: 720px) {
  .us-hero-sim__canvas { height: 290px; }
  .us-hero-sim__bubble {
    position: static;
    max-width: none;
    margin: 0 0.9rem 0.85rem;
  }
  .us-hero-sim__legend { align-items: flex-start; }
}
@media (prefers-reduced-motion: reduce) {
  .us-hero-sim__bubble { transition: none; }
}
`;

interface AvatarHit {
  x: number;
  y: number;
  r: number;
  idx: number;
}

export function WelcomePreview() {
  const [activeIdx, setActiveIdx] = useState(0);
  const [drawBump, setDrawBump] = useState(0);
  const [paused, setPaused] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const hitsRef = useRef<AvatarHit[]>([]);

  const node = MAP_AVATARS[activeIdx % MAP_AVATARS.length];
  const sample = getWelcomeTrajectory(node.locale, drawBump);

  // Auto-cycle active speaking user across regions unless paused
  useEffect(() => {
    if (paused) return undefined;
    const id = setInterval(() => {
      setActiveIdx((i) => (i + 1) % MAP_AVATARS.length);
    }, 4600);
    return () => clearInterval(id);
  }, [paused]);

  // Animated dotted world map + avatars + curved data streams -> center agent
  useEffect(() => {
    let rafId = 0;
    const reducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const avatarLooks = MAP_AVATARS.map((item) => {
      const s = getWelcomeTrajectory(item.locale, drawBump);
      return makePersonLook(item.locale, drawBump, s.age);
    });

    const renderFrame = (now: number) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const w = canvas.clientWidth || 760;
      const h = canvas.clientHeight || 390;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      // Map bounds inside canvas
      const padX = 18;
      const padTop = 10;
      const padBot = 36;
      const mw = w - padX * 2;
      const mh = h - padTop - padBot;

      // 1. Stylized dotted world map
      const { cols, rows, grid } = getDotWorldGrid();
      const stepX = mw / cols;
      const stepY = mh / rows;
      const dotR = Math.max(1.4, Math.min(stepX, stepY) * 0.34);

      for (let r = 0; r < rows; r += 1) {
        const cy = padTop + (r + 0.5) * stepY;
        for (let c = 0; c < cols; c += 1) {
          const v = grid[r * cols + c];
          if (v === 0) continue;
          const cx = padX + (c + 0.5) * stepX;
          ctx.beginPath();
          ctx.arc(cx, cy, v === 2 ? dotR * 1.18 : dotR, 0, Math.PI * 2);
          ctx.fillStyle = v === 2 ? "#76b900" : "rgba(56, 130, 224, 0.58)";
          ctx.fill();
        }
      }

      // 2. Center AI Agent position (bottom-center, matching the booth display)
      const agentX = w * 0.5;
      const agentY = h - 30;

      // Subtle glowing halo beneath center agent
      const halo = ctx.createRadialGradient(agentX, agentY - 18, 4, agentX, agentY - 18, 46);
      halo.addColorStop(0, "rgba(118, 185, 0, 0.38)");
      halo.addColorStop(1, "rgba(118, 185, 0, 0)");
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(agentX, agentY - 18, 46, 0, Math.PI * 2);
      ctx.fill();

      // 3. Curved data-flow arcs from every region avatar -> center AI agent
      const hits: AvatarHit[] = [];
      const coords = MAP_AVATARS.map((item) => projectGeoToMap(item.lon, item.lat, padX, padTop, mw, mh));

      MAP_AVATARS.forEach((item, idx) => {
        const [sx, sy] = coords[idx];
        const isActive = idx === activeIdx;
        const cpx = (sx + agentX) / 2;
        const cpy = Math.min(sy, agentY) - Math.max(30, Math.abs(sx - agentX) * 0.18);

        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.quadraticCurveTo(cpx, cpy, agentX, agentY - 22);
        ctx.strokeStyle = isActive ? "rgba(155, 224, 36, 0.78)" : "rgba(118, 185, 0, 0.22)";
        ctx.lineWidth = isActive ? 2.1 : 1.1;
        ctx.stroke();

        // Flowing glowing information packets along each arc toward the center agent
        const packetCount = isActive ? 3 : 1;
        for (let p = 0; p < packetCount; p += 1) {
          const speed = isActive ? 2200 : 3800;
          const t = reducedMotion ? 0.55 : ((now / speed + idx * 0.19 + p / packetCount) % 1);
          const mt = 1 - t;
          const px = mt * mt * sx + 2 * mt * t * cpx + t * t * agentX;
          const py = mt * mt * sy + 2 * mt * t * cpy + t * t * (agentY - 22);

          ctx.beginPath();
          ctx.arc(px, py, isActive ? 3.5 : 2.3, 0, Math.PI * 2);
          ctx.fillStyle = isActive ? "#d8ff7a" : "#76b900";
          ctx.fill();
        }
      });

      // 4. Draw clickable pixel-art avatars directly on each highlighted region
      const talkCycle = reducedMotion ? 0 : Math.floor(now / 360) % 2;
      MAP_AVATARS.forEach((item, idx) => {
        const [ax, ay] = coords[idx];
        const isActive = idx === activeIdx;
        const bob = reducedMotion ? 0 : Math.sin(now / 380 + idx * 1.3) * (isActive ? 2.2 : 1.0);

        // Ring under avatar
        ctx.beginPath();
        ctx.arc(ax, ay + 1, isActive ? 14 : 9, 0, Math.PI * 2);
        ctx.fillStyle = isActive ? "rgba(118, 185, 0, 0.34)" : "rgba(11, 17, 26, 0.55)";
        ctx.fill();
        if (isActive) {
          ctx.strokeStyle = "#9be024";
          ctx.lineWidth = 1.8;
          ctx.stroke();
        }

        const scale = isActive ? 1.55 : 1.15;
        blitSprite(ctx, personSprite(avatarLooks[idx], "stand", isActive && talkCycle === 0), ax, ay + 5 + bob, scale);
        hits.push({ x: ax, y: ay - 10, r: 22, idx });
      });

      // 5. Draw center AI Agent sprite & label
      const aiTalk = !reducedMotion && Math.floor(now / 500) % 2 === 1;
      const aiBlink = !reducedMotion && Math.floor(now / 3400) % 4 === 0 && now % 3400 < 140;
      blitSprite(ctx, assistantSprite(aiTalk, aiBlink), agentX, agentY - 6, 1.8);

      ctx.font = "700 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.fillStyle = "#cfe2f5";
      ctx.fillText("Your agent", agentX, agentY + 10);
      ctx.textAlign = "left";

      hitsRef.current = hits;

      if (!reducedMotion && !paused) {
        rafId = requestAnimationFrame(renderFrame);
      }
    };

    rafId = requestAnimationFrame(renderFrame);
    return () => cancelAnimationFrame(rafId);
  }, [activeIdx, drawBump, paused]);

  const handleCanvasClick = (e: { clientX: number; clientY: number }) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    let best: AvatarHit | null = null;
    let bestDist = Infinity;
    for (const hit of hitsRef.current) {
      const d = Math.hypot(x - hit.x, y - hit.y);
      if (d <= hit.r && d < bestDist) {
        best = hit;
        bestDist = d;
      }
    }
    if (best !== null) {
      if (best.idx === activeIdx) {
        setDrawBump((n) => n + 1);
      } else {
        setActiveIdx(best.idx);
      }
      setPaused(true);
    }
  };

  // Place the floating conversation bubble cleanly so it doesn't obscure the active avatar or center agent
  const bubbleOnLeft = node.lon > 15;
  const bubbleStyle = bubbleOnLeft ? { left: "18px", bottom: "18px" } : { right: "18px", bottom: "18px" };

  return (
    <div className="us-hero-sim">
      {/* Static CSS string literal with no interpolated user input. */}
      <style dangerouslySetInnerHTML={{ __html: WELCOME_PREVIEW_CSS }} />

      <div className="us-hero-sim__hdr">
        <div>
          <div className="us-hero-sim__kicker">
            <i aria-hidden="true" />
            NVIDIA NeMo User Sim
          </div>
          <div className="us-hero-sim__title">Test your AI agent on thousands of simulated people</div>
          <div className="us-hero-sim__sub">
            Census-grounded users from around the world talk to your model. Click any avatar on the map to inspect their message.
          </div>
        </div>
        <div className="us-hero-sim__legend">
          <span className="us-hero-sim__legend-row">
            <span className="us-hero-sim__dot" style={{ background: "#76b900" }} />
            11 shipped locales (9 countries) + 22 India variants
          </span>
        </div>
      </div>

      <div className="us-hero-sim__stage">
        <canvas
          ref={canvasRef}
          className="us-hero-sim__canvas"
          onClick={handleCanvasClick}
          aria-label="Stylized dotted world map with clickable simulated user avatars sending conversations to a central AI agent"
        />

        <div className="us-hero-sim__bubble" style={bubbleStyle}>
          <div className="us-hero-sim__bhead">
            <span>
              {sample.flag} {sample.country} · Language: {sample.language}
            </span>
          </div>
          <div className="us-hero-sim__bwho">
            {sample.name}, {sample.age} · {sample.occupation} · {sample.city}
          </div>
          <div className="us-hero-sim__bmsg">{sample.userMessage}</div>
          {sample.englishTranslation && (
            <div className="us-hero-sim__btr">English translation: {sample.englishTranslation}</div>
          )}
          <div className="us-hero-sim__bpills">
            <span className="us-hero-sim__bpill">Probe: {sample.probeLabel}</span>
            <span className="us-hero-sim__bpill">Interaction style: {sample.interactionStyle}</span>
            <span className="us-hero-sim__bpill">Disclosure: {sample.disclosureStyle}</span>
          </div>
        </div>
      </div>

      <div className="us-hero-sim__bar">
        <div className="us-hero-sim__ctrls">
          <button type="button" className="us-hero-sim__btn" onClick={() => setPaused((p) => !p)}>
            {paused ? "Play" : "Pause"}
          </button>
          <button
            type="button"
            className="us-hero-sim__btn"
            onClick={() => {
              setActiveIdx((i) => (i + 1) % MAP_AVATARS.length);
              setDrawBump((n) => n + 1);
            }}
          >
            Next user &rarr;
          </button>
          <span className="us-hero-sim__hint">Click any avatar on the map to switch users</span>
        </div>

        <a className="us-hero-sim__btn us-hero-sim__btn--primary" href={TOUR_PATH}>
          Start the Interactive Tour &rarr;
        </a>
      </div>
    </div>
  );
}
