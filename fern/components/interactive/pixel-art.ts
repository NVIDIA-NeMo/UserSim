/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { LocaleCode } from "./story-data";

export interface PersonLook {
  key: string;
  skin: string;
  hair: string;
  hairStyle: number;
  cloth: string;
  pants: string;
  shoes: string;
  top: "tee" | "hoodie" | "shirt" | "sweater" | "jacket" | "kurta";
  inner: string;
  tie: string;
  scarf: string;
  glasses: boolean;
  beard: boolean;
  earring: boolean;
  skirt: boolean;
  age: number;
}

interface PixelGrid {
  w: number;
  h: number;
  p: (string | null)[];
}

const OUT = "#231e19";
const SKIN = ["#f8dfcc", "#f1c9a8", "#e2b08a", "#cc936b", "#b0744c", "#8f5838", "#714329", "#50301d"];
const HAIR = ["#1f1a17", "#3d2a1d", "#5c3b22", "#8a5a2b", "#d8b15e", "#efd88f", "#a8432a", "#d9733a"];
const CLOTH = [
  "#7ab8e8",
  "#6fc276",
  "#ece6da",
  "#f2a65a",
  "#b48ae0",
  "#e46f6f",
  "#4f86c6",
  "#f5d76e",
  "#3f8f6e",
  "#9aa7b5",
  "#d65f8e",
  "#5a6b8c",
];
const PANTS = ["#33415e", "#2f2f35", "#6b4f3a", "#4a6b3b", "#8a8f99", "#c0466e", "#e8e4dc"];
const SHOES = ["#2b2b2b", "#5c3b22", "#e8e4dc", "#c0392b"];
const TOPS: readonly PersonLook["top"][] = ["tee", "tee", "hoodie", "shirt", "sweater", "jacket", "kurta"];

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashStr(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i += 1) {
    h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  }
  return h >>> 0;
}

function pick<T>(rng: () => number, arr: readonly T[]): T {
  return arr[Math.floor(rng() * arr.length)];
}

function shade(hex: string, d: number): string {
  const n = parseInt(hex.slice(1), 16);
  const f = (c: number) => clamp(c + d, 0, 255);
  return (
    "#" +
    [f(n >> 16), f((n >> 8) & 255), f(n & 255)]
      .map((v) => v.toString(16).padStart(2, "0"))
      .join("")
  );
}

function makeGrid(w: number, h: number): PixelGrid {
  return { w, h, p: new Array<string | null>(w * h).fill(null) };
}

function rect(g: PixelGrid, x: number, y: number, w: number, h: number, c: string): void {
  for (let j = y; j < y + h; j += 1) {
    for (let i = x; i < x + w; i += 1) {
      if (i >= 0 && j >= 0 && i < g.w && j < g.h) {
        g.p[j * g.w + i] = c;
      }
    }
  }
}

function outline(g: PixelGrid): PixelGrid {
  const q = g.p.slice();
  const dirs = [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
  ];
  for (let j = 0; j < g.h; j += 1) {
    for (let i = 0; i < g.w; i += 1) {
      if (q[j * g.w + i]) continue;
      for (const [dx, dy] of dirs) {
        const x = i + dx;
        const y = j + dy;
        if (x >= 0 && y >= 0 && x < g.w && y < g.h && q[y * g.w + x]) {
          g.p[j * g.w + i] = OUT;
          break;
        }
      }
    }
  }
  return g;
}

function bake(g: PixelGrid): HTMLCanvasElement {
  const c = document.createElement("canvas");
  c.width = g.w;
  c.height = g.h;
  const ctx = c.getContext("2d");
  if (ctx) {
    for (let k = 0; k < g.p.length; k += 1) {
      const col = g.p[k];
      if (col) {
        ctx.fillStyle = col;
        ctx.fillRect(k % g.w, Math.floor(k / g.w), 1, 1);
      }
    }
  }
  return c;
}

const SPRITE_CACHE = new Map<string, HTMLCanvasElement>();

function cachedSprite(key: string, build: () => HTMLCanvasElement): HTMLCanvasElement {
  const existing = SPRITE_CACHE.get(key);
  if (existing) return existing;
  const created = build();
  SPRITE_CACHE.set(key, created);
  return created;
}

export function makePersonLook(locale: LocaleCode, index: number, age: number): PersonLook {
  const rng = mulberry32(hashStr(`look|${locale}|${index}`));
  let hairStyle = Math.floor(rng() * 5);
  if (age > 58 && rng() < 0.35) hairStyle = 5;
  if (rng() < 0.08) hairStyle = 6;
  if (rng() < 0.07) hairStyle = 7;

  const isIndia = locale.startsWith("hi_") || locale === "en_IN";
  const top: PersonLook["top"] = isIndia && rng() < 0.38 ? "kurta" : pick(rng, TOPS.slice(0, 6));
  const skinPool =
    locale === "ja_JP" || locale === "ko_KR"
      ? SKIN.slice(0, 3)
      : isIndia
        ? SKIN.slice(2, 7)
        : SKIN;
  const hairPool =
    locale === "ja_JP" || locale === "ko_KR" || isIndia ? HAIR.slice(0, 2) : HAIR;

  const skin = pick(rng, skinPool);
  const hair = age > 62 && rng() < 0.65 ? "#c9c6bf" : pick(rng, hairPool);
  const cloth = pick(rng, CLOTH);
  const pants = pick(rng, PANTS);
  const shoes = pick(rng, SHOES);
  const inner = pick(rng, CLOTH);
  const tie = pick(rng, CLOTH);
  const scarf = pick(rng, CLOTH);
  const glasses = rng() < (age > 45 ? 0.42 : 0.18);
  const beard = hairStyle !== 1 && hairStyle !== 6 && rng() < 0.22;
  const earring = rng() < 0.22;
  const skirt = top !== "kurta" && rng() < 0.28;

  return {
    key: `${locale}-${index}-${age}`,
    skin,
    hair,
    hairStyle,
    cloth,
    pants,
    shoes,
    top,
    inner,
    tie,
    scarf,
    glasses,
    beard,
    earring,
    skirt,
    age,
  };
}

export function personSprite(
  lk: PersonLook,
  pose: "stand" | "walkA" | "walkB" = "stand",
  talk = false
): HTMLCanvasElement {
  return cachedSprite(`p|${lk.key}|${pose}|${talk}`, () => {
    const g = makeGrid(20, 29);
    const ox = 2;
    const oy = 3;
    const P = (x: number, y: number, w: number, h: number, c: string) => rect(g, ox + x, oy + y, w, h, c);
    const S = lk.skin;
    const SS = shade(S, -24);
    const SL = shade(S, 14);
    const H = lk.hair;
    const HS = shade(H, -28);
    const HL = shade(H, 26);
    const C = lk.cloth;
    const CS = shade(C, -26);
    const Pn = lk.pants;
    const PS = shade(Pn, -20);

    if (lk.hairStyle === 1) {
      P(2, 3, 1, 10, H);
      P(13, 3, 1, 10, H);
      P(3, 10, 1, 3, H);
      P(12, 10, 1, 3, H);
    }
    if (lk.hairStyle === 6) {
      P(2, 1, 12, 12, lk.scarf);
    }

    // Head
    P(4, 2, 8, 1, S);
    P(3, 3, 10, 7, S);
    P(4, 10, 8, 1, S);
    P(12, 4, 1, 6, SS);
    P(5, 10, 6, 1, SS);
    if (lk.hairStyle !== 1 && lk.hairStyle !== 6) {
      P(2, 5, 1, 2, S);
      P(13, 5, 1, 2, S);
      P(2, 6, 1, 1, SS);
      P(13, 6, 1, 1, SS);
    }
    if (lk.earring && lk.hairStyle !== 6) {
      P(2, 7, 1, 1, "#f5d76e");
      P(13, 7, 1, 1, "#f5d76e");
    }

    // Hair / headwear
    const cap = () => {
      P(4, 0, 8, 1, H);
      P(3, 1, 10, 2, H);
      P(6, 1, 3, 1, HL);
    };
    if (lk.hairStyle === 0) {
      cap();
      P(3, 3, 2, 1, H);
      P(9, 3, 4, 1, H);
      P(3, 4, 1, 2, H);
      P(12, 4, 1, 2, H);
    } else if (lk.hairStyle === 1) {
      cap();
      P(3, 3, 3, 1, H);
      P(10, 3, 3, 1, H);
      P(3, 4, 1, 3, H);
      P(12, 4, 1, 3, H);
    } else if (lk.hairStyle === 2) {
      cap();
      P(3, 3, 2, 1, H);
      P(10, 3, 3, 1, H);
      P(3, 4, 1, 2, H);
      P(12, 4, 1, 2, H);
      P(13, 2, 2, 2, H);
      P(14, 4, 1, 6, H);
      P(14, 4, 1, 1, "#d63c3c");
    } else if (lk.hairStyle === 3) {
      cap();
      P(6, -2, 4, 2, H);
      P(7, -2, 1, 1, HL);
      P(3, 3, 1, 3, H);
      P(12, 3, 1, 3, H);
    } else if (lk.hairStyle === 4) {
      P(2, -1, 12, 4, H);
      P(1, 1, 1, 5, H);
      P(14, 1, 1, 5, H);
      P(2, 3, 1, 4, H);
      P(13, 3, 1, 4, H);
      P(4, -1, 1, 1, HL);
      P(8, 0, 1, 1, HL);
      P(11, -1, 1, 1, HL);
    } else if (lk.hairStyle === 5) {
      P(3, 4, 1, 3, H);
      P(12, 4, 1, 3, H);
      P(4, 3, 1, 1, H);
      P(11, 3, 1, 1, H);
      P(6, 3, 3, 1, SL);
    } else if (lk.hairStyle === 6) {
      P(3, 2, 10, 1, lk.scarf);
      P(3, 3, 1, 8, lk.scarf);
      P(12, 3, 1, 8, lk.scarf);
      P(4, 11, 8, 1, lk.scarf);
      P(4, 2, 4, 1, shade(lk.scarf, 25));
    } else {
      P(3, 0, 10, 3, lk.scarf);
      P(9, 3, 6, 1, shade(lk.scarf, -30));
      P(5, 1, 2, 1, shade(lk.scarf, 25));
      P(3, 3, 1, 2, H);
      P(12, 3, 1, 2, H);
    }

    // Face
    const brow = lk.hairStyle >= 5 ? "#4a3428" : HS;
    P(4, 5, 2, 1, brow);
    P(9, 5, 2, 1, brow);
    P(4, 6, 2, 2, "#ffffff");
    P(9, 6, 2, 2, "#ffffff");
    P(5, 6, 1, 2, "#1d1a17");
    P(10, 6, 1, 2, "#1d1a17");
    if (lk.glasses) {
      const F = "#3a3a3a";
      P(3, 5, 4, 1, F);
      P(3, 8, 4, 1, F);
      P(3, 6, 1, 2, F);
      P(6, 6, 1, 2, F);
      P(8, 5, 4, 1, F);
      P(8, 8, 4, 1, F);
      P(8, 6, 1, 2, F);
      P(11, 6, 1, 2, F);
      P(7, 6, 1, 1, F);
    }
    P(7, 8, 1, 1, SS);
    if (lk.beard) {
      P(4, 9, 8, 2, H);
      P(3, 8, 1, 2, H);
      P(12, 8, 1, 2, H);
      P(5, 11, 6, 1, HS);
    }
    if (talk) {
      P(6, 9, 3, 1, "#5a1e1e");
      P(7, 10, 1, 1, "#c9545a");
    } else {
      P(6, 9, 3, 1, lk.beard ? HS : shade(S, -48));
    }
    P(6, 11, 4, 1, SS);

    // Torso
    const longSleeve = lk.top !== "tee";
    P(3, 12, 10, 7, C);
    P(12, 13, 1, 6, CS);
    if (longSleeve) {
      P(1, 12, 2, 6, C);
      P(13, 12, 2, 6, C);
      P(1, 17, 2, 1, CS);
      P(13, 17, 2, 1, CS);
    } else {
      P(1, 12, 2, 3, C);
      P(13, 12, 2, 3, C);
      P(1, 15, 2, 3, S);
      P(13, 15, 2, 3, S);
      P(14, 15, 1, 3, SS);
    }
    P(1, 18, 2, 1, S);
    P(13, 18, 2, 1, S);
    if (lk.top === "hoodie") {
      P(4, 11, 8, 1, CS);
      P(5, 16, 6, 2, CS);
      P(6, 13, 1, 2, "#eeeeee");
      P(9, 13, 1, 2, "#eeeeee");
    } else if (lk.top === "shirt") {
      P(5, 12, 2, 1, "#ffffff");
      P(9, 12, 2, 1, "#ffffff");
      P(7, 12, 2, 6, lk.tie);
    } else if (lk.top === "sweater") {
      P(3, 14, 10, 1, CS);
      P(3, 16, 10, 1, CS);
    } else if (lk.top === "jacket") {
      P(6, 12, 4, 7, lk.inner);
      P(5, 12, 1, 7, CS);
      P(10, 12, 1, 7, CS);
    } else if (lk.top === "kurta") {
      P(3, 19, 10, 2, C);
      P(7, 12, 2, 3, CS);
      P(7, 13, 1, 1, "#f5d76e");
      P(3, 20, 10, 1, CS);
    }

    // Legs & shoes
    const sh = lk.shoes;
    const legs = (lx: number, rx: number, ly = 20, lh = 3, rh = 3) => {
      P(lx, ly, 4, lh, Pn);
      P(rx, ly, 4, rh, Pn);
      P(lx + 3, ly, 1, lh, PS);
      P(rx + 3, ly, 1, rh, PS);
    };
    if (lk.top !== "kurta") P(3, 19, 10, 1, lk.skirt ? Pn : "#3a2f28");
    if (lk.skirt) {
      P(3, 19, 10, 3, Pn);
      P(3, 21, 10, 1, shade(Pn, -20));
      const a = pose === "walkA" ? -1 : pose === "walkB" ? 1 : 0;
      P(4 + a, 22, 2, 1, S);
      P(10 - a, 22, 2, 1, S);
      P(3 + a, 23, 4, 1, sh);
      P(9 - a, 23, 4, 1, sh);
    } else if (pose === "walkA") {
      legs(2, 10, 20, 3, 2);
      P(1, 23, 5, 1, sh);
      P(10, 22, 5, 1, sh);
    } else if (pose === "walkB") {
      legs(2, 10, 20, 2, 3);
      P(1, 22, 5, 1, sh);
      P(10, 23, 5, 1, sh);
    } else {
      legs(3, 9);
      P(2, 23, 5, 1, sh);
      P(9, 23, 5, 1, sh);
    }
    return bake(outline(g));
  });
}

export function assistantSprite(talk = false, blink = false): HTMLCanvasElement {
  return cachedSprite(`ai|${talk}|${blink}`, () => {
    const g = makeGrid(24, 30);
    const P = (x: number, y: number, w: number, h: number, c: string) => rect(g, 3 + x, 3 + y, w, h, c);
    // Antenna
    P(8, 0, 2, 2, "#76b900");
    // Head shell
    P(2, 2, 14, 1, "#ecefe8");
    P(1, 3, 16, 9, "#ecefe8");
    P(2, 12, 14, 1, "#cfd6c8");
    P(3, 4, 12, 7, "#161a14");
    // Eyes & mouth in NVIDIA green
    if (blink) {
      P(5, 7, 2, 1, "#9cd63a");
      P(11, 7, 2, 1, "#9cd63a");
    } else {
      P(5, 6, 2, 2, "#76b900");
      P(11, 6, 2, 2, "#76b900");
      P(5, 6, 1, 1, "#c8f576");
      P(11, 6, 1, 1, "#c8f576");
    }
    if (talk) {
      P(7, 8, 4, 2, "#76b900");
      P(8, 9, 2, 1, "#161a14");
    } else {
      P(7, 9, 4, 1, "#76b900");
    }
    // Body
    P(3, 14, 12, 8, "#2c342b");
    P(5, 16, 8, 4, "#1b211a");
    P(6, 17, 6, 2, "#76b900");
    // Arms
    P(1, 15, 2, 6, "#cfd6c8");
    P(15, 15, 2, 6, "#cfd6c8");
    // Legs
    P(5, 22, 3, 3, "#495446");
    P(10, 22, 3, 3, "#495446");
    return bake(outline(g));
  });
}

export function blitSprite(
  ctx: CanvasRenderingContext2D,
  spr: HTMLCanvasElement,
  x: number,
  y: number,
  scale: number,
  flip = false
): void {
  ctx.imageSmoothingEnabled = false;
  const w = spr.width * scale;
  const h = spr.height * scale;
  if (flip) {
    ctx.save();
    ctx.translate(Math.round(x), 0);
    ctx.scale(-1, 1);
    ctx.drawImage(spr, Math.round(-w / 2), Math.round(y - h), w, h);
    ctx.restore();
  } else {
    ctx.drawImage(spr, Math.round(x - w / 2), Math.round(y - h), w, h);
  }
}

// Coarse pixel world map polygons
const LANDS: readonly (readonly [number, number][])[] = [
  [[-168,66],[-162,70],[-140,70],[-125,70],[-95,72],[-80,73],[-62,66],[-56,52],[-66,45],[-70,42],[-76,35],[-81,31],[-80,25],[-82,27],[-84,30],[-90,30],[-97,27],[-97,22],[-92,18],[-87,21],[-88,16],[-83,10],[-79,8],[-82,8],[-86,12],[-92,14],[-105,20],[-110,23],[-112,30],[-117,32],[-121,35],[-124,40],[-124,48],[-130,54],[-140,60],[-152,58],[-160,58],[-165,62]],
  [[-45,60],[-52,65],[-56,72],[-66,77],[-60,82],[-30,83],[-20,75],[-22,70],[-38,65]],
  [[-79,8],[-72,12],[-62,10],[-52,5],[-35,-5],[-38,-13],[-40,-22],[-48,-26],[-53,-34],[-58,-38],[-65,-42],[-68,-50],[-70,-55],[-74,-50],[-73,-40],[-72,-30],[-70,-18],[-76,-14],[-81,-5],[-80,0],[-78,3]],
  [[-10,36],[-9,43],[-2,43],[-5,48],[2,51],[5,53],[8,55],[10,57],[5,58],[5,62],[12,66],[20,70],[28,71],[40,68],[60,70],[60,55],[50,46],[40,42],[30,41],[26,40],[23,36],[20,40],[16,38],[18,40],[13,45],[12,44],[16,41],[9,44],[3,43],[0,39],[-2,37],[-6,36]],
  [[26,41],[36,36],[35,32],[35,28],[39,21],[43,13],[45,13],[52,16],[57,19],[59,22],[57,23],[60,25],[67,25],[72,21],[73,16],[77,8],[80,13],[80,16],[87,22],[92,22],[94,16],[98,16],[98,8],[101,3],[104,1],[103,6],[100,13],[106,10],[109,12],[108,18],[106,21],[110,21],[117,24],[122,30],[121,35],[118,38],[122,40],[125,40],[127,38],[126,35],[129,35],[130,43],[135,44],[141,48],[140,54],[135,55],[143,59],[155,60],[163,62],[170,66],[180,68],[180,72],[140,74],[110,77],[100,79],[80,73],[60,70],[60,55],[50,46],[40,42]],
  [[130,31],[131,34],[136,35],[140,36],[141,39],[140,41],[142,43],[145,44],[141,45],[140,42],[139,38],[136,37],[132,35]],
  [[-5,50],[1,51],[2,53],[-1,55],[-2,57],[-3,59],[-6,58],[-5,55],[-3,54],[-5,52]],
  [[-10,52],[-6,52],[-6,55],[-8,55],[-10,54]],
  [[-17,15],[-17,21],[-13,27],[-10,30],[-6,35],[10,37],[11,33],[20,31],[25,32],[32,31],[34,28],[38,22],[43,12],[51,12],[50,8],[40,-3],[40,-10],[35,-20],[33,-26],[28,-33],[20,-35],[18,-30],[12,-17],[13,-8],[9,-1],[9,4],[5,6],[-4,5],[-8,4],[-13,8],[-16,11]],
  [[44,-25],[47,-25],[50,-15],[49,-12],[44,-17]],
  [[114,-22],[114,-34],[118,-35],[124,-33],[131,-31],[138,-35],[141,-38],[147,-38],[150,-37],[153,-28],[153,-25],[146,-19],[142,-11],[136,-12],[131,-11],[126,-14],[122,-18]],
  [[95,5],[98,4],[104,-2],[106,-6],[102,-4],[97,1]],
  [[109,1],[111,-3],[116,-4],[119,1],[117,7],[113,3]],
  [[105,-6],[114,-7],[114,-8],[106,-7]],
  [[131,-1],[141,-3],[150,-10],[141,-9],[137,-5]],
  [[172,-34],[175,-37],[178,-38],[174,-41],[172,-44],[167,-46],[171,-41]],
  [[120,18],[122,14],[124,12],[126,7],[122,8],[120,14]],
  [[80,6],[81,8],[80,10],[79,8]],
];

const MAP_COLS = 144;
const MAP_ROWS = 58;
const LAT0 = 80;
const DEG = 2.5;
let cachedLandMask: Uint8Array | null = null;

function getLandMask(): Uint8Array {
  if (cachedLandMask) return cachedLandMask;
  const c = document.createElement("canvas");
  c.width = MAP_COLS;
  c.height = MAP_ROWS;
  const g = c.getContext("2d");
  const mask = new Uint8Array(MAP_COLS * MAP_ROWS);
  if (g) {
    g.fillStyle = "#000";
    for (const poly of LANDS) {
      g.beginPath();
      poly.forEach(([lo, la], k) => {
        const x = (lo + 180) / DEG;
        const y = (LAT0 - la) / DEG;
        if (k === 0) g.moveTo(x, y);
        else g.lineTo(x, y);
      });
      g.closePath();
      g.fill();
    }
    const data = g.getImageData(0, 0, MAP_COLS, MAP_ROWS).data;
    for (let i = 0; i < mask.length; i += 1) {
      mask[i] = data[i * 4 + 3] > 90 ? 1 : 0;
    }
  }
  cachedLandMask = mask;
  return mask;
}

export interface MapPinDef {
  locale: LocaleCode;
  label: string;
  lon: number;
  lat: number;
}

export const WORLD_PINS: readonly MapPinDef[] = [
  { locale: "en_US", label: "USA", lon: -98, lat: 39 },
  { locale: "en_GB", label: "UK", lon: -2, lat: 53 },
  { locale: "fr_FR", label: "France", lon: 2, lat: 46.5 },
  { locale: "de_DE", label: "Germany", lon: 10, lat: 51 },
  { locale: "pt_BR", label: "Brazil", lon: -50, lat: -12 },
  { locale: "hi_Deva_IN", label: "India x3", lon: 78, lat: 21 },
  { locale: "en_SG", label: "Singapore", lon: 103.8, lat: 1.35 },
  { locale: "ko_KR", label: "Korea", lon: 127.8, lat: 36.3 },
  { locale: "ja_JP", label: "Japan", lon: 138, lat: 36.5 },
];

// Natural-geography polygons for the 9 shipped User Sim countries (highlighted in NVIDIA green)
const SHIPPED_COUNTRY_POLYS: readonly (readonly [number, number][])[] = [
  // Contiguous United States
  [[-124.7,48.4],[-123.0,49.0],[-95.0,49.0],[-89.5,48.0],[-84.5,46.5],[-82.5,42.5],[-79.0,43.2],[-75.0,45.0],[-71.0,45.0],[-67.0,47.2],[-67.0,44.8],[-70.5,42.0],[-74.0,40.5],[-75.5,35.2],[-80.5,32.0],[-80.1,25.5],[-81.8,25.2],[-82.7,28.0],[-84.5,30.0],[-89.5,29.3],[-94.0,29.7],[-97.2,26.0],[-99.5,27.5],[-103.0,29.0],[-106.5,31.8],[-111.0,31.3],[-114.8,32.7],[-117.1,32.5],[-120.5,34.5],[-122.5,38.0],[-124.4,42.0],[-124.7,48.4]],
  // Alaska
  [[-168.0,65.5],[-162.0,70.5],[-141.0,70.0],[-141.0,60.0],[-130.0,55.0],[-138.0,58.5],[-150.0,60.0],[-158.0,56.5],[-164.0,55.0],[-166.0,60.0],[-168.0,65.5]],
  // United Kingdom
  [[-5.8,50.0],[1.5,51.2],[1.8,52.8],[-1.2,55.0],[-2.0,57.8],[-4.5,58.6],[-6.2,57.5],[-5.0,54.8],[-4.8,51.6],[-5.8,50.0]],
  // France
  [[-4.8,48.4],[-1.5,49.5],[2.5,51.1],[7.8,49.0],[7.5,47.5],[6.8,45.8],[7.5,43.8],[3.2,42.4],[-1.8,43.3],[-1.2,46.0],[-4.8,48.4]],
  // Germany
  [[6.0,51.0],[8.5,54.0],[10.0,54.9],[14.2,53.9],[15.0,51.0],[13.8,48.5],[12.8,47.5],[10.0,47.4],[7.6,47.6],[8.2,49.0],[6.0,51.0]],
  // Brazil
  [[-73.5,-7.5],[-70.0,-4.0],[-67.0,2.0],[-60.0,5.2],[-51.0,4.0],[-48.0,0.0],[-41.0,-2.8],[-35.0,-6.0],[-35.0,-9.5],[-38.8,-13.0],[-39.5,-18.0],[-41.0,-22.8],[-48.5,-26.0],[-50.5,-30.5],[-53.4,-33.7],[-57.5,-30.0],[-54.5,-25.5],[-58.0,-20.0],[-60.5,-15.5],[-65.5,-11.0],[-70.0,-10.0],[-73.5,-7.5]],
  // India
  [[68.5,23.5],[71.0,27.0],[74.5,32.5],[77.5,35.5],[79.5,31.5],[81.5,29.0],[88.0,27.5],[92.5,27.5],[97.0,28.0],[94.5,23.5],[92.5,22.0],[89.0,21.8],[86.5,20.0],[83.0,17.5],[80.3,13.5],[79.8,10.0],[77.5,8.0],[75.5,11.5],[73.5,16.0],[72.8,20.5],[68.5,23.5]],
  // Singapore (slightly enlarged dot cluster so visible at world scale)
  [[102.5,2.5],[105.5,2.5],[105.5,0.0],[102.5,0.0]],
  // South Korea
  [[126.0,37.8],[128.6,38.4],[129.6,35.2],[128.0,34.6],[126.2,34.8],[126.0,37.8]],
  // Japan
  [[130.0,31.2],[131.5,33.5],[135.5,34.5],[139.8,35.2],[141.0,38.5],[141.5,41.3],[145.5,43.5],[142.0,45.3],[140.0,42.5],[139.5,38.5],[136.5,37.0],[132.0,34.8],[130.0,31.2]],
];

const DOT_COLS = 112;
const DOT_ROWS = 52;
const DOT_LAT_MAX = 78;
const DOT_LAT_MIN = -56;
let cachedDotWorld: Uint8Array | null = null; // 0=ocean, 1=land, 2=highlighted UserSim country

export function getDotWorldGrid(): { cols: number; rows: number; grid: Uint8Array } {
  if (cachedDotWorld) return { cols: DOT_COLS, rows: DOT_ROWS, grid: cachedDotWorld };
  const c = document.createElement("canvas");
  c.width = DOT_COLS;
  c.height = DOT_ROWS;
  const g = c.getContext("2d");
  const grid = new Uint8Array(DOT_COLS * DOT_ROWS);
  if (g) {
    const drawPolys = (polys: readonly (readonly [number, number][])[], val: number) => {
      g.clearRect(0, 0, DOT_COLS, DOT_ROWS);
      g.fillStyle = "#fff";
      for (const poly of polys) {
        g.beginPath();
        poly.forEach(([lon, lat], k) => {
          const x = ((lon + 180) / 360) * DOT_COLS;
          const y = ((DOT_LAT_MAX - lat) / (DOT_LAT_MAX - DOT_LAT_MIN)) * DOT_ROWS;
          if (k === 0) g.moveTo(x, y);
          else g.lineTo(x, y);
        });
        g.closePath();
        g.fill();
      }
      const data = g.getImageData(0, 0, DOT_COLS, DOT_ROWS).data;
      for (let i = 0; i < grid.length; i += 1) {
        if (data[i * 4 + 3] > 80) grid[i] = val;
      }
    };
    drawPolys(LANDS, 1);
    drawPolys(SHIPPED_COUNTRY_POLYS, 2);
  }
  cachedDotWorld = grid;
  return { cols: DOT_COLS, rows: DOT_ROWS, grid };
}

export function projectGeoToMap(
  lon: number,
  lat: number,
  ox: number,
  oy: number,
  mw: number,
  mh: number
): [number, number] {
  const x = ox + ((lon + 180) / 360) * mw;
  const y = oy + ((DOT_LAT_MAX - lat) / (DOT_LAT_MAX - DOT_LAT_MIN)) * mh;
  return [x, y];
}

export interface PinHit {
  x: number;
  y: number;
  r: number;
  locale: LocaleCode;
}

export function drawPixelWorldMap(
  ctx: CanvasRenderingContext2D,
  bx: number,
  by: number,
  bw: number,
  bh: number,
  activeLocale: LocaleCode,
  now: number
): PinHit[] {
  const mask = getLandMask();
  const cell = Math.max(2, Math.floor(Math.min(bw / MAP_COLS, bh / MAP_ROWS)));
  const mw = cell * MAP_COLS;
  const mh = cell * MAP_ROWS;
  const ox = bx + Math.floor((bw - mw) / 2);
  const oy = by + Math.floor((bh - mh) / 2);

  // Ocean backdrop
  ctx.fillStyle = "#193a4d";
  ctx.fillRect(ox, oy, mw, mh);

  const waveStep = Math.floor(now / 850);
  for (let r = 0; r < MAP_ROWS; r += 1) {
    for (let q = 0; q < MAP_COLS; q += 1) {
      const land = mask[r * MAP_COLS + q];
      if (land) {
        const edge =
          r === 0 ||
          r === MAP_ROWS - 1 ||
          !mask[(r - 1) * MAP_COLS + q] ||
          !mask[(r + 1) * MAP_COLS + q];
        ctx.fillStyle = edge ? "#4c7d2d" : (q + r) % 7 === 0 ? "#70ad42" : "#629c38";
        ctx.fillRect(ox + q * cell, oy + r * cell, cell, cell);
      } else if ((q * 3 + r * 5 + waveStep) % 43 === 0) {
        ctx.fillStyle = "#24526b";
        ctx.fillRect(ox + q * cell, oy + r * cell, cell, Math.max(1, Math.floor(cell / 2)));
      }
    }
  }

  const hits: PinHit[] = [];
  for (const pin of WORLD_PINS) {
    const isIndiaGroup = pin.locale === "hi_Deva_IN" && (activeLocale === "en_IN" || activeLocale === "hi_Deva_IN" || activeLocale === "hi_Latn_IN");
    const selected = pin.locale === activeLocale || isIndiaGroup;
    const x = ox + ((pin.lon + 180) / DEG) * cell;
    const y = oy + ((LAT0 - pin.lat) / DEG) * cell;
    const pulse = selected ? 2 + Math.sin(now / 220) * 1.5 : 0;
    const rad = Math.max(4.5, cell * 1.9) + pulse;

    // Pulse ring on active pin
    if (selected) {
      ctx.beginPath();
      ctx.arc(x, y, rad + 5, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(118, 185, 0, 0.7)";
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    // Pin dot
    ctx.beginPath();
    ctx.arc(x, y, rad, 0, Math.PI * 2);
    ctx.fillStyle = selected ? "#ffd84a" : "#76b900";
    ctx.fill();
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = "#121610";
    ctx.stroke();

    // Label pill for selected pin
    if (selected) {
      ctx.font = "700 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      const tw = ctx.measureText(pin.label).width;
      const lx = clamp(x - tw / 2 - 5, ox + 4, ox + mw - tw - 14);
      const ly = Math.max(oy + 4, y - rad - 22);
      ctx.fillStyle = "#121610";
      ctx.fillRect(lx, ly, tw + 10, 17);
      ctx.strokeStyle = "#76b900";
      ctx.lineWidth = 1;
      ctx.strokeRect(lx, ly, tw + 10, 17);
      ctx.fillStyle = "#eef6e4";
      ctx.fillText(pin.label, lx + 5, ly + 12);
    }

    hits.push({ x, y, r: 16, locale: pin.locale });
  }

  return hits;
}
