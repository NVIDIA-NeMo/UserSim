/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Canvas drawing for the globe-style components: a dotted globe built from Natural Earth country shapes,
// the agent under test as a small bot, a conversation's line between a person and the agent, and a
// simulated person's face. Nothing here touches `window` or `document` at import time, so it is safe
// under SSR; call these from effects or event handlers only.

import { NATURAL_EARTH_110M, NATURAL_EARTH_PRECISION } from "./natural-earth-110m";
import { GLOBE_COLORS, globeColors } from "./globe-colors";
import type { PersonLook } from "./pixel-art";

export { GLOBE_COLORS };

const TAU = Math.PI * 2;
const DEG = Math.PI / 180;

export const clamp = (v: number, lo: number, hi: number): number => Math.max(lo, Math.min(hi, v));
const ease = (t: number): number => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

// one MediaQueryList per page; reading .matches stays live if the setting changes
let REDUCED_MQ: MediaQueryList | null = null;
export function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || !window.matchMedia) return false;
  REDUCED_MQ = REDUCED_MQ ?? window.matchMedia("(prefers-reduced-motion: reduce)");
  return REDUCED_MQ.matches;
}


interface Vec {
  x: number;
  y: number;
  z: number;
}

const vec = (lon: number, lat: number): Vec => {
  const a = lon * DEG;
  const b = lat * DEG;
  return { x: Math.cos(b) * Math.sin(a), y: Math.sin(b), z: Math.cos(b) * Math.cos(a) };
};

const bez = (e: number, x0: number, y0: number, mx: number, my: number, x1: number, y1: number): [number, number] => [
  (1 - e) * (1 - e) * x0 + 2 * (1 - e) * e * mx + e * e * x1,
  (1 - e) * (1 - e) * y0 + 2 * (1 - e) * e * my + e * e * y1,
];

export function roundRect(g: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
  g.beginPath();
  g.moveTo(x + r, y);
  g.arcTo(x + w, y, x + w, y + h, r);
  g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r);
  g.arcTo(x, y, x + w, y, r);
  g.closePath();
}

interface MonoOpts {
  px?: number;
  w?: number;
  c: string;
  a?: number;
  al?: CanvasTextAlign;
}

export function monoText(g: CanvasRenderingContext2D, s: string, x: number, y: number, o: MonoOpts): void {
  g.font = `${o.w ?? 600} ${o.px ?? 10}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  g.fillStyle = o.c;
  g.textAlign = o.al ?? "left";
  g.globalAlpha = o.a ?? 1;
  g.fillText(s, x, y);
  g.globalAlpha = 1;
}

function glowDot(g: CanvasRenderingContext2D, x: number, y: number, rad: number, rgb: string, alpha: number): void {
  const rg = g.createRadialGradient(x, y, 0, x, y, rad);
  rg.addColorStop(0, `rgba(${rgb},${alpha.toFixed(3)})`);
  rg.addColorStop(1, `rgba(${rgb},0)`);
  g.fillStyle = rg;
  g.beginPath();
  g.arc(x, y, rad, 0, TAU);
  g.fill();
}

// ---- the world, built once from Natural Earth

interface Ring {
  lonlat: Float32Array; // lon, lat pairs
  xyz: Float32Array; // unit vectors
  skip: Uint8Array | null; // segment i (vertex i to i+1) is not drawn: an antimeridian cut, or inside India's outline
  box: [number, number, number, number]; // min lon, min lat, max lon, max lat
  cap: [number, number, number, number]; // unit centre x, y, z, and minus the sine of the ring's angular radius
}

interface Country {
  a3: string;
  rings: Ring[];
  box: [number, number, number, number];
  /** Every ring's edges, filed by the 1-degree latitude bands they span: [x0, y0, x1, y1] per edge. */
  bands: Map<number, number[]>;
}

// even-odd needs only the edges that cross the point's latitude, and holes are rings too, so one edge list
// per latitude band covers all of a country's rings at once
function edgeBands(rings: Ring[]): Map<number, number[]> {
  const bands = new Map<number, number[]>();
  for (const r of rings) {
    const p = r.lonlat;
    const n = p.length / 2;
    for (let i = 0, j = n - 1; i < n; j = i++) {
      const lo = Math.floor(Math.min(p[2 * i + 1], p[2 * j + 1]));
      const hi = Math.floor(Math.max(p[2 * i + 1], p[2 * j + 1]));
      for (let b = lo; b <= hi; b += 1) {
        let e = bands.get(b);
        if (!e) bands.set(b, (e = []));
        e.push(p[2 * i], p[2 * i + 1], p[2 * j], p[2 * j + 1]);
      }
    }
  }
  return bands;
}

interface Dot extends Vec {
  land: boolean;
  country: number; // index into World.countries, -1 for sea
  size: number;
}

interface World {
  countries: Country[];
  dots: Dot[];
}

function decodeRing(s: string): Float32Array {
  const out: number[] = [];
  let i = 0;
  let lon = 0;
  let lat = 0;
  const next = (): number => {
    let shift = 0;
    let result = 0;
    let b: number;
    do {
      b = s.charCodeAt(i++) - 63;
      result |= (b & 0x1f) << shift;
      shift += 5;
    } while (b >= 0x20);
    return result & 1 ? ~(result >> 1) : result >> 1;
  };
  while (i < s.length) {
    lon += next();
    lat += next();
    out.push(lon / NATURAL_EARTH_PRECISION, lat / NATURAL_EARTH_PRECISION);
  }
  return Float32Array.from(out);
}

// even-odd test across every ring of a country, so holes stay holes
function inCountry(c: Country, lon: number, lat: number): boolean {
  const [x0, y0, x1, y1] = c.box;
  if (lon < x0 || lon > x1 || lat < y0 || lat > y1) return false;
  const e = c.bands.get(Math.floor(lat));
  if (!e) return false;
  let inside = false;
  for (let k = 0; k < e.length; k += 4) {
    const xi = e[k];
    const yi = e[k + 1];
    const xj = e[k + 2];
    const yj = e[k + 3];
    if (yi > lat !== yj > lat && lon < ((xj - xi) * (lat - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

// the smallest cap around the ring's mean direction that holds every vertex. A point within angle rho of the
// centre faces the viewer only if the centre's depth is above -sin(rho)
function ringCap(xyz: Float32Array): [number, number, number, number] {
  const n = xyz.length / 3;
  let x = 0;
  let y = 0;
  let z = 0;
  for (let i = 0; i < n; i += 1) {
    x += xyz[3 * i];
    y += xyz[3 * i + 1];
    z += xyz[3 * i + 2];
  }
  const m = Math.hypot(x, y, z) || 1;
  x /= m;
  y /= m;
  z /= m;
  let cos = 1;
  for (let i = 0; i < n; i += 1) cos = Math.min(cos, x * xyz[3 * i] + y * xyz[3 * i + 1] + z * xyz[3 * i + 2]);
  const sin = cos <= -1 ? 1 : Math.sqrt(Math.max(0, 1 - cos * cos));
  // a ring wider than a hemisphere around its centre is never skipped
  return [x, y, z, cos < 0 ? -2 : -sin];
}

let WORLD: World | null = null;
const MIN_STEP = 1.5; // px: border vertices closer together than this on screen are merged
const DOT_COUNT = 15000; // points on the whole sphere (land and a sprinkle of sea)

function world(): World {
  if (WORLD) return WORLD;
  const countries: Country[] = NATURAL_EARTH_110M.map((c) => {
    const rings: Ring[] = c.rings.map((s) => {
      const lonlat = decodeRing(s);
      const n = lonlat.length / 2;
      const xyz = new Float32Array(n * 3);
      const box: [number, number, number, number] = [180, 90, -180, -90];
      for (let i = 0; i < n; i += 1) {
        const lon = lonlat[2 * i];
        const lat = lonlat[2 * i + 1];
        const v = vec(lon, lat);
        xyz[3 * i] = v.x;
        xyz[3 * i + 1] = v.y;
        xyz[3 * i + 2] = v.z;
        box[0] = Math.min(box[0], lon);
        box[1] = Math.min(box[1], lat);
        box[2] = Math.max(box[2], lon);
        box[3] = Math.max(box[3], lat);
      }
      // a segment running along +-180 degrees is where Natural Earth cut a shape at the antimeridian, not a border
      let skip: Uint8Array | null = null;
      for (let i = 0; i < n; i += 1) {
        const j = (i + 1) % n;
        if (Math.abs(lonlat[2 * i]) > 179.9 && Math.abs(lonlat[2 * j]) > 179.9) {
          skip = skip ?? new Uint8Array(n);
          skip[i] = 1;
        }
      }
      return { lonlat, xyz, skip, box, cap: ringCap(xyz) };
    });
    const box: [number, number, number, number] = [
      Math.min(...rings.map((r) => r.box[0])),
      Math.min(...rings.map((r) => r.box[1])),
      Math.max(...rings.map((r) => r.box[2])),
      Math.max(...rings.map((r) => r.box[3])),
    ];
    return { a3: c.a3, rings, box, bands: edgeBands(rings) };
  });

  // India's outline is Natural Earth's point-of-view edition for India. Its neighbours' 110m shapes overlap it
  // in Jammu and Kashmir, so a dot there belongs to India and their border segments inside India are not drawn.
  const india = countries.findIndex((c) => c.a3 === "IND");
  if (india >= 0) {
    const ind = countries[india];
    countries.forEach((c, k) => {
      if (k === india || c.box[0] > ind.box[2] || c.box[2] < ind.box[0] || c.box[1] > ind.box[3] || c.box[3] < ind.box[1]) return;
      c.rings.forEach((r) => {
        const p = r.lonlat;
        const n = p.length / 2;
        const skip = r.skip ?? new Uint8Array(n);
        let any = r.skip !== null;
        for (let i = 0; i < n; i += 1) {
          const j = (i + 1) % n;
          if (inCountry(ind, (p[2 * i] + p[2 * j]) / 2, (p[2 * i + 1] + p[2 * j + 1]) / 2)) {
            skip[i] = 1;
            any = true;
          }
        }
        if (any) r.skip = skip;
      });
    });
  }
  const order = india >= 0 ? [india, ...countries.map((_, k) => k).filter((k) => k !== india)] : countries.map((_, k) => k);
  // the countries worth testing at each latitude band, in the same order
  const byBand = new Map<number, number[]>();
  for (const k of order) {
    for (const b of countries[k].bands.keys()) {
      let list = byBand.get(b);
      if (!list) byBand.set(b, (list = []));
      list.push(k);
    }
  }

  const dots: Dot[] = [];
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < DOT_COUNT; i += 1) {
    const y = 1 - ((i + 0.5) / DOT_COUNT) * 2;
    const r = Math.sqrt(1 - y * y);
    const th = golden * i;
    const x = Math.cos(th) * r;
    const z = Math.sin(th) * r;
    const lat = Math.asin(y) / DEG;
    const lon = Math.atan2(x, z) / DEG;
    let country = -1;
    for (const k of byBand.get(Math.floor(lat)) ?? []) {
      if (inCountry(countries[k], lon, lat)) {
        country = k;
        break;
      }
    }
    const land = country >= 0;
    if (land || (i * 7919) % 100 < 7) dots.push({ x, y, z, land, country, size: 0.75 + (((i * 2654435761) >>> 0) % 1000) / 2000 });
  }
  WORLD = { countries, dots };
  return WORLD;
}

// ---- the globe

export interface GlobeStop {
  name: string;
  /** Natural Earth ADM0_A3 code, or null when the country is too small for 1:110m (it is drawn as a pin only). */
  a3: string | null;
  lon: number;
  lat: number;
}

interface Layout {
  R: number;
  cx: number;
  cy: number;
  gap: number;
  /** The agent never orbits above this y, so the labels drawn above it stay on the canvas. */
  agentMinY?: number;
}

export interface GlobeOptions {
  layout: (w: number, h: number) => Layout;
  /** Degrees per second of steady spin. */
  spin?: number;
  onPick?: (stop: number) => void;
  /** The user pressed on, dragged or keyed the globe: a caller's auto-play should stop. */
  onInteract?: () => void;
}

export interface GlobeDrawOptions {
  active: number | null;
  /** 0..1: how lit the active country is. */
  lit: number;
  /** Faint threads from the other countries to this point (the agent). */
  threadsTo?: [number, number] | null;
  /** False holds the globe still (a turn in progress still finishes). */
  spin?: boolean;
}

export interface Globe {
  ctx: CanvasRenderingContext2D;
  size: () => [number, number];
  clear: () => void;
  draw: (now: number, o: GlobeDrawOptions) => void;
  project: (stop: number) => [number, number, number];
  turnTo: (stop: number) => number;
  visibleFor: (stop: number, ms: number) => number;
  agentAt: (stop: number | null, now: number) => [number, number, number];
  destroy: () => void;
}

export function createGlobe(canvas: HTMLCanvasElement, stops: readonly GlobeStop[], opts: GlobeOptions): Globe {
  const W0 = world();
  const reduced = prefersReducedMotion();
  const ctx = canvas.getContext("2d") as CanvasRenderingContext2D;
  const S = stops.map((s) => ({ ...s, v: vec(s.lon, s.lat), idx: s.a3 ? W0.countries.findIndex((c) => c.a3 === s.a3) : -1 }));
  const stopOf = new Map<number, number>();
  S.forEach((s, i) => {
    if (s.idx >= 0) stopOf.set(s.idx, i);
  });
  const otherRings = W0.countries.flatMap((c, k) => (stopOf.has(k) ? [] : c.rings));
  let W = 0;
  let H = 0;
  let LC: Layout = { R: 1, cx: 0, cy: 0, gap: 0 };
  const view = { yaw: -1.2, pitch: 0.35 };
  let turn: { t0: number; dur: number; y0: number; d: number; v0: number; v1: number; p0: number; p1: number } | null = null;
  let dragging: { x: number; y: number; yaw: number; pitch: number; moved: boolean } | null = null;
  const SPIN = ((opts.spin ?? 2.4) * DEG) / 1000;
  let vel = 0;
  let lastNow = 0;

  const geom = () => opts.layout(W, H);
  const fit = () => {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const r = canvas.getBoundingClientRect();
    W = r.width;
    H = r.height;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    LC = geom();
  };
  const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(fit) : null;
  ro?.observe(canvas);
  fit();

  // the view's rotation, recomputed only when the view moves
  const rot = { yaw: NaN, pitch: NaN, c: 1, s: 0, cp: 1, sp: 0 };
  const turnRot = () => {
    if (rot.yaw === view.yaw && rot.pitch === view.pitch) return rot;
    rot.yaw = view.yaw;
    rot.pitch = view.pitch;
    rot.c = Math.cos(view.yaw);
    rot.s = Math.sin(view.yaw);
    rot.cp = Math.cos(view.pitch);
    rot.sp = Math.sin(view.pitch);
    return rot;
  };
  const projectV = (x: number, y: number, z: number): [number, number, number] => {
    const L = LC;
    const { c, s, cp, sp } = turnRot();
    const x1 = x * c - z * s;
    const z1 = x * s + z * c;
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;
    return [L.cx + L.R * x1, L.cy - L.R * y2, z2];
  };

  // the dots as flat arrays, so a frame allocates nothing per dot. Dots that share a colour and an alpha step are
  // filled as one path, a few dozen fills a frame instead of one per dot
  const N = W0.dots.length;
  const DOT_STOP = new Int16Array(N); // -2 sea, -1 other land, else the stop of a User Sim country
  W0.dots.forEach((p, i) => {
    DOT_STOP[i] = (p.country >= 0 ? stopOf.get(p.country) : undefined) ?? (p.land ? -1 : -2);
  });
  const ALPHA_STEPS = 40;
  const KEYS = 2 * 4 * (ALPHA_STEPS + 1); // back/front x sea, land, User Sim country, active country x alpha step
  const dotKey = new Int16Array(N);
  const dotX = new Float32Array(N);
  const dotY = new Float32Array(N);
  const dotSize = new Float32Array(N);
  const keyStart = new Int32Array(KEYS + 1);
  const keyFill = new Int32Array(KEYS);
  const byKey = new Int32Array(N);
  const project = (i: number) => {
    const v = S[i].v;
    return projectV(v.x, v.y, v.z);
  };

  // turn so a country faces us. The yaw follows a Hermite curve: it starts from the current speed when that speed
  // goes the same way as the turn, and an eastward turn ends at the spin speed so the spin carries on without a
  // jolt. The speeds are capped so the turn never overshoots. Returns the turn's length in ms
  const turnTo = (i: number): number => {
    const s = S[i];
    const want = s.lon * DEG;
    const d = ((((want - view.yaw) % TAU) + 3 * Math.PI) % TAU) - Math.PI;
    const T = reduced ? 0 : clamp(1200 + (Math.abs(d) / DEG) * 26, 1200, 4600);
    const lim = T ? (3 * Math.abs(d)) / T : 0;
    turn = {
      t0: performance.now(),
      dur: T,
      y0: view.yaw,
      d,
      v0: d >= 0 ? clamp(vel, 0, lim) : clamp(vel, -lim, 0),
      v1: d > 0 ? Math.min(SPIN, lim) : 0,
      p0: view.pitch,
      p1: clamp(s.lat * 0.6, -8, 30) * DEG,
    };
    return T;
  };

  // how well a stop stays in view over the next ms of steady spin: its lowest facing value now, halfway and at the end.
  // During a turn the view is judged from where the turn ends, since that is where the globe is going
  const visibleFor = (i: number, ms: number): number => {
    const v = S[i].v;
    const yaw0 = turn ? turn.y0 + turn.d : view.yaw;
    const pitch = turn ? turn.p1 : view.pitch;
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);
    let m = 1;
    for (const k of [0, 0.5, 1]) {
      const y = yaw0 + SPIN * ms * k;
      const z1 = v.x * Math.sin(y) + v.z * Math.cos(y);
      m = Math.min(m, v.y * sp + z1 * cp);
    }
    return m;
  };

  // the agent hovers just outside the globe beside the country it is talking to, following it as the globe turns.
  // A damped spring on its angle, so it eases in and out; null holds still
  const orb = { th: -0.7, w: 0, t: 0 };
  const agentAt = (i: number | null, now: number): [number, number, number] => {
    const L = geom();
    const dt = orb.t ? clamp((now - orb.t) / 1000, 0, 0.1) : 0.016;
    orb.t = now;
    let want = orb.th;
    if (i !== null) {
      const q = project(i);
      want = Math.atan2(q[1] - L.cy + L.R * 0.3 * Math.sin(-0.7), q[0] - L.cx + L.R * 0.3 * Math.cos(-0.7));
    }
    const diff = ((((want - orb.th) % TAU) + 3 * Math.PI) % TAU) - Math.PI;
    if (reduced) orb.th = want;
    else {
      orb.w = clamp(orb.w + (4.8 * diff - 4.4 * orb.w) * dt, -1.8, 1.8);
      orb.th += orb.w * dt;
    }
    const r = L.R + L.gap;
    return [L.cx + Math.cos(orb.th) * r, Math.max(L.agentMinY ?? -Infinity, L.cy + Math.sin(orb.th) * r), Math.sin(orb.th)];
  };

  // country outlines on the facing side: every border faint, User Sim countries in a continuous green line
  const strokeRings = (rings: Ring[], strokeStyle: string, width: number) => {
    const L = LC;
    const { c, s, cp, sp } = turnRot();
    ctx.beginPath();
    for (const r of rings) {
      // the ring lies within cap degrees of its centre, so it is all out of sight when that centre is far enough behind
      const [ux, uy, uz, back] = r.cap;
      if (uy * sp + (ux * s + uz * c) * cp < back) continue;
      const p = r.xyz;
      const n = p.length / 3;
      let pen = false;
      let px = 0;
      let py = 0;
      let pz = -1;
      // a vertex closer than MIN_STEP px to the last one drawn is held back, and drawn only if the line ends there
      let lx = 0;
      let ly = 0;
      let held = false;
      for (let i = 0; i <= n; i += 1) {
        const k = i % n;
        const x = p[3 * k];
        const y = p[3 * k + 1];
        const z = p[3 * k + 2];
        const z1 = x * s + z * c;
        const qx = L.cx + L.R * (x * c - z * s);
        const qy = L.cy - L.R * (y * cp - z1 * sp);
        const qz = y * sp + z1 * cp;
        if (i > 0 && pz > 0 && qz > 0 && !(r.skip && r.skip[i - 1])) {
          if (!pen) {
            ctx.moveTo(px, py);
            lx = px;
            ly = py;
          }
          pen = true;
          if (Math.abs(qx - lx) + Math.abs(qy - ly) < MIN_STEP) held = true;
          else {
            ctx.lineTo(qx, qy);
            lx = qx;
            ly = qy;
            held = false;
          }
        } else {
          if (held) ctx.lineTo(px, py);
          pen = false;
          held = false;
        }
        px = qx;
        py = qy;
        pz = qz;
      }
      if (held) ctx.lineTo(px, py);
    }
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = width;
    ctx.lineJoin = "round";
    ctx.stroke();
  };

  const draw = (now: number, o: GlobeDrawOptions) => {
    const C = globeColors();
    const KEY_RGB = [C.sea, C.land, C.otherRgb, C.accentRgb];
    const dt = lastNow ? clamp(now - lastNow, 0, 100) : 16;
    lastNow = now;
    if (turn && !dragging) {
      const u = turn.dur ? clamp((now - turn.t0) / turn.dur, 0, 1) : 1;
      const T = turn.dur;
      const u2 = u * u;
      const u3 = u2 * u;
      view.yaw = turn.y0 + (u3 - 2 * u2 + u) * T * turn.v0 + (3 * u2 - 2 * u3) * turn.d + (u3 - u2) * T * turn.v1;
      vel = T ? ((3 * u2 - 4 * u + 1) * T * turn.v0 + (6 * u - 6 * u2) * turn.d + (3 * u2 - 2 * u) * T * turn.v1) / T : 0;
      view.pitch = turn.p0 + (turn.p1 - turn.p0) * ease(u);
      if (u >= 1) turn = null;
    } else if (!dragging && !reduced && o.spin !== false) {
      vel += (SPIN - vel) * Math.min(1, dt / 500);
      view.yaw += vel * dt;
    } else vel = 0;

    LC = geom();
    const L = LC;
    const act = o.active === null ? null : S[o.active];
    const lit = o.lit;
    const dot = Math.max(1, L.R / 195);

    // the dots, back of the globe first: each dot gets a key (side, colour, alpha step), then each key is one fill
    {
      const { c, s, cp, sp } = turnRot();
      const D = W0.dots;
      const actStop = act ? S.indexOf(act) : -1;
      keyStart.fill(0);
      for (let i = 0; i < N; i += 1) {
        const p = D[i];
        const z1 = p.x * s + p.z * c;
        const z = p.y * sp + z1 * cp;
        const st = DOT_STOP[i];
        const land = st !== -2;
        let cls = land ? 1 : 0;
        let a = z >= 0 ? (land ? 0.3 + 0.55 * z : 0.2 + 0.18 * z) : land ? 0.08 : 0.04;
        let grow = 1;
        if (st >= 0 && z > 0) {
          if (st === actStop) {
            cls = 3;
            a = (0.75 + 0.25 * z) * (0.85 + 0.15 * Math.sin(now / 260 + p.x * 40)) * lit + a * (1 - lit);
            grow = 1 + 0.3 * lit;
          } else {
            cls = 2;
            a = Math.max(a, 0.55 + 0.35 * z);
          }
        }
        const k = ((z >= 0 ? 1 : 0) * 4 + cls) * (ALPHA_STEPS + 1) + Math.round(clamp(a, 0, 1) * ALPHA_STEPS);
        dotKey[i] = k;
        keyStart[k + 1] += 1;
        dotX[i] = L.cx + L.R * (p.x * c - p.z * s);
        dotY[i] = L.cy - L.R * (p.y * cp - z1 * sp);
        dotSize[i] = dot * p.size * (z >= 0 ? 1 : 0.8) * grow * (land ? 1 : 0.8);
      }
      for (let k = 0; k < KEYS; k += 1) {
        keyStart[k + 1] += keyStart[k];
        keyFill[k] = keyStart[k];
      }
      for (let i = 0; i < N; i += 1) byKey[keyFill[dotKey[i]]++] = i;
      for (let k = 0; k < KEYS; k += 1) {
        const step = k % (ALPHA_STEPS + 1);
        if (!step || keyStart[k] === keyStart[k + 1]) continue;
        ctx.fillStyle = `rgba(${KEY_RGB[Math.floor(k / (ALPHA_STEPS + 1)) % 4]},${(step / ALPHA_STEPS).toFixed(3)})`;
        ctx.beginPath();
        for (let m = keyStart[k]; m < keyStart[k + 1]; m += 1) {
          const i = byKey[m];
          const sz = dotSize[i];
          ctx.rect(dotX[i] - sz / 2, dotY[i] - sz / 2, sz, sz);
        }
        ctx.fill();
      }
    }

    strokeRings(otherRings, C.border, 0.6);
    strokeRings(
      S.filter((s) => s.idx >= 0 && s !== act).flatMap((s) => W0.countries[s.idx].rings),
      `rgba(${C.otherRgb},0.95)`,
      1.1,
    );
    if (act && act.idx >= 0) strokeRings(W0.countries[act.idx].rings, `rgba(${C.accentRgb},${(0.6 + 0.4 * lit).toFixed(3)})`, 1.2 + 0.6 * lit);

    ctx.strokeStyle = C.rim;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(L.cx, L.cy, L.R + 1, 0, TAU);
    ctx.stroke();

    if (act) {
      const hq = projectV(act.v.x, act.v.y, act.v.z);
      if (hq[2] > 0) glowDot(ctx, hq[0], hq[1], L.R * 0.22, C.accentRgb, C.halo * lit * hq[2]);
    }

    // the other conversations going on at the same time: faint threads to the agent
    if (o.threadsTo) {
      const [ax, ay] = o.threadsTo;
      S.forEach((s, i) => {
        if (s === act) return;
        const q = project(i);
        if (q[2] < 0.15) return;
        const a2 = Math.min(1, (q[2] - 0.15) * 1.4);
        const mx = (q[0] + ax) / 2;
        const my = Math.min(q[1], ay) - L.R * 0.35;
        ctx.strokeStyle = `rgba(${C.accentRgb},${(0.09 * a2).toFixed(3)})`;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(q[0], q[1]);
        ctx.quadraticCurveTo(mx, my, ax, ay);
        ctx.stroke();
        if (!reduced) {
          const e = (now / 3600 + i * 0.29) % 1;
          const b = bez(e, q[0], q[1], mx, my, ax, ay);
          ctx.fillStyle = `rgba(${C.userRgb},${(0.5 * a2 * Math.sin(e * Math.PI)).toFixed(3)})`;
          ctx.beginPath();
          ctx.arc(b[0], b[1], 1.7, 0, TAU);
          ctx.fill();
        }
      });
    }

    // pins and labels, the active country first; a label that would overlap tries the other side, else stays off.
    // Reserve space around the orbiting agent so labels never sit underneath the bot icon or its caption.
    const placed: { x: number; y: number; w: number; h: number }[] = [];
    if (o.threadsTo) {
      const [ax, ay] = o.threadsTo;
      placed.push({ x: ax - 38, y: ay - 46, w: 76, h: 92 });
    }
    S.map((s, i) => {
      const q = project(i);
      return { s, x: q[0], y: q[1], z: q[2], on: s === act };
    })
      .filter((r) => r.z > 0.05)
      .sort((a1, b1) => Number(b1.on) - Number(a1.on) || b1.z - a1.z)
      .forEach((r) => {
        const a3 = clamp(r.z * 2, 0, 1);
        const pin = r.on ? 6 : 4;
        ctx.fillStyle = r.on ? C.accent : `rgba(${C.otherRgb},${a3.toFixed(3)})`;
        ctx.fillRect(r.x - pin / 2, r.y - pin / 2, pin, pin);
        if (r.on && !reduced) {
          const pr = (now / 1400) % 1;
          ctx.strokeStyle = `rgba(${C.accentRgb},${((1 - pr) * 0.8 * lit).toFixed(3)})`;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(r.x, r.y, 4 + pr * 16, 0, TAU);
          ctx.stroke();
        }
        const lab = r.s.name.toUpperCase();
        ctx.font = `${r.on ? 700 : 500} 10px ui-monospace, SFMono-Regular, Menlo, monospace`;
        const lw = ctx.measureText(lab).width;
        for (const [tx, al] of [
          [r.x + 8, "left"],
          [r.x - 8, "right"],
        ] as const) {
          const rc = { x: al === "left" ? tx : tx - lw, y: r.y - 7, w: lw, h: 13 };
          if (placed.some((p2) => rc.x < p2.x + p2.w + 4 && p2.x < rc.x + rc.w + 4 && rc.y < p2.y + p2.h && p2.y < rc.y + rc.h)) continue;
          placed.push(rc);
          monoText(ctx, lab, tx, r.y + 3.5, { w: r.on ? 700 : 500, c: r.on ? C.accent : C.dim, a: a3 * (r.on ? 1 : 0.85), al });
          break;
        }
      });
  };

  // drag to turn; a click (no drag) near a pin or on a highlighted country picks it
  const pick = (x: number, y: number): number | null => {
    let best: number | null = null;
    let bd = 22;
    S.forEach((_, i) => {
      const q = project(i);
      const d = Math.hypot(q[0] - x, q[1] - y);
      if (q[2] > 0 && d < bd) {
        bd = d;
        best = i;
      }
    });
    if (best !== null) return best;
    for (const p of W0.dots) {
      const st = p.country >= 0 ? stopOf.get(p.country) : undefined;
      if (st === undefined) continue;
      const q = projectV(p.x, p.y, p.z);
      if (q[2] > 0 && Math.hypot(q[0] - x, q[1] - y) < 6) return st;
    }
    return null;
  };
  const onDown = (e: PointerEvent) => {
    if (e.button !== 0) return;
    opts.onInteract?.();
    canvas.setPointerCapture(e.pointerId);
    dragging = { x: e.clientX, y: e.clientY, yaw: view.yaw, pitch: view.pitch, moved: false };
    turn = null;
  };
  const onMove = (e: PointerEvent) => {
    if (!dragging) return;
    const L = geom();
    const dx = e.clientX - dragging.x;
    const dy = e.clientY - dragging.y;
    if (Math.hypot(dx, dy) > 4) dragging.moved = true;
    view.yaw = dragging.yaw - dx / L.R;
    view.pitch = clamp(dragging.pitch + dy / L.R, -0.9, 0.9);
  };
  const onUp = (e: PointerEvent) => {
    const d = dragging;
    dragging = null;
    if (!d) return;
    if (d.moved) return;
    const rc = canvas.getBoundingClientRect();
    const hit = pick(e.clientX - rc.left, e.clientY - rc.top);
    if (hit !== null) opts.onPick?.(hit);
  };
  const onKey = (e: KeyboardEvent) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    turn = null;
    view.yaw += e.key === "ArrowLeft" ? 0.15 : -0.15;
    opts.onInteract?.();
  };
  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onMove);
  const onCancel = () => {
    dragging = null;
  };
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", onCancel);
  canvas.addEventListener("keydown", onKey);

  return {
    ctx,
    size: () => [W, H],
    clear: () => {
      if (!W) fit();
      ctx.clearRect(0, 0, W, H);
    },
    draw,
    project,
    turnTo,
    visibleFor,
    agentAt,
    destroy: () => {
      ro?.disconnect();
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerup", onUp);
      canvas.removeEventListener("pointercancel", onCancel);
      canvas.removeEventListener("keydown", onKey);
    },
  };
}

// ---- one conversation in time. TL is in ms from the start of the conversation
export interface Timeline {
  say: number;
  sayDur: number;
  fly: number;
  flyDur: number;
  reply: number;
  replyDur: number;
}

export type AgentPhase = "idle" | "wait" | "read" | "think" | "write";

export const phaseAt = (tt: number, TL: Timeline): AgentPhase =>
  tt < TL.say ? "idle" : tt < TL.fly ? "wait" : tt < TL.fly + TL.flyDur ? "read" : tt < TL.reply ? "think" : tt < TL.reply + TL.replyDur ? "write" : "idle";

// ---- the agent under test, as a small bot whose face is a screen showing what it is doing
function textLines(g: CanvasRenderingContext2D, ax: number, ay: number, r: number, rgb: string, prog: number, caret: boolean, now: number): void {
  const lw = r * 1.08;
  const lx = ax - lw / 2;
  const lh = Math.max(2, r * 0.12);
  const gap = r * 0.27;
  const widths = [1, 0.82, 0.52];
  for (let i = 0; i < 3; i += 1) {
    const y = ay + (i - 1) * gap - lh / 2;
    const k = clamp(prog - i, 0, 1);
    g.fillStyle = `rgba(${rgb},0.28)`;
    roundRect(g, lx, y, lw * widths[i], lh, lh / 2);
    g.fill();
    if (k > 0) {
      g.fillStyle = `rgba(${rgb},0.95)`;
      roundRect(g, lx, y, Math.max(lh, lw * widths[i] * k), lh, lh / 2);
      g.fill();
    }
    if (caret && k > 0 && k < 1 && Math.floor(now / 380) % 2) {
      g.fillStyle = `rgb(${rgb})`;
      g.fillRect(lx + lw * widths[i] * k + 1.5, y - lh * 0.6, Math.max(1.5, r * 0.07), lh * 2.2);
    }
  }
}

export interface AgentOptions {
  r?: number;
  label?: string;
  labelsAbove?: boolean;
}

export function drawAgent(g: CanvasRenderingContext2D, ax: number, ay: number, phase: AgentPhase, now: number, o: AgentOptions = {}): void {
  const C = globeColors();
  const reduced = prefersReducedMotion();
  const r = o.r ?? 20;
  const wob = reduced ? 0 : 1;
  const glow = phase === "write" ? 0.34 + 0.08 * Math.sin(now / 420) * wob : phase === "think" || phase === "read" ? 0.28 : 0.16 + 0.06 * Math.sin(now / 700) * wob;
  glowDot(g, ax, ay, r * 2.6, C.agentRgb, glow);

  const w = r * 1.9;
  const h = r * 1.55;
  const x = ax - w / 2;
  const y = ay - h / 2 + r * 0.08;
  const tip = y - r * 0.5;
  const busy = phase === "write" || phase === "think";
  g.strokeStyle = C.agent;
  g.lineWidth = 2;
  g.beginPath();
  g.moveTo(ax, y);
  g.lineTo(ax, tip + r * 0.12);
  g.stroke();
  g.fillStyle = `rgba(${C.agentRgb},${busy && !reduced ? (0.55 + 0.45 * Math.sin(now / 160)).toFixed(3) : 1})`;
  g.beginPath();
  g.arc(ax, tip, r * 0.13, 0, TAU);
  g.fill();
  g.fillStyle = C.agent;
  roundRect(g, x - r * 0.2, ay - r * 0.17, r * 0.24, r * 0.5, r * 0.07);
  g.fill();
  roundRect(g, x + w - r * 0.04, ay - r * 0.17, r * 0.24, r * 0.5, r * 0.07);
  g.fill();
  g.fillStyle = C.card;
  roundRect(g, x, y, w, h, r * 0.38);
  g.fill();
  g.stroke();
  g.fillStyle = `rgba(${C.agentRgb},0.1)`;
  roundRect(g, x + r * 0.2, y + r * 0.2, w - r * 0.4, h - r * 0.4, r * 0.24);
  g.fill();

  const fy = ay + r * 0.08;
  if (phase === "read") textLines(g, ax, fy, r, C.userRgb, reduced ? 3 : ((now / 1300) % 1) * 3.4, false, now);
  else if (phase === "write") textLines(g, ax, fy, r, C.agentRgb, reduced ? 3 : ((now / 1900) % 1) * 3.6, true, now);
  else if (phase === "think") {
    for (let j = 0; j < 3; j += 1) {
      const an = (now / 260) * wob + j * 2.094;
      g.fillStyle = C.agent;
      g.beginPath();
      g.arc(ax + Math.cos(an) * r * 0.45, fy + Math.sin(an) * r * 0.45, r * 0.12, 0, TAU);
      g.fill();
    }
  } else monoText(g, "A", ax, fy + r * 0.3, { px: Math.round(r * 0.85), w: 800, c: C.agent, al: "center" });

  const top = o.labelsAbove ? fy - r * 1.5 - 4 : 0;
  monoText(g, o.label ?? "MODEL / AGENT", ax, o.labelsAbove ? top - 13 : fy + r + 14, { px: 9.5, c: C.dim, al: "center" });
  const st: Partial<Record<AgentPhase, [string, string]>> = { read: ["READING", C.user], think: ["THINKING", C.dim], write: ["WRITING", C.agent] };
  const s = st[phase];
  if (s) monoText(g, s[0], ax, o.labelsAbove ? top : fy + r + 27, { px: 9, w: 700, c: s[1], al: "center" });
}

// ---- one conversation's line: the person's words travel in (blue), the agent's come back (red)
function bubble(g: CanvasRenderingContext2D, x: number, y: number, s: number, rgb: string): void {
  const w = 24 * s;
  const h = 15 * s;
  g.fillStyle = `rgba(${rgb},0.95)`;
  roundRect(g, x - w / 2, y - h / 2, w, h, 4 * s);
  g.fill();
  g.beginPath();
  g.moveTo(x - w / 2 + 4 * s, y + h / 2 - 1);
  g.lineTo(x - w / 2 + 2 * s, y + h / 2 + 5 * s);
  g.lineTo(x - w / 2 + 10 * s, y + h / 2 - 1);
  g.closePath();
  g.fill();
  g.fillStyle = "rgba(255,255,255,0.86)";
  for (let k = 0; k < 3; k += 1) g.fillRect(x - w / 2 + 4 * s, y - h / 2 + 3.6 * s + k * 3 * s, (w - 8 * s) * (k === 2 ? 0.55 : 1), 1.4 * s);
}

export function drawFlow(g: CanvasRenderingContext2D, from: [number, number], to: [number, number], tt: number, TL: Timeline, lift = 60): void {
  const C = globeColors();
  const reduced = prefersReducedMotion();
  const [px, py] = from;
  const [ax, ay] = to;
  const mx = (px + ax) / 2;
  const my = Math.min(py, ay) - lift;
  if (tt < TL.say * 0.8) return;
  g.strokeStyle = `rgba(${C.accentRgb},0.45)`;
  g.lineWidth = 1.2;
  g.setLineDash([4, 4]);
  g.beginPath();
  g.moveTo(px, py);
  g.quadraticCurveTo(mx, my, ax, ay);
  g.stroke();
  g.setLineDash([]);
  if (reduced) return;
  const words = (a0: number, a1: number, dir: number, rgb: string) => {
    for (let j = 0; j < 7; j += 1) {
      const e = ((tt - a0) / 900 + j / 7) % 1;
      const born = tt - e * 900;
      if (tt < a0 || born < a0 || born > a1) continue;
      const b = bez(dir > 0 ? e : 1 - e, px, py, mx, my, ax, ay);
      const w = 5 + ((j * 5) % 4) * 3;
      g.fillStyle = `rgba(${rgb},${(0.85 * Math.sin(e * Math.PI)).toFixed(3)})`;
      roundRect(g, b[0] - w / 2, b[1] - 2, w, 4, 2);
      g.fill();
    }
  };
  words(TL.say + 200, TL.say + TL.sayDur, 1, C.userRgb);
  words(TL.reply, TL.reply + TL.replyDur, -1, C.agentRgb);
  const fk = clamp((tt - TL.fly) / TL.flyDur, 0, 1);
  if (fk > 0 && fk < 1) {
    const b = bez(ease(fk), px, py, mx, my, ax, ay);
    bubble(g, b[0], b[1], 1, C.userRgb);
  }
  const rk = clamp((tt - TL.reply - TL.replyDur) / 600, 0, 1);
  if (rk > 0 && rk < 1) {
    const b = bez(1 - ease(rk), px, py, mx, my, ax, ay);
    bubble(g, b[0], b[1], 0.9, C.agentRgb);
  }
}

// ---- a simulated person: a flat face drawn from the same look the pixel-art sprites use, inside a dotted ring.
// Faint scan lines mark it as rendered, not photographed
function shade(hex: string, d: number): string {
  const n = parseInt(hex.slice(1), 16);
  const f = (c: number) => clamp(c + d, 0, 255);
  return `rgb(${f(n >> 16)},${f((n >> 8) & 255)},${f(n & 255)})`;
}

export function drawFace(g: CanvasRenderingContext2D, x: number, y: number, r: number, lk: PersonLook, now: number, talking: boolean, seed = 0): void {
  const C = globeColors();
  const u = r / 10;
  const S = lk.skin;
  const Hc = lk.hair;
  const hs = lk.hairStyle;
  const hx = x;
  const hy = y - 1.4 * u;
  const ell = (cx: number, cy: number, rx: number, ry: number, c: string, a0 = 0, a1 = TAU) => {
    g.fillStyle = c;
    g.beginPath();
    g.ellipse(cx, cy, rx, ry, 0, a0, a1);
    g.fill();
  };
  g.save();
  g.beginPath();
  g.arc(x, y, r, 0, TAU);
  g.clip();
  g.fillStyle = C.card;
  g.fillRect(x - r, y - r, 2 * r, 2 * r);
  g.fillStyle = `rgba(${C.userRgb},0.12)`;
  g.fillRect(x - r, y - r, 2 * r, 2 * r);
  if (hs === 1) {
    g.fillStyle = Hc;
    g.beginPath();
    g.moveTo(hx - 4.3 * u, hy - u);
    g.lineTo(hx - 4.6 * u, hy + 5 * u);
    g.lineTo(hx + 4.6 * u, hy + 5 * u);
    g.lineTo(hx + 4.3 * u, hy - u);
    g.fill();
  }
  if (hs === 2) ell(hx + 4.2 * u, hy + 0.4 * u, 1.3 * u, 2.4 * u, Hc);
  if (hs === 4) {
    for (let k = 0; k < 9; k += 1) {
      const an = Math.PI * (1.05 + (k * 0.9) / 8);
      ell(hx + Math.cos(an) * 3.9 * u, hy - 0.3 * u + Math.sin(an) * 4.1 * u, 1.6 * u, 1.6 * u, Hc);
    }
  }
  if (hs === 6) {
    ell(hx, hy + 0.3 * u, 5 * u, 5.5 * u, lk.scarf);
    g.fillStyle = lk.scarf;
    g.fillRect(hx - 5 * u, hy + 0.3 * u, 10 * u, 6 * u);
  }
  const Cl = lk.cloth;
  ell(x, y + 10.2 * u, 7.6 * u, 5.4 * u, Cl);
  if (lk.top === "shirt") {
    g.fillStyle = "#ffffff";
    g.beginPath();
    g.moveTo(hx - 1.8 * u, y + 5 * u);
    g.lineTo(hx, y + 7.4 * u);
    g.lineTo(hx + 1.8 * u, y + 5 * u);
    g.fill();
  }
  if (lk.top === "jacket" || lk.top === "kurta") {
    g.fillStyle = lk.inner;
    g.fillRect(hx - 1.1 * u, y + 5.2 * u, 2.2 * u, 6 * u);
  }
  if (lk.top === "hoodie") {
    g.strokeStyle = shade(Cl, -30);
    g.lineWidth = Math.max(1, 0.7 * u);
    g.beginPath();
    g.ellipse(hx, y + 5.6 * u, 3 * u, 1.4 * u, 0, 0, Math.PI);
    g.stroke();
  }
  if (lk.top === "sweater") {
    g.fillStyle = shade(Cl, -25);
    g.fillRect(x - 8 * u, y + 7.8 * u, 16 * u, 0.7 * u);
  }
  g.fillStyle = shade(S, -22);
  g.fillRect(hx - 1.3 * u, hy + 3 * u, 2.6 * u, 2.4 * u);
  if (hs !== 6) {
    ell(hx - 3.7 * u, hy + 0.5 * u, 0.8 * u, 1.1 * u, shade(S, -12));
    ell(hx + 3.7 * u, hy + 0.5 * u, 0.8 * u, 1.1 * u, shade(S, -12));
  }
  if (lk.earring && hs !== 6) ell(hx - 3.8 * u, hy + 1.8 * u, 0.45 * u, 0.45 * u, "#f5c542");
  ell(hx, hy, 3.6 * u, 4.2 * u, S);
  const cap = (c: string) => {
    g.fillStyle = c;
    g.beginPath();
    g.ellipse(hx, hy - 0.3 * u, 3.9 * u, 4.4 * u, 0, Math.PI, TAU);
    g.quadraticCurveTo(hx + u, hy - 2.6 * u, hx - 3.9 * u, hy - 0.3 * u);
    g.fill();
  };
  if (hs === 0 || hs === 1 || hs === 2 || hs === 4) cap(Hc);
  if (hs === 3) {
    cap(Hc);
    ell(hx + 0.8 * u, hy - 4.2 * u, 2.4 * u, 1.3 * u, Hc);
  }
  if (hs === 5) {
    ell(hx - 3.3 * u, hy - 0.8 * u, 0.9 * u, 1.6 * u, Hc);
    ell(hx + 3.3 * u, hy - 0.8 * u, 0.9 * u, 1.6 * u, Hc);
  }
  if (hs === 6) {
    g.strokeStyle = shade(lk.scarf, 30);
    g.lineWidth = Math.max(1, 0.5 * u);
    g.beginPath();
    g.ellipse(hx, hy + 0.2 * u, 3.9 * u, 4.5 * u, 0, 0, TAU);
    g.stroke();
  }
  if (hs === 7) {
    ell(hx, hy - 2.6 * u, 4.2 * u, 2.8 * u, lk.scarf, Math.PI, TAU);
    g.fillStyle = shade(lk.scarf, -30);
    g.fillRect(hx - 4.2 * u, hy - 2.9 * u, 8.4 * u, u);
  }
  if (lk.beard) {
    g.fillStyle = Hc;
    g.beginPath();
    g.ellipse(hx, hy + u, 3.6 * u, 3.2 * u, 0, 0, Math.PI);
    g.fill();
  }
  const reduced = prefersReducedMotion();
  const blink = !reduced && (now + seed * 977) % 4200 < 130;
  const ey = hy + 0.1 * u;
  const ink = "#1d1a17";
  for (const dx of [-1.4, 1.4]) {
    if (blink) {
      g.fillStyle = ink;
      g.fillRect(hx + dx * u - 0.6 * u, ey, 1.2 * u, Math.max(1, 0.25 * u));
    } else ell(hx + dx * u, ey, 0.48 * u, 0.55 * u, ink);
  }
  g.strokeStyle = hs === 6 || hs === 7 ? "#4a3428" : shade(Hc, -10);
  g.lineWidth = Math.max(1, 0.45 * u);
  g.lineCap = "round";
  for (const dx of [-1.4, 1.4]) {
    g.beginPath();
    g.moveTo(hx + dx * u - 0.8 * u, ey - 1.3 * u);
    g.lineTo(hx + dx * u + 0.8 * u, ey - 1.4 * u);
    g.stroke();
  }
  if (lk.glasses) {
    g.strokeStyle = "#2a2f36";
    g.lineWidth = Math.max(1, 0.38 * u);
    for (const dx of [-1.45, 1.45]) {
      g.beginPath();
      g.arc(hx + dx * u, ey, 1.1 * u, 0, TAU);
      g.stroke();
    }
    g.beginPath();
    g.moveTo(hx - 0.35 * u, ey);
    g.lineTo(hx + 0.35 * u, ey);
    g.stroke();
  }
  const my = hy + 2.1 * u;
  if (talking && !reduced && Math.floor(now / 150) % 2 === 0) ell(hx, my, 0.9 * u, 0.6 * u, "#7a2a2a");
  else {
    g.strokeStyle = lk.beard ? shade(Hc, -25) : shade(S, -55);
    g.lineWidth = Math.max(1, 0.4 * u);
    g.beginPath();
    g.arc(hx, my - 0.9 * u, 1.1 * u, 0.25 * Math.PI, 0.75 * Math.PI);
    g.stroke();
  }
  g.lineCap = "butt";
  g.fillStyle = `rgba(${C.userRgb},0.06)`;
  for (let sy = y - r; sy < y + r; sy += Math.max(2, 1.2 * u)) g.fillRect(x - r, sy, 2 * r, Math.max(0.6, 0.25 * u));
  g.restore();
}

/** A person token: their face in a ring of dots, the mark of a simulated user. The dots spin while they talk. */
export function drawPerson(g: CanvasRenderingContext2D, x: number, y: number, look: PersonLook, now: number, r: number, talking: boolean, seed = 0): void {
  const C = globeColors();
  const moving = talking && !prefersReducedMotion();
  drawFace(g, x, y, r, look, now, moving, seed);
  g.strokeStyle = C.user;
  g.lineWidth = 2;
  g.beginPath();
  g.arc(x, y, r, 0, TAU);
  g.stroke();
  for (let i = 0; i < 18; i += 1) {
    const an = (i / 18) * TAU + (moving ? now / 900 : 0);
    const a = moving ? 0.35 + 0.4 * Math.abs(Math.sin(now / 180 + i)) : 0.25;
    g.fillStyle = `rgba(${C.userRgb},${a.toFixed(3)})`;
    g.fillRect(x + Math.cos(an) * (r + 5) - 1, y + Math.sin(an) * (r + 5) - 1, 2, 2);
  }
}
