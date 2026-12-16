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
