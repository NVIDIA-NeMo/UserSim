/**
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { LocaleCode, PersonSex } from "./story-data";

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

export function makePersonLook(
  locale: LocaleCode,
  index: number,
  age: number,
  sex: PersonSex = "female"
): PersonLook {
  const rng = mulberry32(hashStr(`look|${locale}|${index}|${sex}`));
  const isEastAsia = locale === "ja_JP" || locale === "ko_KR";
  const isSingapore = locale === "en_SG";
  const isIndia = locale.startsWith("hi_") || locale === "en_IN";

  // Hair styles in drawFace:
  // 0 = short, 1 = long straight, 2 = bun/ponytail, 3 = quiff,
  // 4 = curly/textured, 5 = balding sides
  let hairStyle: number;
  if (sex === "female") {
    const femaleStyles = isEastAsia || isSingapore || isIndia ? [1, 2, 0] : [1, 2, 0, 4];
    hairStyle = pick(rng, femaleStyles);
  } else {
    const maleStyles = isEastAsia || isSingapore || isIndia ? [0, 3] : [0, 3, 4];
    hairStyle = pick(rng, maleStyles);
    if (age > 52 && rng() < 0.35) hairStyle = 5;
  }

  const top: PersonLook["top"] = isIndia && rng() < 0.4 ? "kurta" : pick(rng, TOPS.slice(0, 6));

  const skinPool = isEastAsia
    ? SKIN.slice(0, 3)
    : isSingapore
      ? SKIN.slice(0, 5)
      : isIndia
        ? SKIN.slice(2, 7)
        : locale === "pt_BR"
          ? SKIN.slice(1, 7)
          : SKIN.slice(0, 6);

  const hairPool =
    isEastAsia || isSingapore || isIndia
      ? HAIR.slice(0, 2)
      : locale === "pt_BR"
        ? HAIR.slice(0, 4)
        : HAIR.slice(0, 6);

  const skin = pick(rng, skinPool);
  const hair = age > 60 && rng() < 0.65 ? "#c9c6bf" : pick(rng, hairPool);
  const cloth = pick(rng, CLOTH);
  const pants = pick(rng, PANTS);
  const shoes = pick(rng, SHOES);
  const inner = pick(rng, CLOTH);
  const tie = pick(rng, CLOTH);
  const scarf = pick(rng, CLOTH);
  const glasses = rng() < (age > 45 ? 0.42 : 0.18);
  const beard =
    sex === "male" && age >= 24 && rng() < (isEastAsia ? 0.1 : isSingapore ? 0.15 : 0.32);
  const earring = sex === "female" && hairStyle !== 6 && rng() < 0.42;
  const skirt = sex === "female" && top !== "kurta" && rng() < 0.28;

  return {
    key: `${locale}-${index}-${age}-${sex}`,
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
