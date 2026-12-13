import { describe, expect, it } from "vitest";
import { dotLines } from "@/lib/describe";
import { ringRelation } from "@/lib/geometry";
import { DICT } from "@/lib/i18n";
import type { Obstacle } from "@/lib/protocol";

const ob = (o: Partial<Obstacle>): Obstacle => ({ kind: "building", label: "", height_m: 6, height_src: "tagged", dist_m: 30,
  bearing: 90, in_pad: false, source: "map", xy: [0.5, 0.5], ...o });
const ROTOR = 1;

describe("ring relation (mirrors helipad/rules.py)", () => {
  it("the height picks the ring: 1.2–4.5 m → 10 m, 4.5–24 m → 50 m, 24–76 m → 300 m", () => {
    expect(ringRelation(ob({ height_m: 3 }), ROTOR)).toMatchObject({ kind: "ring", item: "very_low_10", ring: 10 });
    expect(ringRelation(ob({ height_m: 4.5 }), ROTOR)).toMatchObject({ kind: "ring", item: "low_50", ring: 50 });
    expect(ringRelation(ob({ height_m: 24 }), ROTOR)).toMatchObject({ kind: "ring", item: "high_300", ring: 300 });
  });

  it("closer than the ring is inside; exactly on it is outside, with the margin either way", () => {
    expect(ringRelation(ob({ dist_m: 30 }), ROTOR)).toMatchObject({ inside: true, by: 20, status: "fails" });
    expect(ringRelation(ob({ dist_m: 50 }), ROTOR)).toMatchObject({ inside: false, by: 0, status: "passes" });
    expect(ringRelation(ob({ dist_m: 124 }), ROTOR)).toMatchObject({ inside: false, by: 74, status: "passes" });
  });

  it("inside with a height that is not measured probably fails; unknown heights count as their treated-as value", () => {
    expect(ringRelation(ob({ height_src: "estimated" }), ROTOR).status).toBe("probably_fails");
    const pole = ob({ kind: "power_pole", height_m: 24, height_src: "unknown", dist_m: 278.2 });
    expect(ringRelation(pole, ROTOR)).toMatchObject({ item: "high_300", inside: true, status: "probably_fails" });
  });

  it("the pad is checked against the rotor limit, whatever the height source", () => {
    expect(ringRelation(ob({ in_pad: true, dist_m: 0, height_m: 6, height_src: "estimated" }), ROTOR))
      .toEqual({ kind: "pad", limit: 1, inside: true, by: 5, status: "fails" });
    expect(ringRelation(ob({ in_pad: true, dist_m: 0, height_m: 0.8 }), ROTOR)).toMatchObject({ kind: "pad", inside: false, status: "passes" });
    expect(ringRelation(ob({ in_pad: true, dist_m: 0, height_m: 1.5 }), 2).status).toBe("passes");
  });

  it("under 1.2 m no ring applies; 76 m and up within 1 km of touchdown needs coordination", () => {
    expect(ringRelation(ob({ height_m: 1 }), ROTOR)).toEqual({ kind: "low", inside: false, by: 0, status: "passes" });
    expect(ringRelation(ob({ height_m: 82, dist_m: 760 }), ROTOR)).toMatchObject({ kind: "ultra", inside: true, status: "coordination" });
    expect(ringRelation(ob({ height_m: 82, dist_m: 990 }), ROTOR)).toMatchObject({ kind: "ultra", inside: false, status: "passes" });
  });

  it("an overhead wire closer than 50 m probably fails even when its height clears the rings", () => {
    expect(ringRelation(ob({ kind: "wire", height_m: 3, height_src: "estimated", dist_m: 25 }), ROTOR))
      .toMatchObject({ kind: "wire", inside: true, by: 25, status: "probably_fails" });
  });
});

describe("a dot's tooltip, in words", () => {
  const plain = (l: object) => JSON.parse(JSON.stringify(l).replace(/[⁦⁩]/g, ""));
  it("what it is, its height with the source, where it is, and the result", () => {
    const pole = ob({ kind: "power_pole", height_m: 24, height_src: "unknown", dist_m: 278.2, bearing: 285 });
    expect(plain(dotLines(pole, ROTOR, DICT.en))).toEqual({ kind: "power pole", height: "Height unknown, treated as 24 m",
      where: "278 m west of the pad edge", result: "Inside the 300 m ring", status: "probably_fails" });
    const tree = ob({ kind: "tree", height_m: 8, height_src: "estimated", dist_m: 124, bearing: 0 });
    expect(plain(dotLines(tree, ROTOR, DICT.en))).toMatchObject({ height: "8 m tall, estimated", result: "Clear: outside the 50 m ring by 74 m", status: "passes" });
  });

  it("the pad against the rotor limit, and a measured height", () => {
    const shed = ob({ kind: "building", height_m: 3.5, height_src: "tagged", in_pad: true, dist_m: 0 });
    expect(plain(dotLines(shed, ROTOR, DICT.en))).toMatchObject({ height: "3.5 m tall, measured", where: "Inside the pad",
      result: "Inside the pad, above the 1 m rotor limit", status: "fails" });
  });
});
