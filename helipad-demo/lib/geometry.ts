// Overlay geometry on the satellite image, in a 1000×1000 SVG viewBox over a north-up square crop.
import { CERTAIN_SRC, type Item, type Obstacle, PAD_SIDE_M, RING_CLASSES, type Status, ULTRA_M } from "./protocol";

export const VB = 1000;

/** Metres to viewBox units: the crop spans 2 × half_width_m metres. */
export const m2vb = (m: number, halfWidthM: number) => (m / (2 * halfWidthM)) * VB;

export type Rect = { x: number; y: number; w: number; h: number; rx: number };

/** The area within `ringM` metres of the 35×35 m pad edge: the pad grown by ringM, with corners of radius ringM. */
export function ringRect(padXY: [number, number], halfWidthM: number, ringM = 0): Rect {
  const half = m2vb(PAD_SIDE_M / 2 + ringM, halfWidthM);
  const [cx, cy] = [padXY[0] * VB, padXY[1] * VB];
  return { x: cx - half, y: cy - half, w: 2 * half, h: 2 * half, rx: m2vb(ringM, halfWidthM) };
}

/** An image fraction (x right, y down) to viewBox units. */
export const fracToVb = (xy: [number, number]): [number, number] => [xy[0] * VB, xy[1] * VB];

/** A round scale-bar length (metres) close to a fifth of the crop, and its viewBox length. */
export function scaleBar(halfWidthM: number): { m: number; vb: number } {
  const target = (2 * halfWidthM) / 5;
  const m = [10, 20, 25, 50, 100, 200, 250, 500, 1000].reduce((a, b) => (Math.abs(b - target) < Math.abs(a - target) ? b : a));
  return { m, vb: m2vb(m, halfWidthM) };
}

export type Relation = {
  /** pad: checked against the rotor limit; ring: its height class ring; ultra: 76 m and up; wire: overhead wire within
   *  50 m; low: under 1.2 m, no ring applies */
  kind: "pad" | "ring" | "ultra" | "wire" | "low";
  item?: Item; ring?: number; limit?: number;
  /** inside the ring (over the limit, in the pad) */
  inside: boolean;
  /** metres inside or outside the ring (above or below the rotor limit in the pad) */
  by: number;
  status: Status;
};

const r1 = (x: number) => Math.round(x * 10) / 10;

/** Where an obstacle stands against the protocol, mirroring helipad/rules.py: the height class picks the ring,
 *  `dist < ring` is inside, the pad is checked against the rotor limit, and an unknown height counts as its treated-as value. */
export function ringRelation(o: Obstacle, rotorM: number): Relation {
  if (o.in_pad) {
    const inside = o.height_m > rotorM;
    return { kind: "pad", limit: rotorM, inside, by: r1(Math.abs(o.height_m - rotorM)), status: inside ? "fails" : "passes" };
  }
  if (o.height_m >= ULTRA_M) {
    const inside = o.dist_m + PAD_SIDE_M / 2 <= 1000;
    return { kind: "ultra", ring: 1000, inside, by: r1(Math.abs(1000 - o.dist_m - PAD_SIDE_M / 2)), status: inside ? "coordination" : "passes" };
  }
  const c = RING_CLASSES.find((r) => r.lo <= o.height_m && o.height_m < r.hi);
  const rel: Relation = c
    ? { kind: "ring", item: c.item, ring: c.ring, inside: o.dist_m < c.ring, by: r1(Math.abs(c.ring - o.dist_m)),
      status: o.dist_m < c.ring ? (CERTAIN_SRC.includes(o.height_src) ? "fails" : "probably_fails") : "passes" }
    : { kind: "low", inside: false, by: 0, status: "passes" };
  if (rel.status === "passes" && o.kind === "wire" && o.dist_m < 50) {
    return { kind: "wire", item: "low_wires", ring: 50, inside: true, by: r1(50 - o.dist_m), status: "probably_fails" };
  }
  return rel;
}

/** Drop map labels that would overlap one already kept (labels are one line, about LABEL_H tall, LABEL_W wide). */
const LABEL_H = 45;
const LABEL_W = 350;
export function apart<T extends { p: [number, number] }>(labels: T[]): T[] {
  const kept: T[] = [];
  for (const l of labels) {
    if (!kept.some((k) => Math.abs(k.p[1] - l.p[1]) < LABEL_H && Math.abs(k.p[0] - l.p[0]) < LABEL_W)) kept.push(l);
  }
  return kept;
}

/** Distance from the pad centre (viewBox units) to the farthest point the image shows, for the scan sweep. */
export const sweepMax = (padXY: [number, number]) =>
  Math.hypot(Math.max(padXY[0], 1 - padXY[0]), Math.max(padXY[1], 1 - padXY[1])) * VB;
