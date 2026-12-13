// The analysis playback (ms from opening a site): map, then video keyframes, then the 11 items, then the verdict.
// Each step shows a skeleton for LEAD_MS, then its content. About 6 s without video, under 10 s with it.
import { ITEMS } from "./protocol";

export const LEAD_MS = 350;
export const MAP_MS = 2400;
const ITEM_MS = 200;
const VERDICT_MS = 500;
const VIDEO_MS = 3000; // all keyframes together; one keyframe takes at most FRAME_MS
const FRAME_MS = 500;

export const STEPS = ["map", "video", "protocol", "verdict"] as const;
export type Step = (typeof STEPS)[number];
export type Schedule = { steps: Step[]; at: Record<Step, number>; frameMs: number; end: number };

export function schedule(nFrames: number): Schedule {
  const frameMs = nFrames ? Math.min(FRAME_MS, VIDEO_MS / nFrames) : 0;
  const steps = STEPS.filter((s) => s !== "video" || nFrames > 0);
  const len: Record<Step, number> = { map: MAP_MS, video: nFrames * frameMs, protocol: ITEMS.length * ITEM_MS, verdict: VERDICT_MS };
  const at = {} as Record<Step, number>;
  let t = 0;
  for (const s of steps) {
    at[s] = t;
    t += LEAD_MS + len[s];
  }
  at.video ??= at.protocol; // no video: the step is skipped
  return { steps, at, frameMs, end: t };
}

/** Time into a step's content, after its skeleton; negative while the step has not shown content yet. */
export const into = (t: number, s: Schedule, step: Step) => t - s.at[step] - LEAD_MS;

/** The step playing at time t, or null once the analysis is complete. */
export const stepAt = (t: number, s: Schedule): Step | null =>
  t >= s.end ? null : [...s.steps].reverse().find((st) => t >= s.at[st])!;

/** 0..1 progress of the map sweep. */
export const mapProgress = (t: number, s: Schedule) => Math.max(0, Math.min(1, into(t, s, "map") / MAP_MS));

/** How many keyframes have been answered. */
export const framesDone = (t: number, s: Schedule, n: number) =>
  into(t, s, "video") < 0 ? 0 : Math.min(n, Math.floor(into(t, s, "video") / s.frameMs) + 1);

/** How many protocol items have been filled in. */
export const itemsDone = (t: number, s: Schedule) =>
  into(t, s, "protocol") < 0 ? 0 : Math.min(ITEMS.length, Math.floor(into(t, s, "protocol") / ITEM_MS) + 1);
