import { describe, expect, it } from "vitest";
import { ITEMS } from "@/lib/protocol";
import { framesDone, itemsDone, mapProgress, schedule, stepAt } from "@/lib/timeline";

describe("timeline", () => {
  it("the whole analysis takes 6 to 10 s, with or without video", () => {
    for (const n of [0, 1, 3, 6, 12]) {
      const s = schedule(n);
      expect(s.end, `${n} frames`).toBeGreaterThanOrEqual(6000);
      expect(s.end, `${n} frames`).toBeLessThanOrEqual(10000);
    }
  });

  it("steps run in order and the video step is skipped without frames", () => {
    const s = schedule(4);
    const seen = [...new Set(Array.from({ length: 200 }, (_, i) => stepAt((i / 199) * s.end, s)))];
    expect(seen).toEqual(["map", "video", "protocol", "verdict", null]);
    expect(schedule(0).steps).toEqual(["map", "protocol", "verdict"]);
  });

  it("each step is complete before the next one starts", () => {
    const s = schedule(6);
    expect(mapProgress(0, s)).toBe(0);
    expect(mapProgress(s.at.video, s)).toBe(1);
    expect(framesDone(s.at.video, s, 6)).toBe(0);
    expect(framesDone(s.at.protocol, s, 6)).toBe(6);
    expect(itemsDone(s.at.protocol, s)).toBe(0);
    expect(itemsDone(s.at.verdict, s)).toBe(ITEMS.length);
  });
});
