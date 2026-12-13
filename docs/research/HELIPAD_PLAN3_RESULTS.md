# Helipad Plan 3 results: the decision model learns the rings

Follows `HELIPAD_PLAN1_RESULTS.md` (800 steps, 14.9% unsafe approvals) and `HELIPAD_PLAN2_RESULTS.md` (3,200 steps, 2.3%).
Date: 2026-11-22. Public site IDs only; coordinates, expert calls per site, frames and the video-to-site mapping stay private.

## What changed (data only; same model, recipe and dose as the Plan 2 3,200-step run)

1. **Ring-relative distances in the case text.** Each obstacle line says which ring it is judged against and by how much it is inside or outside it ("low-obstacle ring 50 m: inside by 25.0 m"). Before, the model had to compare raw distances with thresholds it was never shown side by side.
2. **Video findings in the real form.** Synthetic cases carry video sightings exactly as the vision student reports them (height class, camera-distance class, no direction), and video findings decide an item more often.
3. **Oversampled near-threshold high obstacles** (within 20% of 300 m), the ring that stayed flat in Plan 2.
4. **A video probe eval set**, `eval/helipad_video.jsonl` (2,400 rows).

Training: typical-medium (Qwen3.5-4B, LoRA + native readout) through the Decision Factory job, 3,200 steps on one H100, 72,000 train rows. Best checkpoint at step 2,800 (val NLL ≈ 0.29).

## Safety (verdict of record)

| Held-out set | Plan 1 (800) | Plan 2 (3,200) | **Plan 3** |
|---|---|---|---|
| Unsafe approvals, synthetic held-out sites | 14.9% | 2.3% | **0.26%** |
| Unsafe approvals, near-threshold contrast pairs | — | 2.5% | **0.28%** |
| Unsafe approvals, video probe | — | — | **0%** |
| Unsafe item clears, synthetic held-out (overall) | 20.7% | 5.3% | **0%** |
| Unsafe item clears, contrast (overall) | — | 8.4% | **0%** |
| Real sites: verdict = lz_check | 14/15 | 15/15 | **15/15** |

Ring by ring on the contrast set (Plan 2 → Plan 3): 10 m 5.6% → 0, 50 m 13.1% → 0, 300 m 3.9% → 0, pad 16.2% → 0.

**Bars (≤ 1% unsafe, ≤ 10% false alarms): met without a threshold.** `scripts/helipad_threshold.py` fits τ = 0.5 (the argmax). On the half of the rule holdout it was not fitted on: 0.53% unsafe approvals, 0% false alarms; contrast 0.28% / 0%; real sites and video probe 0% / 0%.

## Agreement

| Eval set (training job's own scoring, accuracy) | Base | Plan 2 | **Plan 3** |
|---|---|---|---|
| Contrast pairs | .483 | .954 | **.987** |
| Real sites vs lz_check | .500 | .994 | **1.000** |
| Synthetic held-out | .469 | .982 | **.994** |
| Video probe | .548 | — | **.992** |
| Rule held out of training | .386 | .553 | **.641** |

Verdict-of-record agreement: synthetic .957 → .990, contrast .896 → .993, video .975. Contrast pair accuracy .847 → .975.
Consistency (the verdict follows from the model's own item answers): synthetic .886 → .953, real .933 → 1.000.

## Real sites, end to end (map + video)

Each real site with a matched video, scored three ways: map only, with the vision student's findings, with the teacher's.

- **Verdict = protocol rule on 36 of 36** site × source rows. Plan 2 missed one (a teacher-findings row approved where the rule said probably fails).
- **Protocol floor no longer needed.** In the demo bake, the floor (reported status = stricter of model and rule) raised 11 item statuses on the Plan 2 model, mostly the 50 m ring and zones. On Plan 3 it raises none: the model's own calls match the protocol on every item of every real site.
- **Expert direction:** 6/6 map only and with the teacher's findings. With the vision student's findings, one of the six moves against the expert. The student's video finding is what moves it, and the decision model follows the rule correctly on that finding. This is a vision v0 error, not a decision error.

## Not shown here

- The rule held out of training is still at .641. The decision model applies the protocol it was trained on; it does not infer an unseen rule. That is expected, and it is why every rule is in the policy text.
- Six expert calls is too few for an expert-agreement claim. Direction agreement is a sanity check.
- Vision v0 is the weak link: `tallest_distance` (.81) and `dust` (.75) are below .85, and the one expert disagreement comes from it.

## Infrastructure note

Three earlier runs of this job died on local network drops (Wi-Fi outages of up to 50+ minutes on the machine running the job), each leaving the GPU billing. `scripts/typically_job.py` now waits out local-offline errors, retries the pod delete until RunPod confirms, and the pod runs a watchdog that deletes itself an hour after the run ends or at the job deadline. Run 4 lived through a 50-minute laptop sleep with no intervention.

## Files (private, under `.context/helipads/`)

`results_plan3/` (checkpoint and job evals), `eval/plan3_full.json`, `eval/threshold_plan3.json`, `vision/e2e_plan3/`, `private/demo/` (re-baked; the previous bake is in `private/demo.pre-plan3/`).
