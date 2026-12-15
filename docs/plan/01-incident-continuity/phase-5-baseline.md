# 5. Freeze the run and measure the base

[Overview](overview.md)

**Goal** Establish the reference and bound costs before launching paid training.

**Changes** Record the run manifest in docs/research/EMERGENCY_RESULTS.md. Inspect scripts/typically_job.py and scripts/typically_spike_pod.sh. Pin the exact Typical Small checkpoint, Qwen backbone and tokenizer, auxiliary training datasets and environment for both runs. The stock script downloads mutable revisions. Verify revisions or stop. Confirm RunPod capacity, price, budget, timeouts and cleanup before renting anything.

**Shape** Run manifest = data hashes, code revision, dependency lock, model and dataset revisions, seeds, recipe, hardware, budget and upload inventory.

**Static** Run [local checks](testing.md). Audit the actual archive. The stock snapshot includes nonignored untracked files. Use a clean staged source tree and allow only required code, dependencies and synthetic splits. Exclude unrelated workspace files, disable optional telemetry and restrict remote credentials to the job's needs.

**Runtime** Check every view against the actual tokenizer. Score the frozen base on both views and the challenge. Keep test reports sealed until both tuned checkpoints are selected. Record training-majority and incoming-only controls. If a required revision, budget or upload boundary cannot be established, stop before paid execution.
