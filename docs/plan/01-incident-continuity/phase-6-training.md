# 6. Train the two specialists

[Overview](overview.md)

**Goal** Change only which historical context and corresponding labels are supplied for training.

**Changes** Stage prepared/pairs and prepared/history as distinct jobs under an isolated TYPICALLY_DATA root. Reuse scripts/typically_job.py and scripts/typically_spike_pod.sh. Keep the original evaluation set for the runner. Score the challenge separately. Start each run from the same frozen base. Run sequentially to bound spend.

**Shape** Proposed pilot = Small, 200 steps, batch 64, validation every 50 steps, identical seed and 1,024 state tokens. Use the existing C/W/E/U mixture at 50/30/15/5 percent. Record that the runs include auxiliary data. At nominal sampling this gives about 6,400 custom draws per run for 2,886 training decisions.

**Static** Run [local checks](testing.md). Diff resolved train flags, file hashes and architecture. Allow only dataset, slug, output and validation target differences.

**Runtime** Select best.pt by each view's validation NLL only. Check finite losses, best step, checkpoint reload and run logs. Confirm pod deletion after each attempt. Never adjust the second recipe based on the first test result. Record actual GPU time and cost.
