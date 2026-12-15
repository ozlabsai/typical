# 1. Freeze the replay

[Overview](overview.md)

**Goal** Preserve the correspondence between views even after batching or shuffling.

**Changes** Extend scripts/emergency_prepare.py and tests/test_emergency_mock.py. Record a sidecar mapping each prepared decision to its comparison. Preserve the existing JSONL format and seed 42. Hash the source CSVs, prepared rows and generator revision. Use the historical operational export for replay. The latest snapshot contains later information.

**Shape** Comparison key = episode, ordered prior indices and incoming index. Decision key adds view and question. No incident or scenario key enters the prompt.

**Static** Run [local checks](testing.md). Test uniqueness, disjoint episodes, chronological order and shuffled alignment.

**Runtime** Regenerate twice in fresh directories. Compare hashes and reconcile both sets of 2,886 training, 354 validation and 363 test decisions. Reject missing or duplicate keys.
