# 4. Verify the scorecard

[Overview](overview.md)

**Goal** Check the [counting rules](testing.md) before observing model outcomes.

**Changes** Add scripts/emergency_metrics.py and tests/test_emergency_metrics.py. Reuse pcdm/metrics.py. Compute metrics per question, compare paired predictions by key and resample episodes. Keep generator uncertainty separate from model null.

**Shape** Scorecard = checkpoint, view, dataset, task, subgroup, support, metric, estimate and interval where applicable.

**Static** Run [local checks](testing.md). Cover a perfect predictor, swapped incidents, explicit uncertainty versus null, empty support and misaligned rows.

**Runtime** Run a hand-scored fixture through the CLI in two row orders. Require identical reports and correct numerators. Confirm the 52 identical, 59 stable and 10 changed cases on seed 42. Compute majority labels using training data alone.
