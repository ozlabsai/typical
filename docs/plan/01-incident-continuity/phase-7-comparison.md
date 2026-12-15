# 7. Compare both views

[Overview](overview.md)

**Goal** Separate training benefit from additional context and identify failure cases.

**Changes** Use scripts/emergency_eval.py and scripts/emergency_metrics.py to fill docs/research/EMERGENCY_RESULTS.md. Score each selected checkpoint on both inputs. Reuse the frozen base results. Record versions, same-view gains, transfer, context effects, uncertainty and error examples in Hebrew. Time warmed runs on the same device and batch size.

**Shape** Six cells per dataset. The original replay has 363 decisions per cell, or 2,178 predictions. Additional challenge and control outputs have separate denominators.

**Static** Run [local checks](testing.md). Reconcile counts, gold keys, hashes and overflow status. Require identical results when joining shuffled outputs.

**Runtime** Inspect fixed-input disagreements, false merges and missed continuations. For the challenge, compare full history to removing earlier messages with the same weights. Apply the [recommendation rule](testing.md). Report negative and ambiguous outcomes without selecting a checkpoint on test scores.
