# 3. Retain individual predictions

[Overview](overview.md)

**Goal** Preserve probabilities for paired analysis. The current scripts/eval_wf.py output contains aggregates.

**Changes** Use the existing native scoring path in scripts/emergency_eval.py with tests/test_emergency_eval.py. Align each prediction to its sidecar and save one output per checkpoint, view and dataset. Keep the generic evaluator's behavior unchanged. Its default 4,096-token limit exceeds the training recipe. Use 1,024 for every arm.

**Shape** Prediction = decision key, checkpoint hash, gold, ordered labels, probabilities including null, input token count, overflow status and elapsed time.

**Static** Run [local checks](testing.md). Test label ordering, duplicate keys, probability normalization and invalid outputs.

**Runtime** Score a local fixture with a real compatible checkpoint before the main runs. Compare aggregate accuracy to the native evaluator on identical rows. Reject truncation and suffix overflow, including uniform fallback scores. Never save a partial cell as complete.
