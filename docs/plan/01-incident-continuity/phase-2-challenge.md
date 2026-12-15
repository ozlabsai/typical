# 2. Test the closure shortcut

[Overview](overview.md)

**Goal** Make a closure-only strategy fail before investing in training.

**Changes** Add scripts/emergency_challenge.py and tests/test_emergency_challenge.py. Keep the original splits intact. Create a separate, evaluation-only set of fictional municipal library disruptions with new wording. Use matched examples with identical final pair text and different earlier evidence. Include non-closure developments, independent incidents at one address, unresolved cases and a related consequence.

**Shape** Proposed minimum of ten independent story groups, each with three candidate histories for the same ambiguous pair. The histories support same, separate and still uncertain respectively. Reuse the decision keys and Hebrew questions. Store the rationale for each answer separately.

**Static** Run [local checks](testing.md). Check that pair inputs and labels agree within each group, history labels differ and no challenge state appears in training.

**Runtime** Replay one complete group and inspect the Hebrew evidence. An incoming-only deterministic rule can solve at most one of the three continuity histories per group. Review and freeze labels before predictions. Keep the set outside model selection.
