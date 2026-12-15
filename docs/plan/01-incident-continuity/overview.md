# Does more history help a model connect Hebrew incident reports?

**Status** · Completed. See the [measured results and private releases](../../research/EMERGENCY_RESULTS.md). The design below records the pre-run decisions.

A new message reports that firefighters arrived at a community center. A fire and a broken lift are both recorded there. The expected decision depends on which incident we show alongside the message. The same fire can also explain a canceled lecture. The cancellation belongs to a separate incident within the fire scenario.

## Scope and objectives

Compare two Typical Small fine-tunes on the [fictional civilian replay](../../emergency-mock.md). Decide whether either improves on the base model and whether earlier context earns its extra cost. Deliver reproducible scores, error examples and three verified private Hugging Face revisions. Exclude classified data, enclave integration, live response, automatic merging, candidate retrieval and a new UI. The current generator supplies candidates. It cannot measure how often a real system would find the right candidate.

| Priority | Question | Evidence |
| --- | --- | --- |
| Primary | Does tuning help identify a continuing incident? | Continuity macro-F1 against the frozen base on the same view. Count false merges and false splits. |
| Primary | Does earlier history change the decision appropriately? | For each fixed checkpoint compare both views of the same case. Check stable answers, correct transitions and unresolved ambiguity separately. |
| Secondary | What did the report add? Does it share a broader scenario? | Contribution and scenario macro-F1, confusion matrices and inconsistent predictions. |
| Practical | Is the extra context worth reading? | Tokens, truncation, median and p95 latency under matched hardware and batching. |

## Object map

| Object | Identity and ownership | Role |
| --- | --- | --- |
| Episode | Synthetic replay index, one split per episode | Contains interleaved scenarios. Unit of resampling. |
| Scenario | Episode plus shared cause or context | Groups distinct incidents, including consequences. |
| Incident | Episode plus incident key | One occurrence over time. Can span independent records. |
| Source record | Source and entity ID | May have several saved revisions. IDs do not establish incident identity. |
| Observation | Episode and arrival index, maps to source record and update time | Immutable text as seen at arrival. Preserve gaps in version numbers. |
| Comparison | Episode, ordered prior indices, incoming index | One candidate and one incoming observation. Several candidates may share the incoming report. |
| View | Comparison plus pairs or history | Last prior message or all selected prior messages. Same incoming text. |
| Decision | View plus question | One Choice target based on visible evidence. Hidden truth stays outside model input. |
| Run | Frozen data, base revision, recipe and training view | Produces one validation-selected checkpoint. |
| Prediction | Checkpoint revision and decision key | Ordered candidate probabilities, separate null probability, timing and length. |
| Release | Private repository, immutable commit and hashes | Reproduces the dataset or one checkpoint and its scorecard. |

The three questions are רציפות (same, separate, insufficient), תרומה (eight relationship labels) and תרחיש (same scenario, different, insufficient). A source may be ambiguous even though the simulator knows its incident. The generator derives continuity from contribution. Report each question separately. An explicit insufficient-evidence answer and model abstention have different meanings.

## Design choice

| Option | What it can tell us | Decision |
| --- | --- | --- |
| Compare only each specialist on its own view | Overall experience, confounding training, evidence and sometimes gold labels | Include these scores as descriptive results |
| Cross three checkpoints with two views | Isolates changing the checkpoint at fixed input and changing input at fixed checkpoint | **Chosen**. Two training runs, six evaluations |
| Add a jointly trained model | Tests whether one checkpoint can handle both views | Defer until the six evaluations show a reason |

| Checkpoint | Previous report | Candidate history |
| --- | --- | --- |
| Frozen OzLabs/typical-small | Base on pairs | Base on history |
| Pair-trained Small | Matched | Transfer |
| History-trained Small | Transfer | Matched |

## What the current test measures

Seed 42 has 100 episodes split 80/10/10. Per view there are 962 training, 118 validation and 121 test comparisons. Each generates three decisions. The test contains 88 distinct incoming messages across ten episodes. This is a small synthetic experiment.

| Test comparisons | Interpretation |
| ---: | --- |
| 52 | Inputs are identical. Predictions should agree for a fixed checkpoint. |
| 59 | More context, same expected answer. Count improvements and regressions. |
| 10 | Uncertain becomes same incident. Every example is a closure. Score both steps jointly. |

Freeze this version as a reproducible smoke test. Add a separate unseen-story challenge before training. Use [the evaluation rules](testing.md) to decide whether to recommend a checkpoint. An inconclusive result is a valid outcome.

## Work order

1. [Freeze data and comparison keys](phase-1-data.md)
2. [Challenge the closure shortcut](phase-2-challenge.md)
3. [Capture predictions](phase-3-predictions.md)
4. [Verify scoring](phase-4-metrics.md)
5. [Freeze the run and measure the base](phase-5-baseline.md)
6. [Train both variants](phase-6-training.md)
7. [Compare results and inspect errors](phase-7-comparison.md)
8. [Publish privately and reload](phase-8-release.md)

## Execution guidance

Ground unfamiliar code with `how`. Use `experiment-plan` to freeze the comparison, `experiment-audit` to check leakage and `analyze-results` for the report. Use `huggingface-skills:hf-cli` for the release. Keep a decision trail with `show-me-your-work`. Use `interrogate` for contested designs, `unslop` for prose, `/deslop` before commits and `babysit` after opening a PR where those tools are installed. The Cursor CLI control skill is unavailable here. Run the actual commands via UV and retain their outputs. See [verification](testing.md) for the checks.

[Foundational Thinking](../../../.agents/skills/principle-foundational-thinking/SKILL.md) puts comparison keys before scoring. [Exhaust the Design Space](../../../.agents/skills/principle-exhaust-the-design-space/SKILL.md) motivates the crossed design. [Laziness Protocol](../../../.agents/skills/principle-laziness-protocol/SKILL.md) keeps the existing trainer. [Separate Before Serializing Shared State](../../../.agents/skills/principle-separate-before-serializing-shared-state/SKILL.md) gives each evaluation its own output. [Prove It Works](../../../.agents/skills/principle-prove-it-works/SKILL.md) requires a fresh private reload.
