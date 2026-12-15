# Hebrew incident continuity pilot

Both specialist models learned the recurring stories. **Neither reliably handles unfamiliar, ambiguous reports.** Keep both for controlled demos. A replay should show the original evidence and leave linking decisions to a reviewer.

The main test asks whether a new report belongs to a supplied candidate incident. It contains 121 comparisons involving 88 incoming messages in ten fictional episodes. It does not measure candidate retrieval or automatic clustering. The [experiment plan](../plan/01-incident-continuity/overview.md) fixed the comparison before training.

## All six evaluations

Each accuracy column counts correct decisions out of 121. The last column tests incident identity on 30 new library comparisons. A null prediction counts as an error. The label אין מספיק מידע is an explicit answer.

| Checkpoint | Evidence | Continuity | Macro-F1 for continuity | Contribution | Scenario | Library continuity |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Small base | Pair | 0 | 0.000 | 8 | 0 | 0 |
| Small base | History | 0 | 0.000 | 15 | 0 | 0 |
| Pair tuned | Pair | 118 | 0.979 | 110 | 121 | 0 |
| Pair tuned | History | 97 | 0.785 | 70 | 105 | 15 |
| History tuned | Pair | 95 | 0.784 | 86 | 107 | 0 |
| History tuned | History | 117 | 0.974 | 108 | 119 | 14 |

The base model put its highest probability on null for every continuity case. Forcing a choice among the three named labels would give it 62/121 on pairs and 59/121 on histories. Keep those diagnostics separate from the primary metric. The training-majority controls score 48/121 and 58/121, respectively. The incoming-only base also abstained on every replay continuity case.

The matched macro-F1 gains over the abstaining base were 0.979 for pairs and 0.974 for history. The paired 95% bootstrap intervals were [0.954, 1.000] and [0.944, 1.000]. We resampled whole episodes 10,000 times using seed 42. With ten test episodes and one training seed the intervals describe this fixture only.

## What the extra context changed

- 52 identical inputs gave identical top answers for each checkpoint.
- On 59 changed inputs with stable continuity labels, the history model fixed 12 errors and introduced zero. The pair model fixed one and introduced 19.
- Ten comparisons changed from insufficient evidence to the same incident. All were closures. Holding weights fixed, the pair model got both sides right in seven cases, the history model in zero. Switching specialists with the view gave ten correct transitions.
- Using full-history truth for the 104 resolvable replay comparisons, the pair model with pair input resolved 91 correctly. The history model with history resolved 100. This measures how much information the system can recover. The primary accuracy instead rewards correct uncertainty given the visible evidence.

## Failure analysis

The library set changes the first message in ten groups of three, holding the last message and incoming report fixed. Each triple contains one match, one separate event and one unresolved case. With only the last report, all 30 examples lack enough information. Neither specialist gave the uncertainty label on any of those 30 pairs.

With full history, the pair checkpoint got 15/30 right and the history checkpoint 14/30. The history checkpoint got zero of ten entire triples correct. It linked two of ten unresolved cases and one of ten separate cases. It split five of ten actual continuations. The pair checkpoint got one whole triple right and split six of ten continuations. These results do not support preferring a history specialist on unfamiliar stories.

For example, the history model labeled the report of a replacement compressor as a separate incident even when the earlier report said only that an unspecified device had failed. The expected answer was insufficient evidence. On the transit replay it split the reopening of a platform from its pipe repair. Those are distinct errors to cover when designing more training examples.

| Matched continuity | False merges | False splits | Unsupported links | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pairs, replay | 0/46 | 3/48 | 0/27 | 0.042 | 0.024 |
| History, replay | 0/46 | 4/58 | 0/17 | 0.057 | 0.028 |
| Pairs, library | n/a | n/a | 0/30 | 1.912 | 0.976 |
| History, library | 1/10 | 5/10 | 2/10 | 1.013 | 0.521 |

The low replay calibration errors do not carry over. The next experiment should add matched ambiguous examples across new story families to training, reserving an entirely new family for evaluation. Avoid tuning against these ten library groups.

## Run record

[Generation and evaluation commands](../emergency-mock.md). Seed 42 produced 80 training episodes, ten validation episodes and ten replay episodes. Each view contained 2,886 training decisions. Each view has 962 train, 118 validation, 121 replay and 30 challenge comparisons with three questions apiece. The stock recipe used the first 200 of 354 validation decisions for selection. This includes all rows from episodes 80 to 84 and 23 rows from episode 85. Episodes 86 to 89 had no role in selection. Both arms trained for 200 steps at batch 64 and seed 0. The specialty bucket received 50% sampling weight. No classified records were used. The auxiliary Decision Factory mixture stayed out of the published dataset.

| Validation NLL | Step 50 | Step 100 | Step 150 | Step 200 selected |
| --- | ---: | ---: | ---: | ---: |
| Pair | 0.4394 | 0.0228 | 0.0030 | 0.0018 |
| History | 0.4536 | 0.0403 | 0.0070 | 0.0042 |

One secure H100 ran both arms sequentially with Torch 2.14.0+cu130 and Transformers 5.17.0. The controller confirmed pod removal after 788 seconds, approximately $0.96 at $4.39/hour before any storage charges. The longest evaluated history used 725 of 1,024 state tokens. The evaluator recorded no fallback or overflow. Matched replay median/p95 batch time per decision was 10.6/11.1 ms for pairs and 13.3/15.5 ms for histories. These are warmed throughput measurements at batch size 16, including a smaller last batch.

The local MPS inference API reproduced the H100 top answers for 60 sampled continuity decisions. The largest absolute probability difference was 0.0816 across backends. The [complete scorecard](EMERGENCY_SCORECARD.json) includes per-episode differences, all question metrics, confusion matrices, controls and checkpoint hashes.

## Private release revisions

- [Synthetic dataset](https://huggingface.co/datasets/guychuk/typical-he-incident-synthetic/tree/3e9751500c764e05aa4c1d2a558a4a69284d3a50)
- [Pair checkpoint](https://huggingface.co/guychuk/typical-small-he-incident-pairs/tree/d4575a39f2d1afe6b71061f799b646eb176904c3)
- [History checkpoint](https://huggingface.co/guychuk/typical-small-he-incident-history/tree/eac9f49f4f464a9f4f015ef9fa98511410f7f7a4)

Verified private visibility, file inventory and SHA-256 hashes on all three remote revisions. Both dataset configurations reloaded with disjoint episodes. On the same MPS backend each downloaded checkpoint reproduced all probabilities on six fixed decisions exactly.
