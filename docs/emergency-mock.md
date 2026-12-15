# Hebrew incident replay

[Results, failure analysis and private model revisions](research/EMERGENCY_RESULTS.md)

Generate the fictional source tables and prepare two Decision Factory datasets. Run from the repository root with a fresh output path. The generator uses the standard library. The converter uses the project's existing CSV reader, which imports httpx. The offline commands assume UV has cached Python and httpx.

```sh
out=.context/tmp/incident-run
uv run --offline --no-project python scripts/emergency_mock.py "$out"
uv run --offline --no-project --with httpx python scripts/emergency_prepare.py "$out"
uv run --offline --no-project --with httpx --with pytest pytest --noconftest -q tests/test_emergency_mock.py
```

The default seed is 42. Use `--seed 7` on the first command to vary the stories. Both commands refuse to overwrite output. Neither calls a model or uploads data.

## Replay

Open `test/pairs.csv` and `test/history.csv` side by side. Each row compares one incoming message to a candidate incident. The pair gives the last message in the candidate history. The history gives all observations selected for that candidate up to that point. Several candidates can be compared to the same incoming message.

For example, a report that firefighters arrived continues the fire incident. A canceled lecture is a separate incident in the same scenario. A broken lift in the same building has a different cause. A vague message can leave the pair inconclusive even when earlier messages resolve the connection.

| Field | Role |
| --- | --- |
| הקשר | Earlier candidate report or reports, in arrival order |
| דיווח חדש | Incoming report, identical across both views |
| רציפות | Same incident, separate incident or insufficient information |
| תרומה | Repeat, additional detail, development, correction, contradiction, resolution, separate or insufficient information |
| תרחיש | Same broader scenario, different scenario or insufficient information |

The three answers reflect what the visible text supports. Compare the views separately on cases where the expected answer changes. The generator supplies candidate histories. It does not select candidates or build clusters automatically.

## Files

- `internal.csv`, `telegram.csv` and `operational.csv` preserve the supplied Hebrew column names and order after trimming whitespace. All names, IDs, dates, locations and labels are fictional. Coordinates are placeholders. Unavailable references and image fields are blank.
- `operational.csv` includes revisions with gaps in version numbers. `operational_latest.csv` keeps the last row per entity. Using the latest snapshot to replay earlier decisions would reveal later edits.
- `truth.csv` maps episode and observation index to private incident and scenario keys. Join to source rows by source, entity ID and update timestamp. `cases.csv` lists earlier indices and incoming index in train, val, test order. Keep these two files out of model inputs.
- `prepared/pairs` and `prepared/history` each contain `train.jsonl`, `val.jsonl` and `eval/import_oneliner.jsonl`. Each case produces three Choice rows. The converter preserves the 80/10/10 episode split. Importing a combined CSV through the app would split by case text instead.

The examples use recurring venue and transit storylines, with some new wording in the test set. They exercise data preparation and replay. Scores on these templates cannot estimate field performance. Verify revision retention, field conventions and labels independently inside the enclave before adapting this workflow.

## Matched evaluation

Each decision now carries a stable `meta.case_id` built from episode, prior indices and incoming index. Join views on this field and `task`. Keep the decision metadata out of prompts. `prepared/manifest.json` records the generator and data hashes. The separate `eval/challenge.jsonl` files contain 30 comparisons for each view. For each of ten library stories, the last message and incoming text stay fixed. One earlier message changes. The three histories support the same incident, a separate incident or insufficient evidence. See `prepared/challenge_rationale.jsonl`.

The GPU entry point `scripts/emergency_pod.sh` expects a fresh disposable Linux workspace under /workspace with UV and the project lockfile. Stage these files in the project root before running it.

| Destination | Contents |
| --- | --- |
| runs/base/best.pt | OzLabs/typical-small at 0ff732eafcc22d879446628433c920466e913283 |
| data_v5, data_wf, data_wh, data_u | train.jsonl and val.jsonl from each corresponding directory of the access-controlled guychuk/pcdm-data revision 946aee5c2a4c25b7df7da099a1510946b6349d2e |
| data_co_pairs, data_co_history | Corresponding prepared view, including both eval files |

The runner downloads the pinned public backbone, switches to offline model loading, scores the base, trains both models and evaluates the best validation checkpoint of each on both views. Use a fresh GPU workspace for each experiment. The stock trainer resumes from existing last.pt files. Never include provider credentials or auxiliary training data in a release.

To evaluate one existing checkpoint, give each output a new directory. To reproduce the full report, use all three checkpoint names (base, pairs, history) and both view names. The extra base/incoming control uses history labels and the incoming message alone.

```sh
uv run python scripts/emergency_eval.py --run runs/base --data data_co_pairs --out predictions/base/pairs
uv run python scripts/emergency_eval.py --run runs/base --data data_co_history --out predictions/base/incoming --incoming-only
uv run --no-project --with numpy python scripts/emergency_metrics.py "$out/prepared" predictions > scorecard.json
```

The scorecard includes the model null in the argmax. The Typical inference API separately returns normalized named-label probabilities and p_null. Multiply each named probability by 1 − p_null before comparing the raw distributions. Latency is warmed batch time divided by decisions in the batch. It excludes model loading and is not single-request latency.

The stock 200-step recipe checks the first 200 of the 354 validation decisions every 50 steps. This cap affects checkpoint selection. The separate scorer uses every replay and challenge decision. It also records the checksum of the checkpoint used to produce each prediction.
