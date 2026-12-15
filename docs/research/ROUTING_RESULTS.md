# Signal recipient recommendations

The decision is whether an operator would include an eligible fictional center on this version of a report. A selection records an audience. It does not establish incident ownership, delivery, urgency or the quality of a real response.

## Results

The **adaptive router** had the highest validation micro F1 (89.9%) and is [bundled with the demo](../../demo/dispatch/router.json). The following percentages use 1,095 test versions from 220 episodes, with eight eligible decisions per version. [Full scorecard](ROUTING_SCORECARD.json).

| Model | Precision | Recall | F1 | Exact recipient set | Recall at 3 | Review flag |
|---|---:|---:|---:|---:|---:|---:|
| Category + local desk + district on priority | 99.4 | 40.6 | 57.7 | 11.3 | 55.5 | 10.1 |
| Report | 83.1 | 65.0 | 72.9 | 18.3 | 60.3 | 76.5 |
| Incident history | 87.0 | 88.8 | 87.9 | 35.9 | 66.9 | 52.3 |
| History + center profile | 87.0 | 88.7 | 87.9 | 35.9 | 67.0 | 50.0 |
| Adaptive, including past selections when available | 86.4 | 94.7 | 90.4 | 46.7 | 67.7 | 40.5 |

Across the test versions the adaptive router missed 234 selections and suggested 660 extras. When previous selections were withheld throughout the same test, its F1 dropped to 85.5% and exact agreement to 29.2%. The default demo starts with no confirmed recipients. Saving a choice makes that list available to subsequent updates of that incident. Routing scores are fixed at arrival, including when grouping is later reviewed.

A second experiment trained four decision trees to predict the entire list as a class. Test F1 for report, incident, contextual and adaptive inputs was 69.7%, 79.9%, 80.1% and 80.0%, respectively. The set models predict combinations of eligible roles, mapped back to their local center IDs. Top-three recall uses ranked marginal scores. The whole-set comparison also changes the classifier, so it cannot isolate the effect of output format.

## Data and assumptions

- [Scenarios](../../scripts/routing_scenarios.py) simulate operator decisions, including ambiguous wording, omissions, extras, retained recipients and changing needs across four to six versions. Each episode has a separate history. Earlier lists are supplied on about 70% of updates. No current selection, family name, hidden specialty or later text enters the feature vector.
- [Profiles and features](../../scripts/emergency_routing.py) define four local desks, two district desks, one city desk and five overlapping specialist centers. Fictional north/south and east/west boundaries are 32.073° N and 34.780° E. One local desk, one district, the city and the five services are eligible. Outside-area desks never count as negative labels.
- Seed 42 generates 600 training, 140 validation and 220 test episodes. Story families are disjoint. The test openings concern a marina fire, a flooded clinic, a tram collision, a festival stage collapse and an orchard fire. Follow-up templates, center profiles and simulated operator behavior are shared. Results measure imitation of this simulator with supplied histories. Neither novel real incidents nor live grouping accuracy were measured.
- [Training](../../scripts/train_routing.py) generates Decision Factory Choice rows for every eligible center using the repository's row writer. The four local heads use logistic regression on observable category, source, priority and Hebrew/English keyword indicators crossed with center IDs. Successive views add earlier signals, profile matches and previous operator selections. The existing History checkpoint is unchanged.
- Validation micro F1 determines the independent scoring threshold and model. The selected threshold is 0.32. A review flag marks vague phrasing, an empty proposal or any score within 0.10 of the threshold. Scores are uncalibrated. All proposed lists require a human choice, including those without flags. Even unflagged test reports had only 57.5% exact agreement. No message leaves the simulation.

## Reproduction

From the repository root, use UV with the same offline package cache as the demo.

```sh
out=.context/tmp/routing-replay
uv run --offline --no-project --with httpx --with scikit-learn==1.10.0 python scripts/train_routing.py "$out"
uv run --offline --no-project --with pytest pytest --noconftest -q tests/test_emergency_routing.py
```

The output contains versions.jsonl, four model files, the selected router.json, scores.json and prepared directories containing train.jsonl, val.jsonl and eval/import_oneliner.jsonl for each view. The runtime reads demo/dispatch/router.json with the standard library. The parity test replays all held-out decisions through that export.
