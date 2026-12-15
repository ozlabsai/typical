"""Extract only the synthetic observations and winning scores used in the replay."""

import json
import sys
from pathlib import Path

CASES = ["90:0,2:3", "90:0:2", "90:0,2,3:4", "90:0:1", "100:0,3:4", "100:2,3:4"]
TASKS = ["import_רציפות", "import_תרומה", "import_תרחיש"]
LABELS = {
    "אותו אירוע": "Same incident", "אירוע נפרד": "Separate incident",
    "התפתחות": "Development", "דיווח חוזר": "Repeat", "סיום": "Resolution",
    "אותו תרחיש": "Same scenario", "תרחיש אחר": "Different scenario",
    "אין מספיק מידע": "Insufficient info",
}


def extract(root, model):
    rows = {}
    for split in ["import_oneliner", "challenge"]:
        for line in (root / model / model / f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            case = row["meta"]["case_id"]
            if case in CASES:
                assert row["meta"]["view"] == model and not row["overflow"]
                assert (case, row["task"]) not in rows
                rows[case, row["task"]] = row
    result = {}
    for case in CASES:
        state = rows[case, TASKS[0]]["state"]
        reports = [line.split(" | ") for line in state.splitlines() if " | " in line]
        assert all(len(report) == 4 for report in reports)
        decisions = []
        for task in TASKS:
            row = rows[case, task]
            assert row["state"] == state
            labels = [*row["candidates"], None]
            probs = row["probs"]
            assert len(labels) == len(probs) and abs(sum(probs) - 1) < 1e-5
            best = probs.index(max(probs))
            decisions.append(dict(answer=LABELS[labels[best]] if labels[best] else "Abstained",
                                  score=probs[best], expected=LABELS[labels[row["label"]]]))
        result[case] = dict(reports=reports, decisions=decisions)
    return result


if __name__ == "__main__":
    runs = {model: extract(Path(sys.argv[1]), model) for model in ["history", "pairs"]}
    for case in CASES:
        assert runs["history"][case]["reports"][-2:] == runs["pairs"][case].pop("reports")
        assert len(runs["history"][case]["reports"]) == len(case.split(",")) + 1
    print(json.dumps(runs, ensure_ascii=False, indent=2))
