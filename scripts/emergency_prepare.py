"""Prepare both synthetic views locally, preserving the generator's episode splits."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import typically_plan as tp
from emergency_challenge import challenge
from emergency_mock import HEADERS, UNKNOWN
from typically_spike import row, write


QUESTIONS = {
    "רציפות": "האם הדיווח החדש מתייחס לאותו אירוע שמתואר בהקשר?",
    "תרומה": "מה מוסיף הדיווח החדש לאירוע המתואר, או שמדובר באירוע נפרד? אם אין מספיק מידע, ציינו זאת.",
    "תרחיש": "האם הדיווח החדש וההקשר שייכים לאותו תרחיש רחב יותר?",
}
FIELDS = ["הקשר", "דיווח חדש", *QUESTIONS]
SPLITS = ("train", "val", "test")


def read_cases(path):
    text = path.read_text(encoding="utf-8-sig")
    # The upload reader silently ignores extra fields and truncates large tables.
    reader = csv.reader(io.StringIO(text), strict=True)
    if next(reader, None) != FIELDS:
        raise ValueError(f"{path}: expected {FIELDS}")
    for i, values in enumerate(reader, 1):
        if i > tp.MAX_ROWS or len(values) != len(FIELDS) or not all(v.strip() for v in values):
            raise ValueError(f"{path}: invalid or excess case {i}")
    return tp.load_records({"kind": "csv", "text": text})


def comparison(episode, prior, incoming):
    key = f"{episode}:{','.join(map(str, prior))}:{incoming}"
    return dict(case_id=key, episode=episode, prior=prior, incoming=incoming)


def comparisons(root):
    keys = {s: [] for s in SPLITS}
    seen = set()
    splits = {}
    observations = {}
    with (root / "truth.csv").open() as f:
        for r in csv.DictReader(f):
            e, i, split = int(r["episode"]), int(r["index"]), r["split"]
            if split not in keys or splits.setdefault(e, split) != split or (e, i) in observations:
                raise ValueError(f"Invalid observation or split in episode {e}")
            observations[e, i] = r["updated_at"]
    with (root / "cases.csv").open() as f:
        for r in csv.DictReader(f):
            e, prior, new = int(r["episode"]), list(map(int, r["prior"].split())), int(r["incoming"])
            key = comparison(e, prior, new)
            if not prior or prior != sorted(set(prior)) or prior[-1] >= new or key["case_id"] in seen:
                raise ValueError(f"Invalid or duplicate comparison {key}")
            seen.add(key["case_id"])
            times = [observations.get((e, i)) for i in (*prior, new)]
            if None in times or times != sorted(set(times)):
                raise ValueError(f"Missing or out-of-order observation for {key}")
            keys[splits[e]].append((key, times))
    return keys


def decisions(root, view, keys):
    data = {s: read_cases(root / s / f"{view}.csv") for s in SPLITS}
    labels = {c: sorted({r[c] for r in data["train"]}) for c in QUESTIONS}
    if any(len(options) < 2 for options in labels.values()):
        raise ValueError(f"{view}: each question needs at least two training answers")
    result = {}
    for split, cases in data.items():
        rows = []
        for case, (key, times) in zip(cases, keys[split], strict=True):
            lines = [*case["הקשר"].splitlines(), case["דיווח חדש"]]
            expected = times[-2:] if view == "pairs" else times
            if any(not line.partition(" | ")[2].startswith(t + " | ") for line, t in zip(lines, expected, strict=True)):
                raise ValueError(f"{view}/{split}: mismatched comparison {key}")
            rows.extend(questions(view, case, labels, key))
        result["import_oneliner" if split == "test" else split] = rows
    result["challenge"] = []
    for e, prior, new, first, last, incoming, answers, _ in challenge():
        context = last if view == "pairs" else f"{first}\n{last}"
        if view == "pairs":
            answers = (UNKNOWN,) * 3
        case = dict(zip(FIELDS, (context, incoming, *answers), strict=True))
        result["challenge"].extend(questions(view, case, labels, comparison(e, prior, new)))
    return result


def questions(view, case, labels, key):
    state = f"הקשר:\n{case['הקשר']}\n\nדיווח חדש:\n{case['דיווח חדש']}"
    for column, question in QUESTIONS.items():
        answer = case[column]
        if answer not in labels[column]:
            raise ValueError(f"{view}: unseen answer for {column}: {answer}")
        yield row(state, question, labels[column], answer, "choice", f"import_{column}", view=view, **key)


def prepare(root):
    keys = comparisons(root)
    views = {view: decisions(root, view, keys) for view in ("pairs", "history")}
    files = [root / f"{name}.csv" for name in (*HEADERS, "operational_latest", "truth", "cases")]
    files += [root / split / f"{view}.csv" for split in SPLITS for view in views]
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    out = root / "prepared"
    out.mkdir()
    for view, splits in views.items():
        write(out / view, splits)
    with (out / "challenge_rationale.jsonl").open("w") as f:
        for e, prior, new, _, _, _, _, reason in challenge():
            rationale = dict(**comparison(e, prior, new), pairs="הפנייה האחרונה אינה מפרטת את הנושא.", history=reason)
            print(json.dumps(rationale, ensure_ascii=False), file=f)
    sources = [Path(__file__).with_name(f"emergency_{s}.py") for s in ("mock", "stories", "challenge", "prepare")]
    for path in out.rglob("*.jsonl"):
        hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    (out / "manifest.json").write_text(json.dumps({"sha256": hashes, "scripts": code}, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="output folder from emergency_mock.py")
    try:
        prepare(parser.parse_args().root)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
