"""Exercise both offline CLIs on fictional data only."""
import csv
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_incident_replay(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import typically_plan as tp

    root = tmp_path / "mock"
    subprocess.run([sys.executable, SCRIPTS / "emergency_mock.py", root], check=True)
    rows = {}
    for source, width in (("internal", 11), ("telegram", 22), ("operational", 27)):
        reports = read(root / f"{source}.csv")
        assert len(reports[0]) == width
        for r in reports:
            key = (source, r["מזהה ישות"], r.get("זמן עדכון הישות", r.get("זמן עדכון אחרון")))
            assert key not in rows
            rows[key] = r

    latest = {k[1]: r for k, r in rows.items() if k[0] == "operational"}
    assert len(latest) < len(read(root / "operational.csv"))
    assert read(root / "operational_latest.csv") == sorted(latest.values(), key=lambda r: r["זמן עדכון הישות"])

    truth = {(r["episode"], r["index"]): r for r in read(root / "truth.csv")}
    assert len(rows) == len(truth)
    for field in ("episode", "incident", "scenario", "entity_id"):
        splits = {}
        for r in truth.values():
            assert splits.setdefault(r[field], r["split"]) == r["split"]

    def visible(r):
        text = rows[r["source"], r["entity_id"], r["updated_at"]]["תוכן"]
        return r["updated_at"], text

    subprocess.run([sys.executable, SCRIPTS / "emergency_prepare.py", root], check=True)
    cases = iter(read(root / "cases.csv"))
    for split, output, count in (("train", "train", 2886), ("val", "val", 354), ("test", "eval/import_oneliner", 363)):
        pairs = read(root / split / "pairs.csv")
        histories = read(root / split / "history.csv")
        resolved = False
        case_ids = []
        for pair, history in zip(pairs, histories, strict=True):
            case = next(cases)
            case_ids.append(f"{case['episode']}:{case['prior'].replace(' ', ',')}:{case['incoming']}")
            new = truth[case["episode"], case["incoming"]]
            prior = [truth[case["episode"], i] for i in case["prior"].split()]
            assert new["split"] == split
            assert all(r["updated_at"] < new["updated_at"] for r in prior)
            assert pair["דיווח חדש"] == history["דיווח חדש"]
            assert all(s in pair["דיווח חדש"] for s in visible(new))
            lines = history["הקשר"].splitlines()
            assert pair["הקשר"] == lines[-1]
            for line, r in zip(lines, prior, strict=True):
                assert all(s in line for s in visible(r))
            if history["רציפות"] != "אין מספיק מידע":
                assert (history["רציפות"] == "אותו אירוע") == (new["incident"] == prior[-1]["incident"])
                assert (history["תרחיש"] == "אותו תרחיש") == (new["scenario"] == prior[-1]["scenario"])
                resolved |= pair["רציפות"] == "אין מספיק מידע"
        assert resolved
        for view, examples in (("pairs", pairs), ("history", histories)):
            if split == "train":
                profile = tp.profile(examples)
                plan = tp.heuristic_plan(profile, examples, "he")
                assert not tp.validate_plan(plan, profile, "he")
                assert [p["column"] for p in plan["case"]["parts"]] == ["הקשר", "דיווח חדש"]
                assert {d["column"] for d in plan["decisions"] if d["include"]} == {"רציפות", "תרומה", "תרחיש"}
            path = root / "prepared" / view / f"{output}.jsonl"
            decisions = [json.loads(line) for line in path.read_text().splitlines()]
            assert len(decisions) == 3 * len(examples) == count
            assert len({d["task"] for d in decisions}) == 3
            keyed = dict(zip(case_ids, examples, strict=True))
            random.Random(42).shuffle(decisions)
            assert len({(d["meta"]["case_id"], d["task"]) for d in decisions}) == count
            for d in decisions:
                assert d["meta"]["view"] == view
                case = keyed[d["meta"]["case_id"]]
                assert d["state"] == f"הקשר:\n{case['הקשר']}\n\nדיווח חדש:\n{case['דיווח חדש']}"
                assert d["candidates"][d["label"]] == case[d["task"].removeprefix("import_")]
                assert d["target"][d["label"]] == sum(d["target"]) == 1
    assert next(cases, None) is None
    manifest = json.loads((root / "prepared/manifest.json").read_text())
    for path, digest in manifest["sha256"].items():
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest


def test_freeze_and_bad_keys(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from emergency_mock import generate
    from emergency_prepare import prepare

    manifests = []
    for name in ("first", "second"):
        root = tmp_path / name
        generate(root)
        prepare(root)
        manifests.append((root / "prepared/manifest.json").read_bytes())
    assert manifests[0] == manifests[1]
    root = tmp_path / "broken"
    generate(root)
    cases = root / "cases.csv"
    lines = cases.read_text().splitlines(keepends=True)
    for broken in (lines[:-1], [*lines, lines[1]]):
        cases.write_text("".join(broken))
        with pytest.raises(ValueError):
            prepare(root)
        assert not (root / "prepared").exists()
