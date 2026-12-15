"""Check that the unseen library challenge isolates the effect of earlier evidence."""
import json
from collections import defaultdict
from pathlib import Path


def test_library_triples(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from emergency_mock import UNKNOWN, generate
    from emergency_prepare import prepare

    root = tmp_path / "mock"
    generate(root)
    prepare(root)

    def load(path):
        return [json.loads(line) for line in (root / "prepared" / path).read_text().splitlines()]

    rationale = {r["case_id"] for r in load("challenge_rationale.jsonl")}
    for view in ("pairs", "history"):
        train = {r["state"] for r in load(f"{view}/train.jsonl")}
        rows = load(f"{view}/eval/challenge.jsonl")
        assert len(rows) == 90
        assert {r["meta"]["case_id"] for r in rows} == rationale
        groups = defaultdict(list)
        for r in rows:
            assert r["state"] not in train
            groups[r["meta"]["episode"], r["task"]].append(r)
        assert len(groups) == 30
        for (_, task), group in groups.items():
            assert len({r["meta"]["case_id"] for r in group}) == 3
            assert len({r["state"].splitlines()[-4] for r in group}) == 1
            assert len({r["state"].splitlines()[-1] for r in group}) == 1
            gold = {r["candidates"][r["label"]] for r in group}
            if view == "pairs":
                assert gold == {UNKNOWN}
                assert len({r["state"] for r in group}) == 1
            elif task == "import_רציפות":
                assert gold == {"אותו אירוע", "אירוע נפרד", UNKNOWN}
                assert len({r["state"] for r in group}) == 3
