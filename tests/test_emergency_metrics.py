"""Run with uv run --offline --no-project --with numpy --with pytest pytest --noconftest -q tests/test_emergency_metrics.py"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import emergency_metrics as em


def decision(gold, pred, episode=1):
    return {"task": em.CONTINUITY, "candidates": [em.SAME, em.SEPARATE, em.UNKNOWN], "label": gold,
            "probs": [int(i == pred) for i in range(4)], "meta": {"episode": episode, "case_id": str(episode)}}


def test_perfect_and_swapped():
    perfect = [decision(i, i, i) for i in range(3)]
    swapped = [decision(0, 1, 0), decision(1, 0), decision(2, 2, 2)]
    result = em.score(perfect)
    assert result["macro_f1"] == result["acc"] == 1
    assert result["ece"] == result["brier"] == result["nll"] == 0
    result = em.score(swapped)
    assert result["macro_f1"] == pytest.approx(1 / 3)
    assert result["false_merge"] == result["false_split"] == em.rate(1, 1)
    diff = em.compare(perfect, swapped)
    assert diff["macro_f1_delta"] == pytest.approx(-2 / 3)
    assert diff["ci95"][0] <= diff["macro_f1_delta"] <= diff["ci95"][1]


def test_explicit_unknown_null_and_empty_support():
    result = em.score([decision(2, i) for i in (0, 2, 3)])
    assert result["uncertainty_recall"] == result["unsupported_link"] == result["abstentions"] == em.rate(1, 3)
    assert result["uncertainty_precision"] == em.rate(1, 1)
    assert result["false_merge"]["rate"] is result["false_split"]["rate"] is None
    assert result["macro_f1"] == pytest.approx(1 / 6)
    assert result["confusion"][2] == [1, 0, 1, 1]
    with pytest.raises(ValueError):
        em.score([decision(2, 4)])


def test_context_groups():
    a = [dict(decision(0, 0), state="a"), dict(decision(0, 1), state="b"), dict(decision(2, 2), state="c")]
    b = [dict(decision(0, 0), state="a"), dict(decision(0, 0), state="ab"), dict(decision(0, 0), state="ac")]
    result = em.context_effect(a, b)
    assert result["identical"] == 1
    assert result["stable_gain"] == result["transition"] == {**em.rate(1, 1), "ci95": [1, 1]}
    b[0]["probs"] = [0, 1, 0, 0]
    with pytest.raises(ValueError, match="identical inputs"):
        em.context_effect(a, b)


def test_cli_order_and_keys(tmp_path):
    data, predictions = tmp_path / "prepared", tmp_path / "predictions"
    for view in em.VIEWS:
        rows = [dict(decision(i, i, i), task=task, query=task, state=f"{i}",
                     meta={"case_id": str(i), "episode": i, "view": view})
                for i in range(3) for task in em.TASKS]
        (data / view / "eval").mkdir(parents=True)
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (data / view / "train.jsonl").write_text(text)
        for dataset in ("import_oneliner", "challenge"):
            filename = dataset + ".jsonl"
            (data / view / "eval" / filename).write_text(text)
            for model in em.MODELS:
                p = predictions / model / view / filename
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("".join(json.dumps(dict(row, checkpoint_sha256=model)) + "\n" for row in rows))
    cmd = [sys.executable, em.__file__, data, predictions]
    output = subprocess.check_output(cmd)
    assert json.loads(output)["import_oneliner"]["context"]["base"]["identical"] == 3
    p.write_text("".join(reversed(p.read_text().splitlines(keepends=True))))
    assert subprocess.check_output(cmd) == output
    lines = p.read_text().splitlines(keepends=True)
    p.write_text("".join(lines[1:]))
    with pytest.raises(ValueError, match="prediction keys"):
        em.report(data, predictions)
    p.write_text(lines[0] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        em.report(data, predictions)
