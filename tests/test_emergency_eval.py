"""Prediction export, including ragged choices and rejection of fallback scores."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import emergency_eval as ev  # noqa: E402


def fake_decider(*args, **kwargs):
    return SimpleNamespace(max_state=1024, native={"m": SimpleNamespace(render="letters")},
                           tok=lambda texts, **kw: {"input_ids": [s.split() for s in texts]})


def case(task="a"):
    return {"state": "הקשר:\nשריפה\n\nדיווח חדש:\nהגיעו צוותים", "query": "?",
            "task": task, "candidates": ["כן", "לא"], "meta": {"case_id": "1", "view": "history"}}


def test_mixed_lengths_and_null(monkeypatch):
    probs = np.array([[.2, .5, 0, .3], [.1, .2, .3, .4]])
    monkeypatch.setattr(ev, "_score_native", lambda *_: (probs, 0))
    rows = [case(), dict(case("b"), candidates=["דיווח", "תיקון", "סיום"])]
    a, b = ev.predict(fake_decider(), rows, "sha")
    assert a["probs"] == [.2, .5, .3] and b["probs"] == [.1, .2, .3, .4]
    assert b["candidates"] == rows[1]["candidates"]
    assert a["checkpoint_sha256"] == "sha" and a["state_tokens"] > 0 and a["latency_ms"] >= 0


@pytest.mark.parametrize("scores,overflow,error", [
    ([.5, .5, 0], 1, RuntimeError), ([.9, .3, 0], 0, ValueError), ([float("nan"), 0, 0], 0, ValueError),
])
def test_invalid_native_result(monkeypatch, scores, overflow, error):
    monkeypatch.setattr(ev, "_score_native", lambda *_: (np.array([scores]), overflow))
    with pytest.raises(error):
        list(ev.predict(fake_decider(), [case()], "sha"))


def test_preflight():
    dec = fake_decider()
    with pytest.raises(ValueError, match="Duplicate"):
        ev.preflight([case(), case()], dec.tok, "letters")
    for invalid in (dict(case(), state="s " * 1025), dict(case(), query="q " * 1025)):
        with pytest.raises(ValueError, match="overflow"):
            ev.preflight([invalid], dec.tok, "letters")


def test_incoming_control_and_atomic_output(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "PCDMDecider", fake_decider)
    monkeypatch.setattr(ev, "_score_native", lambda *_: (np.array([[.2, .6, .2]]), 0))
    (tmp_path / "best.pt").touch()
    data = tmp_path / "eval"
    data.mkdir()
    out = tmp_path / "predictions"
    (data / "import_oneliner.jsonl").write_text(json.dumps(case()))
    with pytest.raises(FileNotFoundError):
        ev.evaluate(tmp_path, tmp_path, out)
    assert not out.exists()
    (data / "challenge.jsonl").write_text(json.dumps(case()))
    ev.evaluate(tmp_path, tmp_path, out, incoming_only=True)
    for path in out.iterdir():
        row = json.loads(path.read_text())
        assert row["state"] == "דיווח חדש:\nהגיעו צוותים"
        assert row["meta"]["view"] == "incoming"
    with pytest.raises(FileExistsError):
        ev.evaluate(tmp_path, tmp_path, out)
