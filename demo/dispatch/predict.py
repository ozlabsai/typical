"""Local History and routing models. Read one JSON request per line from the desk server."""
import json
import os
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path

from emergency_prepare import QUESTIONS
from emergency_routing import recommend
from extract import LABELS

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / ".context/tmp/incident/runs/history/best.pt"
OPTIONS = [
    ["אותו אירוע", "אין מספיק מידע", "אירוע נפרד"],
    ["אין מספיק מידע", "אירוע נפרד", "דיווח חוזר", "התפתחות", "מידע משלים", "סיום", "סתירה", "תיקון"],
    ["אותו תרחיש", "אין מספיק מידע", "תרחיש אחר"],
]


def line(report):
    stamp = datetime(2035, 4, 1, 17, 19) + timedelta(minutes=report["minute"])
    body = " ".join(report["text"].splitlines())
    return f'{report["source"]} | {stamp.isoformat()} | {report["site"]} | {body}'


def decide(model, state, question, options):
    result = model.choice(state, question, options)
    null = result.pop("p_null")
    distribution = {LABELS[label]: (1 - null) * p for label, p in result.items()}
    distribution["Abstain"] = null
    best = max(distribution, key=distribution.get)
    return {"label": "Uncertain" if best == "Abstain" else best,
            "p": distribution[best], "distribution": distribution}


def predict(model, report, candidates):
    start = time.perf_counter()
    choices = []
    continuity, *followups = zip(QUESTIONS.values(), OPTIONS, strict=True)
    for prior in candidates:
        while prior:
            context = "\n".join(map(line, prior))
            state = f"הקשר:\n{context}\n\nדיווח חדש:\n{line(report)}"
            if len(model.tok.encode(state, add_special_tokens=False)) <= model.max_state:
                break
            prior = prior[1:]
        else:
            continue
        first = decide(model, state, *continuity)
        rank = {"Same incident": 2, "Uncertain": 1, "Separate": 0}[first["label"]]
        choices.append(((rank, first["p"] if rank else -first["p"]), state, prior, first))
    if not choices:
        return {"overflow": True}
    choices.sort(key=lambda c: c[0], reverse=True)
    _, state, prior, first = choices[0]
    scores = [first] + [decide(model, state, q, opts) for q, opts in followups]
    return {
        "scores": scores,
        "prior": [r["id"] for r in prior],
        "inferenceMs": round((time.perf_counter() - start) * 1000),
        "comparisons": [
            {"prior": [r["id"] for r in rows], "label": score["label"], "p": score["p"]}
            for _, _, rows, score in choices
        ],
    }


if __name__ == "__main__":
    from typical import Typical

    router = json.loads(Path(__file__).with_name("router.json").read_text())
    with redirect_stdout(sys.stderr):
        model = Typical.from_pretrained(
            os.environ.get("SIGNAL_CHECKPOINT", str(CHECKPOINT)), max_state=1024, max_states=3
        )
    print(json.dumps({"device": str(model.device)}), flush=True)
    for message in sys.stdin:
        request = json.loads(message)
        if "routing" in request:
            routing = request["routing"]
            threshold = routing.pop("threshold", router["threshold"])
            result = recommend({**router, "threshold": threshold}, **routing)
        else:
            result = predict(model, **request)
        print(json.dumps(result, allow_nan=False), flush=True)
