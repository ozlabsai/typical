"""Score the six incident replay cells. Run with PREPARED PREDICTIONS > scorecard.json."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pcdm.metrics import summarize

VIEWS = ("pairs", "history")
MODELS = ("base", *VIEWS)
CONTINUITY, CONTRIBUTION, SCENARIO = "import_רציפות", "import_תרומה", "import_תרחיש"
TASKS = (CONTINUITY, CONTRIBUTION, SCENARIO)
SAME, SEPARATE, UNKNOWN = "אותו אירוע", "אירוע נפרד", "אין מספיק מידע"


def read(path):
    rows = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        key = r["meta"]["case_id"], r["task"]
        if key in rows:
            raise ValueError(f"{path}: duplicate {key}")
        rows[key] = r
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def rate(count, total):
    return {"count": int(count), "total": int(total), "rate": float(count / total) if total else None}


def macro_f1(matrix):
    # Rows are gold classes, columns predicted classes with null last.
    answer = matrix[..., :-1]
    tp = answer.diagonal(axis1=-2, axis2=-1)
    denom = matrix.sum(-1) + answer.sum(-2)
    return (2 * tp / np.maximum(1, denom)).mean(-1)


def confusion(gold, pred, k):
    return np.bincount(gold * (k + 1) + pred, minlength=k * (k + 1)).reshape(k, k + 1)


def score(rows):
    labels = rows[0]["candidates"]
    k = len(labels)
    gold = np.array([r["label"] for r in rows])
    probs = np.array([r["probs"] for r in rows])
    if (probs.shape != (len(rows), k + 1) or not np.isfinite(probs).all() or (probs < 0).any()
            or not np.allclose(probs.sum(1), 1, atol=1e-5) or (gold < 0).any() or (gold >= k).any()
            or any(r["candidates"] != labels for r in rows)):
        raise ValueError("invalid labels or probabilities")
    pred = probs.argmax(1)
    matrix = confusion(gold, pred, k)
    summary = summarize(probs, np.eye(k + 1)[gold], gold)
    result = {m: summary[m] for m in ("acc", "nll", "brier", "ece")}
    result.update(n=len(rows), labels=labels, support=matrix.sum(1).tolist(), confusion=matrix.tolist(),
                  macro_f1=float(macro_f1(matrix)), abstentions=rate(matrix[:, -1].sum(), len(rows)))
    if rows[0]["task"] == CONTINUITY:
        same, separate, unknown = map(labels.index, (SAME, SEPARATE, UNKNOWN))
        result.update(false_merge=rate(matrix[separate, same], matrix[separate].sum()),
                      false_split=rate(matrix[same, separate], matrix[same].sum()),
                      unsupported_link=rate(matrix[unknown, same], matrix[unknown].sum()),
                      uncertainty_precision=rate(matrix[unknown, unknown], matrix[:, unknown].sum()),
                      uncertainty_recall=rate(matrix[unknown, unknown], matrix[unknown].sum()))
    return result


def interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def draws(n):
    return np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), 10_000)


def compare(before, after):
    """Paired differences by episode and across the same 10,000 resampled episode sets."""
    episodes = np.array([r["meta"]["episode"] for r in before])
    ids = np.unique(episodes)
    weights = draws(len(ids))
    k = len(before[0]["candidates"])
    gold = np.array([r["label"] for r in before])

    def matrices(rows):
        pred = np.argmax([r["probs"] for r in rows], axis=1)
        return np.array([confusion(gold[episodes == i], pred[episodes == i], k) for i in ids])

    a, b = matrices(before), matrices(after)
    delta = macro_f1(b) - macro_f1(a)
    deltas = macro_f1(np.einsum("ne,eij->nij", weights, b)) - macro_f1(np.einsum("ne,eij->nij", weights, a))
    return {"macro_f1_delta": float(macro_f1(b.sum(0)) - macro_f1(a.sum(0))),
            "ci95": interval(deltas), "by_episode": dict(zip(map(str, ids), delta.tolist()))}


def context_effect(pairs, history):
    counts = Counter()
    differences = []
    episodes = {}
    for a, b in zip(pairs, history, strict=True):
        group = episodes.setdefault(a["meta"]["episode"], Counter())
        left, right = int(np.argmax(a["probs"])), int(np.argmax(b["probs"]))
        first, second = left == a["label"], right == b["label"]
        if a["state"] == b["state"]:
            if a["label"] != b["label"] or left != right:
                raise ValueError(f"identical inputs disagree at {a['meta']['case_id']}")
            group["identical"] += 1
            differences.append(float(np.abs(np.subtract(a["probs"], b["probs"])).max()))
        elif a["label"] != b["label"]:
            group["changed"] += 1
            group["success"] += first and second
        else:
            group["stable"] += 1
            group["corrected"] += second and not first
            group["regressed"] += first and not second
    for group in episodes.values():
        counts.update(group)
    weights = draws(len(episodes))

    def paired_rate(num, den):
        totals = weights @ [g[den] for g in episodes.values()]
        scores = weights @ [num(g) for g in episodes.values()]
        valid = totals > 0
        return {**rate(num(counts), counts[den]),
                "ci95": interval(scores[valid] / totals[valid]) if valid.any() else None}

    return {"identical": counts["identical"], "max_identical_gap": max(differences, default=None),
            "transition": paired_rate(lambda g: g["success"], "changed"),
            "stable_gain": paired_rate(lambda g: g["corrected"] - g["regressed"], "stable"),
            "corrected": counts["corrected"], "regressed": counts["regressed"]}


def cell(rows):
    result = {task: score(items) for task, items in rows.items()}
    predictions = {task: [(*r["candidates"], None)[np.argmax(r["probs"])] for r in items]
                   for task, items in rows.items()}
    contradictions = sum(a == SAME and b == "תרחיש אחר"
                         for a, b in zip(predictions[CONTINUITY], predictions[SCENARIO], strict=True))
    result["contradictions"] = rate(contradictions, len(rows[CONTINUITY]))
    for field in ("latency_ms", "state_tokens"):
        values = [r[field] for items in rows.values() for r in items if field in r]
        if values:
            result[field] = dict(zip(("p50", "p95"), np.percentile(values, [50, 95]).tolist()))
    return result


def report(prepared, predictions):
    hashes = {}
    reports = {}
    majority = {}
    for view in VIEWS:
        train = read(prepared / view / "train.jsonl")
        majority[view] = {t: Counter(r["label"] for r in train.values() if r["task"] == t).most_common(1)[0][0]
                          for t in TASKS}

    for dataset in ("import_oneliner.jsonl", "challenge.jsonl"):
        expected = {view: read(prepared / view / "eval" / dataset) for view in VIEWS}
        cases = sorted({case for case, _ in expected["pairs"]})
        keys = {(case, task) for case in cases for task in TASKS}
        if any(set(rows) != keys for rows in expected.values()):
            raise ValueError(f"{dataset}: unpaired cases")

        def group(rows):
            return {t: [rows[case, t] for case in cases] for t in TASKS}

        cells, controls, context, improvements = {}, {}, {}, {}
        for view in VIEWS:
            controls[f"majority_{view}"] = cell(group({
                key: dict(r, probs=np.eye(len(r["candidates"]) + 1)[majority[view][r["task"]]])
                for key, r in expected[view].items()
            }))

        def load(model, view):
            path = predictions / model / view / dataset
            rows = read(path)
            if rows.keys() != keys:
                raise ValueError(f"{path}: prediction keys differ from evaluation")
            for key, r in rows.items():
                gold = expected["history" if view == "incoming" else view][key]
                state = gold["state"]
                if view == "incoming":
                    state = "דיווח חדש:\n" + state.split("\n\nדיווח חדש:\n", 1)[1]
                sha = r["checkpoint_sha256"]
                if (not sha or hashes.setdefault(model, sha) != sha or r["state"] != state or r["meta"]["view"] != view
                        or r.get("overflow") or r.get("state_tokens", 0) > 1024
                        or r["meta"]["episode"] != gold["meta"]["episode"]
                        or any(r[f] != gold[f] for f in ("label", "query", "candidates"))):
                    raise ValueError(f"{path}: inconsistent checkpoint or decision {key}")
            return group(rows)

        if (predictions / "base" / "incoming").exists():
            controls["base_incoming_history_gold"] = cell(load("base", "incoming"))

        runs = {}
        for model in MODELS:
            runs[model] = {v: load(model, v) for v in VIEWS}
            cells[model] = {v: cell(runs[model][v]) for v in VIEWS}
            effects = {t: context_effect(runs[model]["pairs"][t], runs[model]["history"][t]) for t in TASKS}
            context[model] = {**effects.pop(CONTINUITY), "secondary": effects}
            if model != "base":
                improvements[model] = {v: compare(runs["base"][v][CONTINUITY], runs[model][v][CONTINUITY]) for v in VIEWS}

        truth = runs["history"]["history"][CONTINUITY]
        full = {}
        for model in MODELS:
            full[model] = {}
            for view in VIEWS:
                # Read both views against full evidence only for this diagnostic.
                aligned = [dict(r, label=g["label"]) for r, g in zip(runs[model][view][CONTINUITY], truth, strict=True)]
                metrics = score(aligned)
                confusion_matrix = np.array(metrics["confusion"])
                definite = [metrics["labels"].index(label) for label in (SAME, SEPARATE)]
                total = confusion_matrix[definite].sum()
                unknown = metrics["labels"].index(UNKNOWN)
                full[model][view] = {"resolved": rate(confusion_matrix[definite, definite].sum(), total),
                                     "unresolved": rate(confusion_matrix[definite, unknown].sum()
                                                        + confusion_matrix[definite, -1].sum(), total),
                                     "false_merge": metrics["false_merge"], "unsupported_link": metrics["unsupported_link"]}
        reports[dataset.removesuffix(".jsonl")] = {
            "cells": cells, "controls": controls, "context": context, "vs_base": improvements, "full_evidence": full}
    return {"checkpoint_sha256": hashes, **reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.prepared, args.predictions), ensure_ascii=False, allow_nan=False, indent=2))
