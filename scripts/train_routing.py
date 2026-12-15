"""Generate Decision Factory Choice rows, fit four local routers and benchmark whole-list prediction."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from emergency_routing import CENTERS, VIEWS, features, signals
from routing_scenarios import generate
from typically_spike import row, write


def decisions(case, view):
    for key in case["eligible"]:
        tokens = features(view, case["report"], case["history"], case["previous"], key)
        yield row("\n".join(tokens), f"האם המפעיל יבחר בנמען {CENTERS[key][1]}?", ["לא", "כן"],
                  "כן" if key in case["recipients"] else "לא", "choice", "import_recipients",
                  episode=case["episode"], version=case["version"], center=key, view=view)


def metrics(y, pred, prob, review):
    hits = (y & pred).sum()
    n, k = y.shape
    top = np.argsort(-prob, axis=1, kind="stable")[:, :3]
    exact = (y == pred).all(axis=1)
    return dict(reports=n, eligible=n*k, precision=hits/max(pred.sum(), 1), recall=hits/y.sum(),
                f1=2*hits/(pred.sum()+y.sum()), exact=exact.mean(),
                recall_at_3=np.take_along_axis(y, top, axis=1).sum()/y.sum(),
                review=review.mean(), accepted_exact=exact[~review].mean() if (~review).any() else None,
                missed=int((y & ~pred).sum()), extra=int((~y & pred).sum()))


def evaluate(cases, y, prob, threshold, margin, pred=None):
    if pred is None:
        pred = prob >= threshold
    uncertain = np.array(["unclear" in signals(c["report"]) for c in cases])
    review = uncertain | ~pred.any(axis=1) | (np.abs(prob-threshold) <= margin).any(axis=1)
    return metrics(y, pred, prob, review)


def rules(cases):
    # A local desk plus current category and district on priority. No history.
    return np.array([[float(CENTERS[k][2] == "local" or c["report"]["kind"] in CENTERS[k][3]
                            or (CENTERS[k][2] == "district" and c["report"]["urgent"]))
                      for k in c["eligible"]] for c in cases])


def labels(cases):
    return np.array([[k in c["recipients"] for k in c["eligible"]] for c in cases])


def bundle_model(cases, x):
    # A class is the entire selected subset of the eligible slots, in a fixed role order.
    # Use the posterior over complete sets for the top-three comparison.
    model = DecisionTreeClassifier(max_depth=14, min_samples_leaf=6, random_state=42)
    train = x["train"].reshape((len(cases["train"]), -1)).tocsr()
    powers = 2**np.arange(len(cases["train"][0]["eligible"]))
    model.fit(train, labels(cases["train"]) @ powers)
    result = {}
    for split in ("val", "test"):
        matrix = x[split].reshape((len(cases[split]), -1)).tocsr()
        prob = model.predict_proba(matrix) @ ((model.classes_[:, None] & powers) > 0)
        pred = (model.predict(matrix)[:, None] & powers) > 0
        result[split] = evaluate(cases[split], labels(cases[split]), prob, .5, .1, pred)
    return result


def fit(view, cases, dest):
    splits = {s: [d for c in rows for d in decisions(c, view)] for s, rows in cases.items()}
    if dest:
        write(dest / view, dict(train=splits["train"], val=splits["val"], import_oneliner=splits["test"]))
    vocab = CountVectorizer(analyzer=str.splitlines, binary=True)
    vocab.fit(d["state"] for d in splits["train"])
    x = {s: vocab.transform(d["state"] for d in rows) for s, rows in splits.items()}
    y = {s: np.array([d["label"] for d in rows], dtype=bool).reshape((len(cases[s]), -1))
         for s, rows in splits.items()}
    clf = LogisticRegression(C=0.25, max_iter=500, tol=1e-6)
    clf.fit(x["train"], y["train"].ravel())
    prob = {s: clf.predict_proba(x[s])[:, 1].reshape(y[s].shape) for s in ("val", "test")}
    def val_score(cut):
        pred = prob["val"] >= cut
        return 2*(pred & y["val"]).sum()/(y["val"].sum()+pred.sum())
    threshold = max([i/100 for i in range(20, 76, 2)], key=val_score)
    model = dict(view=view, threshold=threshold, margin=.1, intercept=clf.intercept_[0],
                 weights=dict(zip(vocab.get_feature_names_out(), clf.coef_[0], strict=True)))
    result = {s: evaluate(cases[s], y[s], prob[s], threshold, model["margin"]) for s in ("val", "test")}
    result["threshold"] = threshold
    if view == "adaptive":
        cold = [dict(c, previous=None) for c in cases["test"]]
        mat = vocab.transform(d["state"] for c in cold for d in decisions(c, view))
        scores = clf.predict_proba(mat)[:, 1].reshape(y["test"].shape)
        result["no_previous"] = evaluate(cold, y["test"], scores, threshold, model["margin"])
    return model, result, bundle_model(cases, x)


def train(out, seed):
    out.mkdir(parents=True, exist_ok=True)
    splits = dict(train=[], val=[], test=[])
    with (out / "versions.jsonl").open("w") as f:
        for case in generate(seed):
            splits[case["split"]].append(case)
            print(json.dumps(case, ensure_ascii=False), file=f)
    results = {"rules": {s: evaluate(rows, labels(rows), rules(rows), .5, .1)
                         for s, rows in splits.items() if s != "train"}}
    models = {}
    for view in VIEWS:
        model, result, joint = fit(view, splits, out / "prepared")
        models[view] = model
        results[view] = result
        results[view + "_set"] = joint
        (out / f"{view}.json").write_text(json.dumps(model, sort_keys=True) + "\n")
    best = max(VIEWS, key=lambda v: results[v]["val"]["f1"])
    summary = dict(seed=seed, selected=best, selection="validation micro F1 among candidate routers",
                   versions={s: len(rows) for s, rows in splits.items()}, results=results)
    (out / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, result in results.items():
        print(name, *(f"{s} F1 {result[s]['f1']:.4f}" for s in ("val", "test")))
    print("Selected", best)
    (out / "router.json").write_text(json.dumps(models[best], sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args.out, args.seed)
