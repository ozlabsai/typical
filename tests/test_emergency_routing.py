"""The replay uses synthetic operator labels only."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_versions_are_causal_and_eligible(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from emergency_routing import CENTERS, VIEWS, eligible, features
    from routing_scenarios import generate

    previous, splits, seen = {}, {}, set()
    for c in generate(counts=(80, 24, 32)):
        assert splits.setdefault(c["family"], c["split"]) == c["split"]
        eligible_ids = eligible(c["report"])
        seen.update(eligible_ids)
        assert len(set(eligible_ids)) == len(eligible_ids) == 8
        assert set(c["recipients"]) <= set(eligible_ids)
        prior = previous.get(c["episode"])
        assert c["version"] == len(c["history"]) + 1
        assert c["history"] == ([*prior["history"], prior["report"]] if prior else [])
        if c["previous"] is not None:
            assert prior["recipients"] == c["previous"]
        for view in VIEWS:
            key = eligible_ids[0]
            inputs = features(view, c["report"], c["history"], c["previous"], key)
            if view != "adaptive":
                assert inputs == features(view, c["report"], c["history"], [key], key)
            if view == "report":
                assert inputs == features(view, c["report"], [], None, key)
        previous[c["episode"]] = c
    assert seen == set(CENTERS)


def test_shipped_router_reproduces_held_out_counts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from emergency_routing import recommend
    from routing_scenarios import generate

    model = json.loads((ROOT / "demo/dispatch/router.json").read_text())
    card = json.loads((ROOT / "docs/research/ROUTING_SCORECARD.json").read_text())
    result = card["results"][card["selected"]]["test"]
    assert card["selected"] == model["view"]
    assert card["selected"] == max((k for k in card["results"] if k != "rules" and not k.endswith("_set")),
                                   key=lambda k: card["results"][k]["val"]["f1"])
    missed = extra = exact = reviews = total = 0
    for case in generate(seed=card["seed"]):
        if case["split"] != "test":
            continue
        ranking = recommend(model, case["report"], case["history"], case["previous"])
        centers = ranking["centers"]
        assert set(c["id"] for c in centers) == set(case["eligible"])
        assert all(0 <= c["p"] <= 1 for c in centers)
        if case["ambiguous"]:
            assert ranking["review"]
        recommended = {c["id"] for c in centers if c["proposed"]}
        actual = set(case["recipients"])
        missed += len(actual - recommended)
        extra += len(recommended - actual)
        exact += recommended == actual
        reviews += ranking["review"]
        total += 1
    assert (total, missed, extra) == (result["reports"], result["missed"], result["extra"])
    assert exact/total == result["exact"]
    assert reviews/total == result["review"]
