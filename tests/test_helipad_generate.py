"""The generator against the review's findings (C1, ML-2, I11, M9): verdict-first construction, real-like density in every
verdict class, a floor for rare statuses, mass near the thresholds, and no line-count shortcut to the labels."""
import random
import re
import statistics
from collections import Counter, defaultdict
from functools import cache

from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeClassifier

from helipad.case import ALLOWED, DEFAULT_CAP, LIMIT_NAME, PAD_HALF, RINGS, render_case, visible
from helipad.generate import VERDICT_MIX, sample_balanced, sample_case
from helipad.rows import case_rows
from helipad.rules import judge, triggers, verdict
from scripts.helipad_baselines import features

N = 6000
OSM_ZONES = {"military_area", "minefield"}


@cache
def _data():
    return sample_balanced(N, seed=0)


def _share(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


def _violated(line: str, item: str) -> bool:
    """The line prints `item`'s limit as violated: '<limit ...>: inside by' (or 'above by' for the rotor limit)."""
    return bool(re.search(re.escape(LIMIT_NAME[item]) + r"[^|:]*: (inside|above) by", line))


def test_printed_inside_iff_the_rules_trigger():                  # Plan 3: text and labels cannot disagree
    inside = Counter()
    for c, _, _ in _data():
        v = visible(c)
        lines = render_case(v).split("\n")
        t = triggers(v)
        inside.update(k for k, hit in t.items() if hit)
        obs = lines[lines.index("Obstacles (deciding first):") + 1:] if v.obstacles else []
        assert len(obs) == len(v.obstacles)
        for k, line in enumerate(obs):
            for item in ("pad", "very_low_10", "low_50", "high_300", "ultra_1km", "low_wires"):
                assert _violated(line, item) == (k in t[item]), (c.name, item, line)
        zl = {z: ln for z, ln in zip(v.zones, (ln for ln in lines if ln.startswith("Zone:")))}
        for z, line in zl.items():
            if z.kind == "minefield":
                assert _violated(line, "minefield_500") == (z.dist_center_m <= 500), line
            if z.kind == "hv_corridor":
                assert _violated(line, "high_300") == (z.dist_center_m - PAD_HALF < 300), line
    assert min(inside[k] for k in ("pad", "very_low_10", "low_50", "high_300", "ultra_1km", "low_wires")) > 100, inside


def test_deterministic():
    a, b = sample_balanced(50, seed=3), sample_balanced(50, seed=3)
    assert [render_case(c) for c, _, _ in a] == [render_case(c) for c, _, _ in b]
    assert [(i, v) for _, i, v in a] == [(i, v) for _, i, v in b]
    assert [render_case(c) for c, _, _ in a] != [render_case(c) for c, _, _ in sample_balanced(50, seed=4)]


def test_labels_are_rule_labels_on_the_visible_case():
    for c, items, v in _data()[:1500]:
        shown = visible(c)
        assert items == judge(shown) and v == verdict(shown, items)
        assert items == judge(c)   # the cap and the printed precision hide nothing the rules use


def test_verdict_mix_is_constructed():
    mix = Counter(v for _, _, v in _data())
    for k, p in VERDICT_MIX.items():
        assert abs(mix[k] / N - p) < 0.03
    rng = random.Random(0)   # no target given: drawn from the mix, and still built to it
    free = Counter(verdict(v, judge(v)) for v in (visible(sample_case(rng, "x")) for _ in range(1500)))
    for k, p in VERDICT_MIX.items():
        assert abs(free[k] / 1500 - p) < 0.04


def test_every_reachable_status_has_a_floor():
    seen = Counter((i, s) for _, items, _ in _data() for i, s in items.items())
    # pad/probably_fails stays a candidate for teacher labels (Plan 2) but the rules, like lz_check, never emit it
    reachable = {(i, s) for i, ss in ALLOWED.items() for s in ss} - {("pad", "probably_fails")}
    assert set(seen) == reachable
    assert min(seen.values()) >= 0.01 * N, min(seen.items(), key=lambda kv: kv[1])


def test_approved_cases_are_as_dense_as_failing_ones():
    raw, shown = defaultdict(list), defaultdict(list)
    for c, _, v in _data():
        raw[v].append(len(c.obstacles))
        shown[v].append(len(visible(c).obstacles))
    bad = raw["probably_fails"] + raw["fails"]
    assert abs(statistics.mean(raw["approved"]) / statistics.mean(bad) - 1) < 0.2
    assert abs(statistics.mean(shown["approved"]) / statistics.mean(shown["probably_fails"] + shown["fails"]) - 1) < 0.1
    assert _share(n == DEFAULT_CAP for n in shown["approved"]) > 0.8      # real approved sites render the full list
    assert statistics.median(raw["approved"]) >= 40                        # real complete fetches: 42-60
    assert min(raw["approved"]) == 0 and 60 <= max(len(c.obstacles) for c, _, _ in _data()) <= 67   # + video findings and one near 300 m


def test_real_forms_without_contradictions():
    zone_forms, labels = set(), set()
    for c, _, _ in _data():
        osm = "osm" not in c.core_missing
        video = c.belly is not None
        for o in c.obstacles:
            labels.add((o.label, o.height_src))
            assert osm or o.source == "video"
            assert video or o.source == "map"
            assert (o.kind == "wire") <= (o.source == "video")
            assert (o.height_src == "iec") == o.label.startswith("high-voltage line")
            assert (o.bearing is None) == (o.source == "video")   # only the map gives a direction
        for z in c.zones:
            zone_forms.add((z.kind, z.bearing is not None, z.inside_pad))
            assert osm or z.kind not in OSM_ZONES
            assert c.govmap_ok or z.kind != "firing_zone"
            assert c.corridors_ok or z.kind != "hv_corridor"
            if z.kind == "firing_zone":   # GovMap form: the tolerance that hit, no bearing
                assert z.dist_center_m in (0, 500, 1000) and z.bearing is None and z.inside_pad == (z.dist_center_m == 0)
    assert {("military_area", True, False), ("military_area", False, True), ("nature_reserve", True, False),
            ("nature_reserve", False, False), ("firing_zone", False, True), ("firing_zone", False, False),
            ("hv_corridor", True, False), ("minefield", True, False)} <= zone_forms
    assert {("high-voltage line 161 kV", "iec"), ("power line (voltage unknown)", "unknown"), ("power pole", "unknown"),
            ("lit road (row of lighting poles)", "unknown"), ("building", "levels")} <= labels
    by_verdict = defaultdict(list)
    for c, _, v in _data():
        by_verdict[v].append(c)
    for v, cs in by_verdict.items():   # every real fetch so far has both layers down
        assert _share(not c.govmap_ok for c in cs) > 0.5 and _share(not c.corridors_ok for c in cs) > 0.5, v


def test_runs_of_unknown_height_poles_at_increasing_distances():
    rows = [sorted(o.dist_edge_m for o in c.obstacles if o.kind == "power_pole" and o.height_src == "unknown") for c, _, _ in _data()]
    long = [r for r in rows if len(r) >= 5]
    assert len(long) > 0.1 * N and all(len(set(r)) > 1 for r in long)


def test_deciding_obstacles_sit_near_the_thresholds_on_both_sides():
    hit, miss = [], []
    for c, _, _ in _data():
        for _, lo, hi, ring in RINGS:   # map obstacles: a video finding's distance is its class's (the merge sets it)
            d = [o.dist_edge_m for o in visible(c).obstacles if lo <= o.height_m < hi and not o.in_pad and o.source != "video"]
            if d and min(d) < ring:
                hit.append(any(0.85 * ring <= x < ring for x in d))
            elif d:
                miss.append(min(d) <= 1.15 * ring)
    assert _share(hit) > 0.4 and _share(miss) > 0.4
    heights = [o.height_m for c, _, _ in _data() for o in c.obstacles if o.height_src in ("tagged", "measured")]
    near = [h for h in heights if any(0.85 * e <= h <= 1.15 * e for e in (1.2, 4.5, 24, 76))]
    assert len(near) > 0.25 * len(heights) and any(h < 4.5 for h in near) and any(h >= 4.5 for h in near)


def _shortcut_features(state: str) -> dict:
    """scripts/helipad_baselines.features plus what the review's count tree also saw: obstacle lines, certain heights,
    counts by kind and inside each ring, the nearest distance. It never pairs a height with its own distance."""
    f = features(state)
    lines = [ln for ln in state.split("\n") if " | " in ln and not ln.startswith(("Zone:", "Obstacles"))]
    dist = [float(ln.split(" m from pad edge")[0].rsplit(" ", 1)[1]) for ln in lines if " m from pad edge" in ln]
    f |= {"obstacle_lines": len(lines), "certain": sum(" m (" in ln for ln in lines), "nearest": min(dist, default=9999)}
    f |= {f"closer_{r}": sum(d < r for d in dist) for r in (10, 50, 300)}
    f |= {w: sum(w in ln for ln in lines) for w in ("power", "lit road", "overhead wire", "building")}
    return f


def test_line_count_tree_cannot_shortcut_the_labels():
    """ML-2: the old generator gave this tree 0.86 verdict / 0.81 items; majority class is 0.35 / 0.70."""
    def by_family(data):
        out = defaultdict(lambda: ([], []))
        for c, _, _ in data:
            for r in case_rows(c):
                X, y = out[r["meta"]["family"]]
                X.append(_shortcut_features(r["state"]))
                y.append(r["candidates"][r["label"]])
        return out

    train, held = by_family(_data()[:3000]), by_family(sample_balanced(1000, seed=1))
    acc, item_hits = {}, []
    for fam, (X, y) in train.items():
        vec = DictVectorizer()
        tree = DecisionTreeClassifier(max_depth=8, random_state=0).fit(vec.fit_transform(X), y)
        ok = [p == t for p, t in zip(tree.predict(vec.transform(held[fam][0])), held[fam][1])]
        acc[fam] = _share(ok)
        if fam != "verdict":
            item_hits += ok
    assert acc["verdict"] <= 0.70, acc
    assert _share(item_hits) <= 0.88, acc


VIDEO_LABEL = re.compile(r"^(tree|building|wall or fence|pole) \(video; height (below 1\.2 m|1\.2–4\.5 m|4\.5–24 m|above 24 m), "
                         r"(below 10 m|10–50 m|50–300 m|above 300 m) from the camera\)$")


def test_video_findings_take_the_real_form():                     # Plan 3: what helipad.frames.video_findings emits
    from helipad import frames as fr
    n = 0
    for c, _, _ in _data():
        for o in c.obstacles:
            if o.source != "video":
                continue
            n += 1
            assert o.bearing is None
            if o.kind == "wire":
                assert o.height_src == "unknown" and o.label.startswith("overhead wire (video;"), o
                continue
            m = VIDEO_LABEL.match(o.label)
            assert m and o.height_src == "estimated" and not o.in_pad, o
            (hlo, hhi), (dlo, dhi) = fr.HEIGHT_M[m[2]], fr.DIST_M[m[3]]
            assert hlo <= o.height_m < hhi and dlo <= o.dist_center_m < dhi, o
            assert o.dist_edge_m == round(max(0.0, o.dist_center_m - PAD_HALF), 1), o
    assert n > 0.3 * N


def _template(line: str) -> str:
    """A rendered obstacle line with its numbers blanked, except in the label (the label carries the class ranges)."""
    label, rest = line.split(" | ", 1)
    return label + " | " + re.sub(r"\d+(\.\d+)?", "#", rest)


def test_a_real_video_case_renders_lines_the_generator_produces():
    from helipad.case import SiteCase
    from helipad.frames import video_findings
    from tests.test_helipad_frames_rows import frame
    seen = [frame(0.0, wires=("yes", 0.8)),
            frame(1.0, tallest_type=("tree", 0.8), tallest_height=("4.5–24 m", 0.7), tallest_distance=("50–300 m", 0.7)),
            frame(2.0, tallest_type=("pole", 0.8), tallest_height=("4.5–24 m", 0.7), tallest_distance=("10–50 m", 0.8)),
            frame(3.0, tallest_type=("building", 0.8), tallest_height=("above 24 m", 0.6), tallest_distance=("50–300 m", 0.6)),
            frame(4.0, tallest_type=("tree", 0.9), tallest_height=("1.2–4.5 m", 0.8), tallest_distance=("below 10 m", 0.6))]
    obs, _ = video_findings(seen, "v01")
    assert len(obs) == 5
    real = render_case(SiteCase("S9", 1, obs, [], 2.0, 6.0, None, None, "clear", True, ()), cap=len(obs)).split("\n")
    lines = [ln for ln in real if ln.endswith("| video")]
    assert len(lines) == 5
    generated = {_template(ln) for c, _, _ in _data() for ln in render_case(c).split("\n") if ln.endswith("| video")}
    assert all(_template(ln) in generated for ln in lines), [ln for ln in lines if _template(ln) not in generated]


def test_high_obstacles_near_300_m_from_every_source():         # Plan 3: high_300 sat flat at .84 on contrast
    near, seen = 0, Counter()
    for c, _, _ in _data():
        hits = [o for o in visible(c).obstacles if 24 <= o.height_m < 76 and not o.in_pad and 240 <= o.dist_edge_m <= 360]
        near += bool(hits)
        seen.update(("video" if o.source == "video" else o.height_src, o.dist_edge_m < 300) for o in hits)
    assert near >= 0.15 * N, near
    for src in ("tagged", "levels", "iec", "measured", "estimated", "unknown"):
        assert min(seen[src, True], seen[src, False]) >= 20, seen
    assert seen["video", True] >= 20, seen   # a video "above 300 m" class lands past 317.5 m: outside it is never near


def test_video_findings_decide_rings_and_wires_both_ways():      # >= 8% of cases, with fails and passes outcomes
    from helipad.generate import video_role
    roles = Counter(video_role(c) for c, _, _ in _data())
    assert roles["hit"] >= 0.05 * N and roles["clear"] >= 0.03 * N and roles["hit"] + roles["clear"] >= 0.08 * N, roles
