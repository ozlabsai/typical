"""Feature extraction and dependency-free inference for the fictional Signal desk."""
import math

# Fictional quadrants within the demo map. Profiles do not represent real jurisdictions.
CENTERS = {
    "nw": ("Northwest desk", "מוקד צפון־מערב", "local", ()),
    "ne": ("Northeast desk", "מוקד צפון־מזרח", "local", ()),
    "sw": ("Southwest desk", "מוקד דרום־מערב", "local", ()),
    "se": ("Southeast desk", "מוקד דרום־מזרח", "local", ()),
    "north": ("Northern district", "מחוז צפון", "district", ()),
    "south": ("Southern district", "מחוז דרום", "district", ()),
    "city": ("City coordination", "תיאום עירוני", "city", ()),
    "fire": ("Fire service", "כיבוי אש", "service", ("fire",)),
    "rescue": ("Rescue service", "חילוץ", "service", ("rescue", "building")),
    "medical": ("Medical response", "רפואה", "service", ("medical",)),
    "transit": ("Transport desk", "תחבורה", "service", ("bus",)),
    "utilities": ("Utilities desk", "תשתיות", "service", ("water", "power")),
}
TERMS = {
    "fire": ("שריפ", "אש ", "עשן", "בוער", "כיבוי", "fire", "smoke", "burning"),
    "rescue": ("לכוד", "נלכד", "נעדר", "חילוץ", "חולצ", "פינוי", "מפנים", "לא אותר",
               "לא מצליחים לצאת", "missing", "trapped", "rescue", "evacuat"),
    "medical": ("פצוע", "נפגע", "נפצע", "רפוא", "אמבולנס", "פונה לבית", "טיפול", "injur", "ambulance", "hurt"),
    "building": ("קרס", "קריס", "התמוטט", "מבנה", "collapse"),
    "bus": ("אוטובוס", "רציף", "קו ", "רכב", "רכבת", "תאונ", "כביש", "bus", "train", "collision"),
    "water": ("הצפ", "מוצף", "מים", "ניקוז", "flood", "water"),
    "power": ("חשמל", "תאורה", "כבל", "power", "electric"),
    "spread": ("שכונ", "רחובות", "התפשט", "נוסף", "סמוך", "blocks", "spread"),
    "closed": ("הסתיי", "הושל", "חזרה לשגרה", "כובתה", "נפתח מחדש", "resolved", "reopened"),
    "unclear": ("לא ברור", "ייתכן", "אולי", "?", "unknown", "possibly"),
}
VIEWS = ("report", "incident", "contextual", "adaptive")


def eligible(report):
    north = report["lat"] >= 32.073
    quadrant = ("n" if north else "s") + ("e" if report["lng"] >= 34.78 else "w")
    return [quadrant, "north" if north else "south", "city",
            *(key for key, (_, _, level, _) in CENTERS.items() if level == "service")]


def signals(report):
    text = report["text"].lower()
    tags = {tag for tag, terms in TERMS.items() if any(term in text for term in terms)}
    if report.get("urgent"):
        tags.add("priority")
    return tags


def features(view, report, history, previous, key):
    """Only observable inputs. Previous is an explicitly saved earlier operator list, or None."""
    _, _, level, topics = CENTERS[key]
    now = signals(report)
    past = set()
    fields = {"source=" + report["source"], "kind=" + report["kind"], *("text=" + t for t in now)}
    if view != "report" and history:
        for older in history[-6:]:
            past.update(signals(older))
            past.add(older["kind"])
        fields.update("history=" + t for t in past)
        fields.add("update")
    # Interactions let one shared linear head learn a different response per candidate.
    tokens = {key, *(key + "/" + f for f in fields)}
    if view in ("contextual", "adaptive"):
        tokens.add("level=" + level)
        tokens.update(level + "/" + f for f in fields)
        if report["kind"] in topics:
            tokens.add("profile/kind")
        if now.intersection(topics):
            tokens.add("profile/text")
        if past.intersection(topics):
            tokens.add("profile/history")
    if view == "adaptive" and history and previous is not None:
        tokens.add("selection/known")
        if key in previous:
            tokens.update(("selection/previous", level + "/previous"))
    return sorted(tokens)


def scores(model, report, history, previous):
    weights = model["weights"]
    result = []
    for key in eligible(report):
        tokens = features(model["view"], report, history, previous, key)
        logit = model["intercept"] + sum(weights.get(t, 0) for t in tokens)
        p = 1 / (1 + math.exp(-logit))
        name, he, level, _ = CENTERS[key]
        result.append(dict(id=key, name=name, he=he, level=level, p=p, proposed=p >= model["threshold"],
                           prior=previous is not None and key in previous))
    return sorted(result, key=lambda c: -c["p"])


def recommend(model, report, history, previous):
    recipients = scores(model, report, history, previous)
    review = ("unclear" in signals(report) or not any(c["proposed"] for c in recipients)
              or any(abs(c["p"] - model["threshold"]) <= model["margin"] for c in recipients))
    return dict(view=model["view"], threshold=model["threshold"], review=review,
                history=len(history[-6:]), usedPrevious=previous is not None and model["view"] == "adaptive",
                centers=recipients)
