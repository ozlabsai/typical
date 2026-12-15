"""Turn held-out History scores into a compressed, overlapping fictional city shift."""
import json
import sys
from pathlib import Path

# Episode -> site, latitude, longitude, opening minute, category, incident name.
SITES = {
    90: ("Habima Square", 32.072252, 34.77899, 6, "fire", "Oren Hall fire"),
    91: ("Performing Arts Center", 32.076581, 34.784746, 12, "water", "Flooding in Gefen Hall"),
    92: ("Carmelit Terminal", 32.066804, 34.765902, 3, "water", "West platform pipe burst"),
    93: ("Dizengoff Square", 32.078192, 34.774218, 10, "building", "Ceiling collapse"),
    94: ("Sarona Gardens", 32.070692, 34.784908, 40, "water", "Burst pipe in Rimon Hall"),
    97: ("Suzanne Dellal Center", 32.060294, 34.764507, 0, "power", "Shaked Hall power outage"),
    98: ("Terminal 2000", 32.082933, 34.796117, 28, "water", "Platform closure"),
}
LABELS = {
    "אותו אירוע": "Same incident", "אירוע נפרד": "Separate", "דיווח חוזר": "Repeat",
    "התפתחות": "Development", "מידע משלים": "Detail", "סיום": "Resolution",
    "סתירה": "Conflict", "תיקון": "Correction", "אין מספיק מידע": "Uncertain",
    "אותו תרחיש": "Same scenario", "תרחיש אחר": "Different scenario",
}
TASKS = ["import_רציפות", "import_תרומה", "import_תרחיש"]


def shift(path):
    cases = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        meta = row["meta"]
        if meta["episode"] in SITES:
            assert meta["view"] == "history" and not row["overflow"]
            cases.setdefault(meta["case_id"], {})[row["task"]] = row

    events = []
    for episode, (site, lat, lng, offset, kind, name) in SITES.items():
        transit = episode in (92, 98)
        route = 40 if episode == 92 else 74
        names = [name, f"Bus {route} engine failure", "Bus route diverted", "Replacement bus sent",
                 "Passengers still waiting", "Journey resumed", "Platform reopened"] if transit else [
            name, "Elevator malfunction", "Initial report repeated", "Firefighters arrived" if episode == 90 else "Crews on scene",
            "Lecture canceled" if episode in (90, 91) else "Workshop canceled", "Witness disputes headcount", "Guard corrects headcount",
            "Staff identified", "Unclear activity nearby", "Work completed", "New report in another hall"]
        # Only one comparison per arrival. Anchor bus follow-ups to the bus report.
        anchors = {3: 1, 4: 1, 5: 1} if transit else {}
        for i, title in enumerate(names):
            prefix = f"{episode}:"
            candidates = [v for k, v in cases.items() if k.startswith(prefix)
                          and k.endswith(f":{i or 1}") and v[TASKS[0]]["meta"]["prior"][0] == anchors.get(i, 0)]
            rows = max(candidates, key=lambda c: len(c[TASKS[0]]["meta"]["prior"]))
            state = rows[TASKS[0]]["state"]
            source, _, _, text = state.splitlines()[-1 if i else 1].split(" | ")
            category = ("bus" if transit and i in (1, 2, 3, 5) else
                        "building" if not transit and i in (1, 4) else kind)
            minute = ([0, 3, 6, 11, 18, 28, 37] if transit else
                      [0, 3, 5, 8, 13, 18, 24, 31, 39, 51, 80])[i]
            event = dict(id=f"{episode}-{i}", title=title, site=site, lat=lat, lng=lng,
                         kind=category, minute=offset+minute, text=text, source=source)
            if not i and episode in (90, 93):
                event["urgent"] = True
            if i:
                scores = []
                for task in TASKS:
                    row = rows[task]
                    assert row["state"] == state
                    best = max(row["probs"])
                    index = row["probs"].index(best)
                    label = LABELS[row["candidates"][index]] if index < len(row["candidates"]) else "Uncertain"
                    scores.append(dict(label=label, p=round(best, 6)))
                event.update(prior=[f"{episode}-{n}" for n in rows[TASKS[0]]["meta"]["prior"]], scores=scores)
            events.append(event)
    return sorted(events, key=lambda event: event["minute"])


if __name__ == "__main__":
    print(json.dumps(shift(Path(sys.argv[1])), ensure_ascii=False, separators=(",", ":")))
