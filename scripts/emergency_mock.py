"""Write fictional Hebrew emergency reports and paired continuity examples to a new directory."""
import argparse
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

if __package__:
    from .emergency_stories import episode
else:
    from emergency_stories import episode


HEADERS = {
    "internal": "מזהה ישות,כותרת,זמן עדכון אחרון,זמן יצירת ישות,זמן תחילת אירוע,תוכן,"
                "האם המציאות מבצעית,מציאות,גורם יוצר,יחידה מדווחת,מיקום גאוגרפי",
    "telegram": "מזהה ישות,זמן עדכון אחרון,זמן יצירת הישות,זמן תחילת אירוע,כותרת,תוכן,תוכן מסוכם,"
                "סוגים,מהויות,צד מקור,האם מבצעי,גזרה,עיר,מעורבים,ערוץ,רמת אמינות,קישורים לתמונות,"
                "תיוגים לתמונות,מיקום גאוגרפי,קטגוריית זמן,צד יזם,צד מושפע",
    "operational": "מזהה ישות,זמן עדכון הישות,זמן יצירת הישות,זמן התחלה,מזהה דיווח מקור,"
                   "מזהה דיווח על סמך,מספר גרסא לדיווח,כותרת,תוכן,האם המציאות מבצעית?,מציאות,"
                   "מקום,קו דיווח,אזורים,מיקום גאוגרפי,סטטוס דיווח,מהות אירוע,מזהה יחידה מדווחת,"
                   "יחידה מדווחת,יחידות נמענות,הערות,משתמש מעדכן,צד יוזם,האם אירוע בולט?,"
                   "מקור הדיווח,האם בוטל?,האם אינו פעיל?",
}
DECISIONS = "הקשר,דיווח חדש,רציפות,תרומה,תרחיש"
UNKNOWN = "אין מספיק מידע"


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header.split(","))
        writer.writerows(rows)


def generate(out: Path, seed: int = 42):
    rng = random.Random(seed)
    metadata = random.Random(f"metadata-{seed}")
    sources = {source: [] for source in HEADERS}
    truth, cases = [], []
    views = {split: {"pairs": [], "history": []} for split in ("train", "val", "test")}
    for i in range(100):
        split = "train" if i < 80 else "val" if i < 90 else "test"
        reports, examples = episode(i, rng)
        base = datetime(2035, 1, 1, metadata.randrange(6, 20), metadata.randrange(60)) + timedelta(days=i)
        zone = metadata.choice(("צפון", "דרום", "מרכז"))
        geo = f"0.{metadata.randrange(1000, 9999)},0.{metadata.randrange(1000, 9999)}"
        first_seen, entities, visible = {}, {}, []
        for index, r in enumerate(reports):
            arrival = base + timedelta(minutes=r.minute)
            updated = arrival.isoformat()
            key = r.source, r.entity
            if key in entities:
                entity, created, start, version = entities[key]
                version += metadata.choice((1, 2, 4))
            else:
                entity = f"mock-{metadata.getrandbits(64):016x}"
                created = updated
                # Vary reported onset slightly so exact timestamp equality cannot identify an incident.
                onset = first_seen.setdefault(r.incident, arrival)
                start = (onset - timedelta(minutes=metadata.randrange(6))).isoformat()
                version = 1
            entities[key] = entity, created, start, version

            title = f"{r.kind} | {r.place}"
            if r.source == "internal":
                row = (entity, title, updated, created, start, r.text, "לא", "תרגיל", "מוקד דמו", "שירות עירוני", geo)
            elif r.source == "telegram":
                row = (entity, updated, created, start, title, r.text, r.summary, "דיווח", r.kind, "תושבים",
                       "לא", zone, "עיר הדגמה", "", f"עדכוני דמו {zone}", "טרם אומת", "", "", geo, "הווה", "", "")
            else:
                inactive = "כן" if r.status == "סגור" else "לא"
                row = (entity, updated, created, start, "", "", version, title, r.text, "לא", "תרגיל",
                       r.place, "עירוני", zone, geo, r.status, r.kind, "demo-01", "מוקד דמו", "שירות עירוני",
                       "", "מדמה", "", "לא", "מוקד עירוני", "לא", inactive)
            sources[r.source].append(row)
            truth.append((i, split, index, r.source, entity, updated, f"{i}-{r.incident}", f"{i}-{r.scenario}"))
            visible.append(" | ".join(filter(None, (r.source, updated, r.place, r.text))))

        for ex in examples:
            cases.append((i, " ".join(map(str, ex.prior)), ex.incoming))
            last = ex.prior[-1]
            same = reports[last].scenario == reports[ex.incoming].scenario
            for view, rows in views[split].items():
                prior = (last,) if view == "pairs" else ex.prior
                relation = (ex.pair_relation or ex.relation) if view == "pairs" else ex.relation
                continuity = relation if relation in (UNKNOWN, "אירוע נפרד") else "אותו אירוע"
                scenario = UNKNOWN if relation == UNKNOWN else "אותו תרחיש" if same else "תרחיש אחר"
                rows.append(("\n".join(visible[j] for j in prior), visible[ex.incoming], continuity, relation, scenario))

    out.mkdir(parents=True, exist_ok=False)
    for source, rows in sources.items():
        write_csv(out / f"{source}.csv", HEADERS[source], rows)
    latest = {r[0]: r for r in sources["operational"]}
    write_csv(out / "operational_latest.csv", HEADERS["operational"], sorted(latest.values(), key=lambda r: r[1]))
    write_csv(out / "truth.csv", "episode,split,index,source,entity_id,updated_at,incident,scenario", truth)
    write_csv(out / "cases.csv", "episode,prior,incoming", cases)
    for split, variants in views.items():
        (out / split).mkdir()
        for name, rows in variants.items():
            write_csv(out / split / f"{name}.csv", DECISIONS, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new directory.")
    generate(args.out, args.seed)
