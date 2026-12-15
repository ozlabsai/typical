"""Synthetic operator decisions, isolated by story family. No live demo reports or model scores."""
import random

from emergency_routing import eligible

# Opening, incident category, operator specialties. The last field never enters the observation.
FAMILIES = {
    "train": [
        ("hall", "שריפה פרצה באולם בזמן המופע", "fire", "fire"),
        ("underpass", "הצפה במעבר התת־קרקעי", "water", "utilities"),
        ("coach", "אוטובוס התנגש בגדר ביציאה מהמסוף", "bus", "transit"),
        ("balcony", "מרפסת קרסה בבניין מגורים", "building", "rescue"),
        ("blackout", "הפסקת חשמל בבניין משרדים", "power", "utilities"),
        ("runner", "רץ נפצע במהלך המרוץ וממתין לאמבולנס", "other", "medical"),
        ("garage", "עשן כבד בחניון, שני אנשים לכודים", "fire", "fire rescue"),
        ("train", "רכבת נעצרה בגלל תקלה באספקת החשמל", "bus", "transit utilities"),
        ("lift", "עובד נלכד באתר בנייה", "other", "rescue"),
        ("market", "דוכן בשוק בוער, המוכר נפצע", "fire", "fire medical"),
        ("pipe", "צינור מים התבקע מתחת לכביש", "water", "utilities transit"),
        ("stairs", "חדר מדרגות התמוטט ויש פצועים", "building", "medical rescue"),
    ],
    "val": [
        ("tunnel", "עשן עולה מתוך מנהרת רכבת", "fire", "fire transit"),
        ("tower", "כבל חשמל נפל מגג המגדל", "power", "utilities"),
        ("cliff", "מטייל נלכד על מצוק בחוף", "other", "rescue"),
        ("marathon", "משתתף במרתון נפגע ומטופל על ידי צוות רפואי", "other", "medical"),
    ],
    "test": [
        ("marina", "סירה בוערת במרינה ושני נוסעים נעדרים", "other", "fire rescue"),
        ("clinic", "מים חדרו למרפאה וגרמו להפסקת חשמל", "power", "utilities"),
        ("tram", "תאונה בקרון הרכבת הקלה, נוסעים נפצעו", "bus", "transit medical"),
        ("festival", "במה קרסה בפסטיבל פתוח", "building", "rescue"),
        ("orchard", "אש מתפשטת במטע סמוך לבתים", "fire", "fire"),
    ],
}
UPDATES = [
    ("צוות ראשון הגיע למקום", ""),
    ("אדם נוסף נפצע ונדרש טיפול רפואי", "medical"),
    ("החלו בחילוץ שני לכודים", "rescue"),
    ("כבל חשמל נקרע ברחוב הסמוך", "utilities"),
    ("עשן עולה מחדר השירות", "fire"),
    ("הכביש נחסם ותנועת האוטובוסים הופסקה", "transit"),
    ("נזק דווח בשתי שכונות נוספות", "city"),
    ("המידע הקודם אושר על ידי הצוות בשטח", ""),
]
UNCLEAR = ["לא ברור מה קרה במקום", "ייתכן שיש אירוע נוסף", "מישהו יודע מה קורה שם?"]


def generate(seed=42, counts=(600, 140, 220)):
    for split, count in zip(FAMILIES, counts, strict=True):
        rng = random.Random(f"{seed}/{split}")
        for i in range(count):
            family, opening, kind, initial = FAMILIES[split][i % len(FAMILIES[split])]
            episode = f"{split}-{i}"
            location = dict(lat=round(rng.uniform(32.055, 32.095), 5), lng=round(rng.uniform(34.766, 34.796), 5))
            history, last = [], []
            start = rng.randint(0, 1000)
            stages = [(opening, initial), *rng.sample(UPDATES, rng.randint(2, 4)), ("הטיפול הסתיים והאזור נפתח מחדש", "")]
            for index, (message, specialty) in enumerate(stages):
                unclear = rng.random() < 0.12
                priority = rng.random() < (0.36 if index == 0 else 0.18)
                if index == len(stages) - 1:
                    unclear = priority = False
                text = rng.choice(UNCLEAR) if unclear else message
                report = dict(**location, kind=kind if index == 0 or rng.random() < 0.45 else "other",
                              source=rng.choice(["internal", "telegram", "operational"]),
                              urgent=priority, text=text, minute=start + 5 * index)
                local, district, city, *_ = pool = eligible(report)
                # The fictional operator sees additional details that may be absent in the report.
                selected = {local, *initial.split(), *specialty.split()}
                if priority or city in selected or rng.random() < 0.07:
                    selected.add(district)
                if priority and (len(selected) >= 4 or rng.random() < 0.38):
                    selected.add(city)
                selected.update(k for k in last if rng.random() < 0.74)
                if rng.random() < 0.12:
                    # Inconsistent selections are intentional. Keep even inconvenient labels.
                    key = rng.choice(pool[1:])
                    selected.symmetric_difference_update([key])
                # Some simulated operators did not save a prior selection.
                previous = last if index and rng.random() < 0.7 else None
                yield dict(split=split, family=family, episode=episode, version=index+1, report=report,
                           history=history, previous=previous, eligible=pool, recipients=sorted(selected),
                           ambiguous=unclear)
                history = [*history, report]
                last = sorted(selected)
