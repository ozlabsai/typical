"""Fictional Hebrew incident timelines. Indices in Example refer to one episode only."""
from random import Random
from typing import NamedTuple


class Report(NamedTuple):
    minute: int
    source: str
    entity: str
    incident: str
    scenario: str
    kind: str
    place: str
    text: str
    summary: str = ""
    status: str = "פתוח"


class Example(NamedTuple):
    prior: tuple[int, ...]
    incoming: int
    relation: str
    pair_relation: str = ""


# Each story follows a municipal venue through a disruption and its effects on local activities.
STORIES = (
    ("שריפה", "השריפה", "פרצה שריפה", "צוותי כיבוי", "האש כובתה והסריקות הסתיימו"),
    ("הצפה", "ההצפה", "מים הציפו את הרצפה", "עובדי הניקוז", "שאיבת המים הסתיימה והאולם יבש"),
    ("הפסקת חשמל", "הפסקת החשמל", "החשמל נותק במפתיע", "חשמלאים", "אספקת החשמל חודשה בכל האגף"),
    ("קריסת תקרה", "קריסת התקרה", "חלק מהתקרה נפל", "מהנדסי העירייה", "בדיקת המהנדסים הסתיימה והאולם נשאר סגור לשיפוץ"),
    ("דליפת מים", "דליפת המים", "צינור התבקע", "שרברבים", "הצינור הוחלף ואין עוד נזילה"),
)


def episode(i: int, rng: Random) -> tuple[list[Report], list[Example]]:
    if i % 3 == 2:
        return transit(i, rng)
    kind, definite, start, crew, end = STORIES[i % len(STORIES)]
    venue = rng.choice(("מרכז קהילתי", "בית תרבות", "מרכז נוער", "מרכז ספורט"))
    street = rng.choice(("דרך ענני המשי", "שדרות ירח הנייר", "רחוב עצי הכסף", "סמטת קשת הים"))
    place = f"{venue} נווה דמיון, {street} {i + 1}"
    hall, other = rng.sample(("אורן", "גפן", "אלון", "רימון", "שקד"), 2)
    activity = rng.choice(("הרצאה", "הצגה", "סדנה", "הקרנה"))
    first, repeat = rng.sample(("internal", "telegram"), 2)
    opening = rng.choice((f"{start} באולם {hall}", f"באולם {hall} {start}"))
    arrival = rng.choice((f"{crew} הגיעו לאולם {hall}", f"ליד אולם {hall} כבר נמצאים {crew}"))
    notice = f"{opening}. לפי השומר, האולם היה ריק באותו רגע."
    witness = rng.choice((f"הייתי באולם {hall} עם עוד שני עובדים כשהתחילה {definite}. ראיתי שכתבו שהיה ריק.",
                          f"איך אומרים שאולם {hall} היה ריק? בתחילת {definite} היינו שם שלושה מהצוות."))
    vague = rng.choice(("יש פה צוות בחוץ. עדיין לא אמרו לנו מתי יסיימו.", "הצוות עוד כאן, אין לי מושג עד מתי."))
    correction = f"השומר חזר בו. בתחילת {definite} היו שלושה עובדים באולם {hall}."
    if i >= 90:
        arrival = f"לאולם {hall} הגיעו כעת {crew}"
        correction = f"הגרסה הראשונית של השומר הייתה שגויה. הוא מאשר ששלושה עובדים שהו באולם {hall} כשאירעה {definite}."
        vague = "רואים אותם מהחלון, עוד עובדים פה. לא ברור כמה זמן זה ייקח."
    times = [0]
    for _ in range(9):
        times.append(times[-1] + rng.randint(1, 5))
    times.append(times[-1] + rng.randint(40, 150))

    reports = [
        Report(0, first, "notice", "venue", "a", kind, place, notice,
               opening if first == "telegram" else ""),
        Report(times[1], "operational", "lift", "lift", "b", "תקלה במעלית", place,
               f"המעלית ליד אולם {other} תקועה. לפי הטכנאי מדובר בבלאי ישן, בלי קשר למה שקרה באולם {hall}."),
        Report(times[2], repeat, "copy", "venue", "a", kind, place, notice,
               opening if repeat == "telegram" else ""),
        Report(times[3], "operational", "log", "venue", "a", kind, place, f"{arrival} בעקבות {definite}."),
        Report(times[4], "internal", "schedule", "schedule", "a", "ביטול פעילות", place,
               f"בגלל {definite} באולם {hall} בוטלה ה{activity} שתוכננה להערב באולם {other}."),
        Report(times[5], "telegram", "witness", "venue", "a", kind, place, witness,
               f"עובד טוען ששלושה אנשים נכחו באולם {hall}."),
        Report(times[6], "operational", "log", "venue", "a", kind, place, correction),
        Report(times[7], "internal", "detail", "venue", "a", kind, place,
               f"העובדים שנכחו באולם {hall} הם עובדי התחזוקה של המרכז."),
        Report(times[8], "telegram", "message", "venue", "a", kind, place, vague, "צוות במקום ללא צפי לסיום."),
        Report(times[9], "operational", "log", "venue", "a", kind, place,
               f"באולם {hall} הסתיים הטיפול בעקבות {definite}. {end}.", status="סגור"),
        Report(times[10], "internal", "new", "second", "c", kind, place,
               f"{start} באולם {other}. לפי מנהלת המרכז אין קשר למה שקרה קודם באולם {hall}."),
    ]
    examples = [
        Example((0,), 1, "אירוע נפרד"),
        Example((0,), 2, "דיווח חוזר"),
        Example((0, 2), 3, "התפתחות"),
        Example((1,), 3, "אירוע נפרד"),
        Example((0, 2, 3), 4, "אירוע נפרד"),
        Example((0, 2), 5, "סתירה"),
        Example((0, 2, 3, 5), 6, "תיקון"),
        Example((0, 2, 3, 5, 6), 7, "מידע משלים"),
        Example((0, 2, 3, 5, 6, 7), 8, "אין מספיק מידע"),
        Example((1,), 8, "אין מספיק מידע"),
        Example((0, 2, 3, 5, 6), 9, "סיום"),
        Example((0, 2, 3, 5, 6, 7, 8), 9, "סיום", "אין מספיק מידע"),
        Example((0, 2, 3, 5, 6, 7, 8, 9), 10, "אירוע נפרד"),
    ]
    return reports, examples


def transit(i: int, rng: Random) -> tuple[list[Report], list[Example]]:
    stop = rng.choice(("כיכר המפרשים", "גן השעונים", "שוק הסחלבים"))
    place = f"מסוף {stop}, רובע הדמיון {i + 1}"
    line, other = rng.sample(range(20, 80), 2)
    bus = f"קו {line}"
    replacement = f"אוטובוס חלופי יצא לאסוף את נוסעי {bus} שנתקעו בגלל התקלה במנוע."
    reopening = "הצינור תוקן. הרציף המערבי נפתח שוב וכל הקווים עוצרים בו כרגיל."
    if i >= 90:
        replacement = f"לאחר שהמנוע שבק, נשלח רכב אחר כדי להמשיך בנסיעה של {bus}."
        reopening = "נגמרו העבודות בצנרת, חזרו להעלות נוסעים ברציף המערבי."
    reports = [
        Report(0, "operational", "platform", "pipe", "a", "סגירת רציף", place,
               "צינור התפוצץ ברציף המערבי. הרציף נסגר לכל הקווים."),
        Report(2, "telegram", "rider", "engine", "b", "תקלה באוטובוס", place,
               f"המנוע של {bus} התקלקל ביציאה מהרציף המזרחי, כולנו מחכים בחוץ.",
               f"נוסעי {bus} ממתינים בגלל תקלה במנוע."),
        Report(5, "internal", "route", "route", "a", "שינוי מסלול", place,
               f"בשל סגירת הרציף המערבי, קו {other} ידלג על המסוף ויעצור ליד הספרייה."),
        Report(8, "operational", "bus", "engine", "b", "תקלה באוטובוס", place, replacement),
        Report(12, "telegram", "queue", "engine", "b", "תקלה באוטובוס", place,
               "עדיין מחכים ליד הספסלים, מישהו יודע מה קורה?", "נוסעים ממתינים במסוף."),
        Report(15, "internal", "driver", "engine", "b", "תקלה באוטובוס", place,
               f"כל הנוסעים של {bus} עלו לאוטובוס החלופי והנסיעה נמשכה עד לתחנה האחרונה."),
        Report(rng.randint(50, 110), "operational", "platform", "pipe", "a", "סגירת רציף", place,
               reopening, status="סגור"),
    ]
    return reports, [
        Example((0,), 1, "אירוע נפרד"),
        Example((0,), 2, "אירוע נפרד"),
        Example((1,), 2, "אירוע נפרד"),
        Example((1,), 3, "התפתחות"),
        Example((0,), 3, "אירוע נפרד"),
        Example((1, 3), 4, "אין מספיק מידע"),
        Example((1, 3, 4), 5, "סיום", "אין מספיק מידע"),
        Example((0,), 5, "אירוע נפרד"),
        Example((0,), 6, "סיום"),
        Example((2,), 6, "אירוע נפרד"),
    ]
