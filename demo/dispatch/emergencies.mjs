import fixture from './src/shift.json' with { type: 'json' }

export const sites = [...new Map(fixture.map(({ site, lat, lng }) => [site, { site, lat, lng }])).values()]

// Fictional civil-defense exercise. A reference is an explicit source-report ID
// supplied by the exercise desk. It never determines the model's incident owner.
function at(site) {
  const location = sites.find(s => s.site === site)
  if (!location) throw Error('Unknown site: ' + site)
  return (id, minute, source, kind, title, titleHe, text, urgent = false, reference) =>
    ({ ...location, id, minute, source, kind, title, titleHe, text, urgent, reference })
}

const hall = at('Habima Square')
const buses = at('Carmelit Terminal')
const square = at('Dizengoff Square')
const clinic = at('Sarona Gardens')
const shelter = at('Performing Arts Center')
const station = at('Terminal 2000')
const families = at('Suzanne Dellal Center')

export const arrivals = [
  hall('oren', 0, 'internal', 'fire', 'Oren Hall fire', 'שריפה באולם אורן', 'באולם אורן פרצה שריפה. לפי השומר, האולם היה ריק באותו רגע.', true),
  hall('crew', 3, 'operational', 'fire', 'Firefighters arrived', 'צוותי כיבוי הגיעו למקום', 'לאולם אורן הגיעו כעת צוותי כיבוי בעקבות השריפה.'),
  hall('witness', 4, 'telegram', 'fire', 'Witness disputes the empty hall report', 'עדה סותרת את גרסת השומר', 'איך אומרים שאולם אורן היה ריק? בזמן השריפה היינו שם עם קבוצה של ילדים מהדרום.', true),
  hall('count', 5, 'internal', 'fire', 'Six children missing after evacuation', 'שישה ילדים חסרים בספירה', 'צוות הפינוי מאולם אורן מתקן את הדיווח הראשון. מתוך 24 ילדים שהיו באולם בזמן השריפה, רק 18 הגיעו לנקודת הכינוס.', true),

  square('sirens', 6, 'operational', 'other', 'Air raid sirens interrupt the gathering', 'אזעקות קטעו את ההתכנסות בכיכר', 'בתרגיל פיקוד העורף נשמעה סדרת אזעקות. משפחות מפונות התפזרו בכיכר. אין עדיין ספירה מעודכנת.', true),
  buses('coach', 6, 'internal', 'bus', 'Evacuation bus 14 loses contact', 'נותק הקשר עם הסעת מפונים 14', 'חמ״ל ההסעות איבד קשר עם נהג הסעה 14. האוטובוס יצא עם משפחות מעוטף עזה ולא הגיע למרכז הקליטה.', true),
  shelter('shelter', 6, 'telegram', 'building', 'Calls for help from a dark shelter', 'קריאות לעזרה ממרחב מוגן חשוך', 'אנחנו במרחב המוגן מתחת לאולם. אין אור, הדלת תקועה ויש פה כמה ילדים שלא יודעים איפה ההורים שלהם.', true),
  clinic('clinic', 7, 'operational', 'power', 'Army field clinic loses power', 'הפסקת חשמל במרפאה צבאית זמנית', 'צוות רפואה במילואים מדווח על הפסקת חשמל במרפאת השדה. שני פצועים מקבלים טיפול.', true),
  hall('repeat', 7, 'telegram', 'fire', 'Old message says the hall was empty', 'הודעה ישנה על אולם ריק מופצת שוב', 'באולם אורן פרצה שריפה. לפי השומר, האולם היה ריק באותו רגע.'),
  families('register', 7, 'internal', 'other', 'Families report 12 children missing', 'משפחות מדווחות על 12 ילדים נעדרים', 'במרכז איתור המשפחות נפתחו 12 פניות על ילדים נעדרים מאז תחילת האזעקות. הרשימות הגיעו משני מוקדים.', true),
  station('photo', 8, 'telegram', 'bus', 'Photo appears to show bus 14 burning', 'תמונה ברשת: הסעה 14 עולה באש?', 'מפיצים תמונה של אוטובוס בוער ליד המסוף. כתבו שזה אוטובוס 14 של המפונים. לא ברור מתי צולמה התמונה.', true),
  buses('driver', 8, 'operational', 'bus', 'Driver of bus 14 calls from safety', 'נהג הסעה 14 יצר קשר', 'נהג הסעה 14 התקשר ממכשיר של נוסע. האוטובוס שלם וכל הנוסעים איתו. הנהג מכחיש שהאוטובוס שלו עלה באש.', false, 'photo'),

  square('injured', 9, 'telegram', 'building', 'Glass falls into the crowd', 'זכוכיות נפלו על הקהל', 'חלונות התנפצו בזמן האזעקה. כמה אנשים נפצעו מזכוכיות בכיכר, אחד מהם לא מגיב.', true),
  shelter('rescue', 9, 'operational', 'building', 'Home Front rescue team reaches shelter', 'צוות חילוץ של פיקוד העורף הגיע למרחב המוגן', 'צוות חילוץ במילואים הגיע למרחב המוגן החשוך. יש קשר קולי עם הלכודים מאחורי הדלת.'),
  station('old-photo', 9, 'internal', 'bus', 'Bus fire photo predates the exercise', 'תמונת האוטובוס הבוער צולמה בשנה שעברה', 'צוות התיעוד מצא את התמונה המקורית של האוטובוס הבוער בארכיון משנה שעברה. אין שריפה במסוף.'),
  clinic('backup', 10, 'internal', 'power', 'Clinic still offline on backup power', 'החשמל במרפאה חזר, הקשר עדיין מנותק', 'החשמל במרפאת השדה חזר בעזרת גנרטור. אי אפשר לעדכן את רישום הפצועים במערכת העירונית.'),
  families('duplicate', 10, 'operational', 'other', 'Twelve calls, six missing children', '12 פניות, שישה ילדים', 'חמ״ל המשפחות השווה את שתי הרשימות. כל ילד נרשם פעמיים. ששת השמות זהים לרשימת הנעדרים מאולם אורן.', true, 'count'),

  hall('vests', 11, 'internal', 'fire', 'Teacher recalls six yellow vests', 'המורה זיהתה שישה אפודים צהובים', 'לפי המורה, ששת הילדים שחסרים בספירה אחרי השריפה לבשו אפודים צהובים של קייטנת אורן.'),
  station('second-bus', 11, 'operational', 'bus', 'Another evacuation bus arrives without its escort', 'הסעת מפונים נוספת הגיעה בלי המלווה', 'הסעה 41 הגיעה למסוף ללא המלווה. זה אוטובוס אחר מהסעה 14. הנהג אינו יודע היכן המלווה.', true),
  square('medics', 11, 'operational', 'building', 'Medics confirm two injuries', 'צוותי הרפואה מאשרים שני פצועים', 'שני אנשים נפצעו מזכוכיות בכיכר. אחד מהם פונה ללא זיהוי עם תיק ירוק ותעודת מלווה.'),
  shelter('yellow', 12, 'telegram', 'building', 'Six yellow vests inside the shelter', 'שישה אפודים צהובים במרחב המוגן', 'עכשיו יש קצת אור. ספרתי שישה ילדים באפודים צהובים. כתוב עליהם אורן. המדריכה איתם.', true, 'vests'),

  buses('bus-list', 13, 'internal', 'bus', 'Bus 14 passenger list short by two', 'שני נוסעים חסרים ברשימת הסעה 14', 'למרות הודעת הנהג, ברשימת הקליטה של הסעה 14 חסרים שני נוסעים. בני המשפחה מבקשים בירור.', true),
  clinic('bag', 13, 'telegram', 'other', 'A green bag beside an unidentified patient', 'תיק ירוק ליד פצוע לא מזוהה', 'מתנדבת במרפאה מצאה תיק ירוק ליד פצוע שהגיע בלי פרטים. על התיק כתוב 14 או 41, קשה לקרוא.'),
  square('families', 13, 'internal', 'other', 'Two passengers stayed with the injured', 'שני נוסעים נשארו עם הפצועים', 'רכזת הפינוי זיהתה בכיכר את שני הנוסעים החסרים מהסעה 14. שניהם ירדו כדי לעזור לפצועים מהזכוכיות.', false, 'bus-list'),
  shelter('out', 14, 'operational', 'building', 'All six children brought out safely', 'ששת הילדים חולצו בשלום', 'צוות החילוץ פתח את דלת המרחב המוגן. כל הילדים והמדריכה יצאו בשלום. המורה אישרה את ששת השמות ברשימת הנעדרים.', false, 'duplicate'),

  hall('clear', 15, 'operational', 'fire', 'Hall cleared and fire extinguished', 'השריפה כובתה והסריקה הושלמה', 'השריפה באולם אורן כובתה. הסריקות הסתיימו ולא נותרו לכודים במבנה.'),
  station('call', 15, 'telegram', 'bus', 'A message from the missing escort?', 'הודעה מהמלווה הנעדר?', 'קיבלנו עכשיו הודעה קולית מהמלווה של הסעה 41 שאומר שהוא בדרך. לא ברור מתי היא נשלחה.'),
  families('reunited', 15, 'internal', 'other', 'Six families reunited', 'שש משפחות התאחדו עם ילדיהן', 'מרכז איתור המשפחות מאשר שששת הילדים מקייטנת אורן התאחדו עם משפחותיהם. כל 12 הפניות נסגרו.'),
  clinic('sync', 16, 'operational', 'power', 'Clinic sync reveals the missing escort', 'הקשר חזר למרפאה והמלווה זוהה', 'חידוש הקשר במרפאת השדה אפשר לזהות את הפצוע עם התיק הירוק. זה המלווה הנעדר של הסעה 41, והוא מקבל טיפול.', false, 'second-bus'),
  square('origin', 17, 'operational', 'building', 'The escort was injured in the square', 'המלווה נפצע בכיכר', 'צוות הרפואה מאשר שהפצוע שפונה מהכיכר עם התיק הירוק הוא המלווה שאותר במרפאה. זה אותו פצוע, לא פצוע נוסף.', false, 'sync'),
  station('late', 18, 'internal', 'bus', 'Voice message was delayed by the outage', 'ההודעה נשלחה לפני הפציעה', 'משפחת המלווה של הסעה 41 אישרה שההודעה הוקלטה לפני האזעקות והגיעה באיחור. החיפוש אחריו הסתיים.'),
  buses('arrived', 18, 'operational', 'bus', 'All passengers from bus 14 accounted for', 'כל נוסעי הסעה 14 אותרו', 'הסתיימה בדיקת הרשימות. כל נוסעי הסעה 14 אותרו, כולל השניים שעזרו לפצועים בכיכר.'),
  clinic('complete', 19, 'operational', 'power', 'Field clinic records reconciled', 'רישום הפצועים במרפאה הושלם', 'החשמל והתקשורת במרפאת השדה חזרו לשגרה. שני הפצועים מזוהים. הרשומה הכפולה נמחקה והבדיקה הסתיימה.'),
]
