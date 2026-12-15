// A deliberately small bilingual vocabulary. Cross instruction words with
// evidence so identical observations can receive different supervision.
export const policies = [
  ['', ''],
  [
    'Track rescue crews separately but link them to the incident',
    'יש לנהל צוותי חילוץ וכיבוי באירוע נפרד ולקשר לאירוע המקורי',
  ],
  [
    'Keep medical evacuation separate but related',
    'יש להפריד בין אירועי פינוי רפואי לבין האירוע המקורי, אך לשמור על הקשר ביניהם',
  ],
  ['Require review for conflicting reports', 'דיווחים סותרים מחייבים בדיקה ידנית'],
] as const

export const words = (s: string) => s.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []

export function topics(text: string) {
  const fields: string[] = []
  if (/כיבוי|כבאי|כבאות|חילוץ|מחלצ|fire.?fighter|rescue team|fire crew|fire brigade/i.test(text))
    fields.push('crew')
  if (/פצוע|פציע|רפוא|פונ[וה]|אמבולנס|חולים|חובש|medic|injur|ambulance|hospital|casualt/i.test(text))
    fields.push('medical')
  if (/ילד|נעדר|משפח|child|missing|famil/i.test(text)) fields.push('families')
  if (/אוטובוס|הסע|bus|coach/i.test(text)) fields.push('bus')
  return fields
}

export function features(instruction: string, text: string, change: string, context: string) {
  const prior = topics(context)
  const fields = topics(text).filter((topic) => !prior.includes(topic))
  if (change === 'Conflict') fields.push('conflict')
  return [...new Set(words(instruction))].flatMap((w) => fields.map((f) => w + '/' + f))
}

export function softmax(logits: number[]) {
  const max = Math.max(...logits)
  const exps = logits.map((x) => Math.exp(x - max))
  const total = exps.reduce((a, b) => a + b)
  return exps.map((x) => x / total)
}
