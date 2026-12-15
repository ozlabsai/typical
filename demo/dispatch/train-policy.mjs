// node --experimental-strip-types train-policy.mjs
import { writeFileSync } from 'node:fs'
import { features, softmax } from './src/policyFeatures.ts'

// Labels: preserve History, start a related timeline, ask for review.
// Each row is judged under every instruction. Held-out phrasing and reports
// stay out of fitting. Cases are fictional and contain no production data.
const instructions = [
  ['Keep the current decision', 'ללא שינוי', 'Standard handling'],
  [
    'Separate rescue crews',
    'Track fire crews separately',
    'Link rescue team arrivals as separate incidents',
    'יש להפריד צוותי חילוץ',
    'צוותי כיבוי באירוע נפרד',
    'חילוץ וכיבוי בנפרד',
  ],
  [
    'Separate medical evacuation',
    'Track medical reports separately',
    'Keep medical transfers related',
    'פינוי רפואי בנפרד',
    'יש להפריד פינוי פצועים',
    'להפריד בין אירועי פינוי רפואי',
  ],
  [
    'Review contradictions',
    'Require review for conflicts',
    'Check conflicting reports',
    'סתירות לבדיקה',
    'דיווחים סותרים לבדיקה',
    'בדיקה ידנית במקרה של סתירה',
  ],
]
const training = [
  ['Fire crew on scene', 1],
  ['צוותי כיבוי הגיעו', 1],
  ['Rescue team called', 1],
  ['חילוץ בדרך', 1],
  ['Ambulance arrived', 2],
  ['פינוי רפואי החל', 2],
  ['Taken to hospital', 2],
  ['פצוע אחד', 2],
  ['Smoke in the hall', 0],
  ['האש כבתה', 0],
  ['Bus arrived', 0],
  ['ילדים בהסעה', 0],
  ['עוד צוותי כיבוי הגיעו', 0, 'כיבוי במקום'],
  ['Second ambulance', 0, 'Ambulance arrived'],
]
const held = [
  ['Firefighters reached the school', 1],
  ['המחלצים נכנסו למבנה', 1],
  ['Two people injured in the square', 2],
  ['חובשים מטפלים בשניים', 2],
  ['האולם ריק', 0],
  ['The coach returned', 0],
  ['Fire brigade finished', 0, 'Rescue team reached the school'],
  ['פצוע נוסף', 0, 'דווח על פציעה'],
]
const unseen = [
  ['Continue normal handling', 'להמשיך כרגיל'],
  [
    'Track rescue crews separately but link them to the incident',
    'יש לנהל צוותי חילוץ וכיבוי באירוע נפרד ולקשר לאירוע המקורי',
  ],
  [
    'Keep medical evacuation separate but related',
    'יש להפריד בין אירועי פינוי רפואי לבין האירוע המקורי, אך לשמור על הקשר ביניהם',
  ],
  ['Require review for conflicting reports', 'דיווחים סותרים מחייבים בדיקה ידנית'],
]
function cases(prompts, reports) {
  const rows = []
  prompts.forEach((list, intent) => {
    for (const prompt of list)
      for (const [text, topic, prior = ''] of reports)
        for (const conflict of [true, false]) {
          const target = intent === 3 && conflict ? 2 : intent !== 0 && intent === topic ? 1 : 0
          rows.push([features(prompt, text, conflict ? 'Conflict' : 'Development', prior), target])
        }
  })
  return rows
}
const weights = {}
const bias = [0, 0, 0]
function predict(keys) {
  const logits = [...bias]
  for (const k of keys) weights[k]?.forEach((w, i) => (logits[i] += w))
  return softmax(logits)
}
const train = cases(instructions, training)
for (let epoch = 0; epoch < 100; epoch++) {
  const grad = {}
  for (const [keys, target] of train) {
    const errors = predict(keys).map((p, i) => Number(i === target) - p)
    for (const k of ['bias', ...keys]) {
      const g = (grad[k] ??= [0, 0, 0])
      errors.forEach((e, i) => (g[i] += e))
    }
  }
  for (const [k, g] of Object.entries(grad)) {
    const w = k === 'bias' ? bias : (weights[k] ??= [0, 0, 0])
    g.forEach((x, i) => (w[i] += (0.08 * x) / Math.sqrt(epoch + 1)))
  }
}
const test = cases(unseen, held)
const correct = test.filter(([keys, y]) => {
  const p = predict(keys)
  return (Math.max(...p) < 0.7 ? 0 : p.indexOf(Math.max(...p))) === y
})
console.log({
  train: train.length,
  test: test.length,
  correct: correct.length,
  changed: correct.filter(([, y]) => y).length,
  expectedChanges: test.filter(([, y]) => y).length,
})
writeFileSync(
  new URL('./policy.json', import.meta.url),
  JSON.stringify({ bias, weights }, (_, v) => (typeof v === 'number' ? +v.toFixed(6) : v)) + '\n',
)
