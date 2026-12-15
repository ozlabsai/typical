import model from '../policy.json' with { type: 'json' }
import { features, softmax, topics, words } from './policyFeatures.ts'
import type { Correction } from './corrections.ts'
import type { Report, Settings, Incident } from './stream.ts'

const outcomes = ['join', 'split', 'link', 'review'] as const
export type Outcome = (typeof outcomes)[number]
export type Advice = {
  anchor: string
  baseline: Outcome
  policy: Outcome
  policyScore?: number
  probabilities: number[]
  outcome: Outcome
  score: number
  examples: string[]
}
const weights: Record<string, number[]> = model.weights

// This head takes the instruction and evidence together. Its labels are
// preserve the frozen prediction, separate but related, or request review.
function classify(text: string, report: Report, context: string) {
  const logits = [...model.bias]
  for (const key of features(text, report.text, report.scores![1].label, context)) {
    weights[key]?.forEach((w, i) => (logits[i] += w))
  }
  const p = softmax(logits)
  const score = Math.max(...p)
  return { index: score < 0.7 ? 0 : p.indexOf(score), score: score < 0.7 ? undefined : score }
}

// Cosine kernel on sparse topical, lexical and model features. Sharing a
// location or kind alone is never sufficient evidence for a learned change.
function vector(r: Report) {
  const v = new Map<string, number>()
  v.set('kind/' + r.kind, 1)
  if (r.scores) v.set('change/' + r.scores[1].label, 2)
  for (const topic of topics(r.text)) v.set('topic/' + topic, 2)
  for (const w of words(r.text).filter((w) => w.length > 2)) v.set('word/' + w, 1)
  return v
}
function similarity(a: Report, b: Report) {
  const x = vector(a),
    y = vector(b)
  const norm = (v: Map<string, number>) => Math.sqrt([...v.values()].reduce((n, t) => n + t * t, 0))
  const dot = [...x].reduce((n, [key, t]) => n + t * (y.get(key) ?? 0), 0)
  return Math.min(1, dot / (norm(x) * norm(y)))
}

export type Context = {
  reports: Report[]
  corrections: Correction[]
  owners: Map<string, string>
  groups: Map<string, Incident>
}
export function advise(r: Report, settings: Settings, ctx: Context): Advice | undefined {
  const { reports, corrections, owners, groups } = ctx
  const first = r.prior?.[0]
  if (!first || !r.scores || r.attach || r.separate) return
  const [same, , scope] = r.scores
  const baseline =
    same.label === 'Uncertain'
      ? 'review'
      : same.label === 'Same incident'
        ? 'join'
        : scope.label === 'Same scenario'
          ? 'link'
          : 'split'
  const prior = reports.find((p) => p.id === first)
  const prediction = settings.instruction && classify(settings.instruction, r, prior?.text ?? '')
  const policy =
    prediction && prediction.index === 1 ? 'link' : prediction && prediction.index === 2 ? 'review' : baseline
  let anchor = first
  const logits = outcomes.map((o) => (o === policy ? 1 : 0))
  const examples: string[] = []
  // The most recent teaching for a report supersedes its older examples.
  const used = new Set<string>()
  const votes = new Map<string, number>()
  if (settings.adapt && policy !== 'review')
    for (const edit of corrections.slice().reverse()) {
      if (edit.id === r.id || used.has(edit.id) || ['close', 'reopen'].includes(edit.kind)) continue
      used.add(edit.id)
      if (!edit.delta || edit.profile !== settings.instruction) continue
      const example = reports.find((p) => p.id === edit.id)
      if (!example || example.scenario !== r.scenario) continue
      const old = owners.get(edit.from)
      const target = edit.target && owners.get(edit.target)
      if (edit.scope === 'incident' && owners.get(first) !== old && owners.get(first) !== target) continue
      const sim = similarity(r, example)
      if (sim < 0.38) continue
      const destination = target && groups.get(target)
      if (
        edit.target &&
        (!destination || destination.closed || destination.candidate || destination.root.site !== r.site)
      )
        continue
      if (target) votes.set(target, (votes.get(target) ?? 0) + sim)
      examples.push(edit.id)
      edit.delta.forEach((d, i) => (logits[i] += sim * d))
    }
  const probs = softmax(logits)
  const score = Math.max(...probs)
  const outcome = outcomes[probs.indexOf(score)]
  if (outcome === 'join' || outcome === 'link')
    anchor = [...votes].sort((a, b) => b[1] - a[1])[0]?.[0] ?? first
  return {
    anchor,
    baseline,
    policy,
    outcome,
    score,
    probabilities: probs,
    examples,
    policyScore: prediction ? prediction.score : undefined,
  }
}

// One multiclass log-loss gradient step. Store the dual coefficients on the
// edit itself. Removing it exactly removes its contribution, without training
// or mutating the History checkpoint. No scores are written back to past rows.
export function gradient(action: Correction['kind'], prior?: Advice) {
  const label = action === 'split' ? 'split' : action === 'link' ? 'link' : 'join'
  const initial = prior?.outcome ?? 'split'
  const p = prior?.probabilities ?? softmax(outcomes.map((o) => Number(o === initial)))
  return p.map((value, i) => 4 * (Number(outcomes[i] === label) - value))
}
