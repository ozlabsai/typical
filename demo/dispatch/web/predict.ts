import { time, type Report } from '../src/stream.ts'
import type { Manifest, loadTypical } from './typical'

const line = (r: Report) =>
  [
    r.source,
    '2035-04-01T' + time(r.minute) + ':00',
    r.site,
    r.text.replace(/[\r\n\u2028\u2029]+/g, ' '),
  ].join(' | ')
const ids = (prior: Report[]) => prior.map((r) => r.id)
const rank: Record<string, number> = { 'Same incident': 2, Uncertain: 1, Separate: 0 }

export function predictor(runtime: Awaited<ReturnType<typeof loadTypical>>, manifest: Manifest) {
  async function decide(state: string, index: number) {
    const probs = await runtime.choice(state, index)
    const labels = [...manifest.questions[index].labels, 'Abstain']
    const p = Math.max(...probs)
    const best = labels[probs.indexOf(p)]
    const distribution = Object.fromEntries(labels.map((label, i) => [label, probs[i]]))
    return { label: best === 'Abstain' ? 'Uncertain' : best, p, distribution }
  }
  return async ({ report, candidates }: { report: Report; candidates: Report[][] }) => {
    const start = performance.now()
    const choices = []
    for (const rows of candidates) {
      for (let i = 0; i < rows.length; i++) {
        const prior = rows.slice(i)
        const state = 'הקשר:\n' + prior.map(line).join('\n') + '\n\nדיווח חדש:\n' + line(report)
        if (runtime.encode(state).length > 1024) continue
        const score = await decide(state, 0)
        const priority = rank[score.label]
        choices.push({ state, prior: ids(prior), score, priority, tie: priority ? score.p : -score.p })
        break
      }
    }
    if (!choices.length) return { overflow: true }
    choices.sort((a, b) => b.priority - a.priority || b.tie - a.tie)
    const { state, prior, score } = choices[0]
    const scores = [score, await decide(state, 1), await decide(state, 2)]
    return {
      scores,
      prior,
      inferenceMs: Math.round(performance.now() - start),
      comparisons: choices.map(({ prior, score }) => ({ prior, label: score.label, p: score.p })),
    }
  }
}
