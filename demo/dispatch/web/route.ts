import data from './replay.json' with { type: 'json' }
import model from '../router.json' with { type: 'json' }
import type { Report, Routing } from '../src/stream'
const { centers, terms } = data

// Browser equivalent of emergency_routing.recommend for Signal's adaptive logistic head.
const weights: Record<string, number> = model.weights
function signals(r: Report) {
  const text = r.text.toLowerCase()
  const tags = Object.keys(terms).filter((k) => terms[k as keyof typeof terms].some((t) => text.includes(t)))
  if (r.urgent) tags.push('priority')
  return tags
}

export function route({
  report,
  history,
  previous,
  threshold = model.threshold,
}: {
  report: Report
  history: Report[]
  previous: string[] | null
  threshold?: number
}): Routing {
  const north = report.lat >= 32.073
  const quadrant = (north ? 'n' : 's') + (report.lng >= 34.78 ? 'e' : 'w')
  const now = signals(report)
  const past = new Set(history.slice(-6).flatMap((r) => [...signals(r), r.kind]))
  const fields = ['source=' + report.source, 'kind=' + report.kind, ...now.map((t) => 'text=' + t)]
  if (history.length) fields.push('update', ...Array.from(past, (t) => 'history=' + t))
  const choices = Object.entries(centers)
    .flatMap(([id, data]) => {
      const [name, he, level, topics] = data as [string, string, string, string[]]
      if (level !== 'service' && ![quadrant, north ? 'north' : 'south', 'city'].includes(id)) return []
      const prior = !!previous?.includes(id)
      const features = [id, 'level=' + level, ...fields.flatMap((f) => [id + '/' + f, level + '/' + f])]
      if (topics.includes(report.kind)) features.push('profile/kind')
      if (topics.some((t) => now.includes(t))) features.push('profile/text')
      if (topics.some((t) => past.has(t))) features.push('profile/history')
      if (history.length && previous) {
        features.push('selection/known')
        if (prior) features.push('selection/previous', level + '/previous')
      }
      const z = model.intercept + features.sort().reduce((sum, key) => sum + (weights[key] ?? 0), 0)
      const p = 1 / (1 + Math.exp(-z))
      return [{ id, name, he, level, p, proposed: p >= threshold, prior }]
    })
    .sort((a, b) => b.p - a.p)
  const review =
    now.includes('unclear') ||
    !choices.some((c) => c.proposed) ||
    choices.some((c) => Math.abs(c.p - threshold) <= model.margin)
  return {
    view: model.view,
    threshold,
    review,
    history: Math.min(6, history.length),
    usedPrevious: previous !== null,
    centers: choices,
  }
}
