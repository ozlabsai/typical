import { applyCorrection, type Correction } from './corrections.ts'
import type { Advice } from './learning.ts'
export type Site = { site: string; lat: number; lng: number }

// Geographic extent of the local Web Mercator basemap.
export const extent = { south: 32.025, north: 32.12, west: 34.722, east: 34.84 }
export function mapPoint(latitude: number, longitude: number): Site {
  const lat = Number(latitude.toFixed(5))
  const lng = Number(longitude.toFixed(5))
  return { site: 'Map point ' + lat + ' · ' + lng, lat, lng }
}
export type Score = { label: string; p: number; distribution?: Record<string, number> }
export type Routing = {
  view: string
  threshold: number
  review: boolean
  history: number
  usedPrevious: boolean
  centers: {
    id: string
    name: string
    he: string
    level: string
    p: number
    proposed: boolean
    prior: boolean
  }[]
}
// Minimum scores in whole percentage points. A report retains its arrival settings.
export type Thresholds = { merge: number; scenario: number; conflict: number; recipient: number }
export type Settings = Thresholds & { version: number; instruction: string; adapt: boolean }
export type Report = Site & {
  advice?: Advice
  settings?: Settings
  id: string
  minute: number
  source: string
  title: string
  titleHe?: string
  text: string
  kind: string
  reference?: string
  prior?: string[]
  scores?: Score[]
  overflow?: boolean
  recorded?: boolean
  missingAnchor?: boolean
  inferenceMs?: number
  comparisons?: (Score & { prior: string[] })[]
  scenario?: string
  separate?: boolean
  attach?: string
  urgent?: boolean
  routing?: Routing
  recipients?: string[]
  manual?: boolean
}
export type Story = { root: Report; reports: Report[]; closed: boolean }
export type Incident = {
  root: Report
  reports: Report[]
  related?: string
  candidate?: string
  closed: boolean
}
export type Alert = { report: Report; incident: string; reason: string }

export const intervals = { slow: 12, normal: 7, fast: 4 } as const
export const time = (minute: number) => new Date((17 * 60 + 19 + minute) * 60000).toISOString().slice(11, 16)
export const sourceName: Record<string, string> = {
  internal: 'Internal',
  operational: 'Operational',
  telegram: 'Telegram',
}

export function policy(r: Report, reviewed?: boolean, settings = r.settings) {
  const [continuity, change, scope] = r.scores ?? []
  const advice = r.advice
  const match = advice ? advice.outcome === 'join' : continuity?.label === 'Same incident'
  const confidence = advice?.examples.length ? advice.score : (continuity?.p ?? 0)
  const needsReview = advice ? advice.outcome === 'review' : continuity?.label === 'Uncertain'
  const suggestedLink = advice ? advice.outcome === 'link' : scope?.label === 'Same scenario'
  const belowMinimum = match && confidence < (settings?.merge ?? 0) / 100
  const pending = !r.attach && !r.separate && reviewed == null && (belowMinimum || needsReview)
  const merge = !r.separate && (reviewed ?? (match && !belowMinimum))
  const scenarioBelow = suggestedLink && (scope?.p ?? 0) < (settings?.scenario ?? 0) / 100
  const conflictBelow = change?.label === 'Conflict' && change.p < (settings?.conflict ?? 0) / 100
  const related = !pending && !r.attach && !merge && suggestedLink && !scenarioBelow
  const close = merge && change?.label === 'Resolution'
  const reason = pending
    ? belowMinimum
      ? 'Below grouping threshold'
      : advice?.policy === 'review' && advice.baseline !== 'review'
        ? 'Policy review'
        : 'Uncertain match'
    : change?.label === 'Conflict' && !conflictBelow
      ? 'Conflicting reports'
      : r.urgent
        ? 'Priority incident'
        : undefined
  return {
    pending,
    merge,
    related,
    close,
    reason,
    conflictBelow,
    scenarioBelow: scenarioBelow && !pending && !merge && !r.attach && !r.separate && reviewed == null,
  }
}

export function aggregate(
  reports: Report[],
  reviewed: Record<string, boolean>,
  acknowledged: string[],
  corrections: Correction[] = [],
) {
  const seen = new Map<string, Report>()
  const order = new Map<string, number>()
  const links: { report: Report; prior: Report }[] = []
  const groups = new Map<string, Incident>()
  const owners = new Map<string, string>()
  const corrected = new Map<string, Correction>()
  const edits = new Map<string, Correction[]>()
  for (const edit of corrections) {
    if (!edits.has(edit.after)) edits.set(edit.after, [])
    edits.get(edit.after)!.push(edit)
  }
  for (const r of reports) {
    const reference = r.reference && seen.get(r.reference)
    if (reference && reference.scenario === r.scenario) links.unshift({ report: r, prior: reference })
    seen.set(r.id, r)
    order.set(r.id, order.size)
    const { pending, merge, related, close } = policy(r, reviewed[r.id])
    const anchor = r.advice?.anchor ?? r.prior?.[0]
    const candidate = anchor && owners.get(anchor)
    const id = r.attach ? owners.get(r.attach)! : merge && candidate ? candidate : r.id
    let group = groups.get(id)
    if (!group) {
      group = { root: r, reports: [], closed: false }
      if (pending) group.candidate = candidate
      else if (related) group.related = candidate
      groups.set(id, group)
    }
    group.reports.push(r)
    owners.set(r.id, id)
    if (close) group.closed = true
    for (const edit of edits.get(r.id) ?? []) applyCorrection(edit, groups, owners, corrected, order)
  }

  // A correction can point to a later incident. Resolve cards after ownership
  // is final so arrival order and the title of the chosen destination survive.
  const storyOf = new Map<string, string>()
  const threads = new Map<string, Story>()
  const alerts: Alert[] = []
  function card(id: string) {
    const path = new Set<string>()
    while (true) {
      const g = groups.get(id)!
      const keep = !corrected.has(id) && (g.root.separate || reviewed[id] === false)
      if (!g.related || keep) return id
      if (path.has(id)) throw Error('Circular incident link')
      path.add(id)
      id = g.related
    }
  }
  for (const r of reports) {
    const id = owners.get(r.id)!
    const root = card(id)
    storyOf.set(r.id, root)
    if (!threads.has(root)) threads.set(root, { root: groups.get(root)!.root, reports: [], closed: true })
    const thread = threads.get(root)!
    thread.reports.push(r)
    if (!groups.get(id)!.closed) thread.closed = false
    const { reason } = policy(r, corrected.has(r.id) ? false : reviewed[r.id])
    if (reason && !acknowledged.includes(r.id)) alerts.unshift({ report: r, incident: id, reason })
  }
  const incidents = [...new Set([...owners.values()].reverse())].map((id) => groups.get(id)!)
  const stories = [...new Set([...storyOf.values()].reverse())].map((id) => threads.get(id)!)
  return { groups, incidents, owners, alerts, stories, storyOf, links, corrected }
}
