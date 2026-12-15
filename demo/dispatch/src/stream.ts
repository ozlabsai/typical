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
export type Settings = Thresholds & { version: number }
export type Report = Site & {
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
  const match = continuity?.label === 'Same incident'
  const belowMinimum = match && continuity.p < (settings?.merge ?? 0) / 100
  const pending =
    !r.attach && !r.separate && reviewed == null && (belowMinimum || continuity?.label === 'Uncertain')
  const merge = !r.separate && (reviewed ?? (match && !belowMinimum))
  const scenarioBelow = scope?.label === 'Same scenario' && scope.p < (settings?.scenario ?? 0) / 100
  const conflictBelow = change?.label === 'Conflict' && change.p < (settings?.conflict ?? 0) / 100
  const related = !pending && !r.attach && !merge && scope?.label === 'Same scenario' && !scenarioBelow
  const close = merge && change?.label === 'Resolution'
  const reason = pending
    ? belowMinimum
      ? 'Below grouping threshold'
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

export function aggregate(reports: Report[], reviewed: Record<string, boolean>, acknowledged: string[]) {
  const seen = new Map<string, Report>()
  const links: { report: Report; prior: Report }[] = []
  const groups = new Map<string, Incident>()
  const alerts: Alert[] = []
  const owners = new Map<string, string>()
  const storyOf = new Map<string, string>()
  const threads = new Map<string, Story>()
  for (const r of reports) {
    const reference = r.reference && seen.get(r.reference)
    if (reference && reference.scenario === r.scenario) links.unshift({ report: r, prior: reference })
    seen.set(r.id, r)
    const { pending, merge, related, close, reason } = policy(r, reviewed[r.id])
    const candidate = r.prior && owners.get(r.prior[0])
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
    // Links always point backwards. Group visually without changing which incident owns a report.
    const keptSeparate = group.root.separate || reviewed[id] === false
    const root = !keptSeparate && group.related ? storyOf.get(group.related)! : id
    storyOf.set(r.id, root)
    if (!threads.has(root)) threads.set(root, { root: r, reports: [], closed: true })
    threads.get(root)!.reports.push(r)
    if (close) group.closed = true
    if (reason && !acknowledged.includes(r.id)) alerts.unshift({ report: r, incident: id, reason })
  }
  // Manual reports can share the shift minute. Order by arrival, including ties.
  const incidents = [...new Set([...owners.values()].reverse())].map((id) => groups.get(id)!)
  for (const item of incidents) {
    if (!item.closed) threads.get(storyOf.get(item.root.id)!)!.closed = false
  }
  const stories = [...new Set([...storyOf.values()].reverse())].map((id) => threads.get(id)!)
  return { groups, incidents, owners, alerts, stories, storyOf, links }
}
