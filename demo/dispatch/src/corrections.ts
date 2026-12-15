import type { Incident } from './stream.ts'

export const actions = ['move', 'split', 'link', 'duplicate', 'merge', 'close', 'reopen'] as const
export type Action = (typeof actions)[number]
export type Scope = 'once' | 'incident' | 'scenario'
export type Correction = {
  after: string
  id: string
  from: string
  kind: Action
  target?: string
  reason: string
  scope: Scope
  // Signed online gradient in the feature space of this example.
  delta?: number[]
  profile?: string
}

export function needsTarget(kind: Action) {
  return kind === 'move' || kind === 'duplicate' || kind === 'merge' || kind === 'link'
}

// Replay each correction where it happened. Moving one row never drags its earlier
// siblings along. When a root moves, promote the oldest remaining member.
export function applyCorrection(
  edit: Correction,
  groups: Map<string, Incident>,
  owners: Map<string, string>,
  corrected: Map<string, Correction>,
  order: Map<string, number>,
) {
  const source = groups.get(owners.get(edit.id)!)!
  const dest = edit.target ? groups.get(owners.get(edit.target)!) : undefined
  if (edit.kind === 'close' || edit.kind === 'reopen') {
    source.closed = edit.kind === 'close'
    return
  }
  const moving = edit.kind === 'merge' ? source.reports : source.reports.filter((r) => r.id === edit.id)
  const rest = source.reports.filter((r) => !moving.includes(r))
  const old = source.root.id
  const group: Incident =
    dest && edit.kind !== 'link'
      ? dest
      : { root: moving[0], reports: [], closed: false, related: dest?.root.id }
  groups.delete(old)
  if (rest.length) {
    source.root = rest[0]
    source.reports = rest
    groups.set(source.root.id, source)
    for (const r of rest) owners.set(r.id, source.root.id)
  }
  group.reports.push(...moving)
  group.reports.sort((a, b) => order.get(a.id)! - order.get(b.id)!)
  groups.set(group.root.id, group)
  for (const r of moving) {
    owners.set(r.id, group.root.id)
    corrected.set(r.id, edit)
  }
  const replacement = rest.length ? source.root.id : group.root.id
  for (const g of groups.values()) {
    if (g.related === old) g.related = g.root.id === replacement ? undefined : replacement
    if (g.candidate === old) g.candidate = g.root.id === replacement ? undefined : replacement
  }
}
