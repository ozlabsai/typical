import { actions, needsTarget } from './src/corrections.ts'
import { advise, gradient } from './src/learning.ts'
import { aggregate, sourceName, intervals, extent, mapPoint } from './src/stream.ts'
import { arrivals, sites } from './emergencies.mjs'
import router from './router.json' with { type: 'json' }
export { sites }

const defaults = {
  instruction: '',
  adapt: true,
  merge: 0,
  scenario: 0,
  conflict: 0,
  recipient: Math.round(router.threshold * 100),
  version: 1,
}

function nextSettings(current, input) {
  if (input?.version !== current.version) throw Error('Policy changed')
  const { merge, scenario, conflict, recipient, instruction, adapt } = input
  if (typeof instruction !== 'string' || instruction.length > 240 || typeof adapt !== 'boolean')
    throw Error('Invalid policy')
  if (![merge, scenario, conflict, recipient].every((n) => Number.isInteger(n) && n >= 0 && n <= 100))
    throw Error('Invalid policy')
  return {
    merge,
    scenario,
    conflict,
    recipient,
    instruction: instruction.trim(),
    adapt,
    version: current.version + 1,
  }
}

const kinds = ['fire', 'building', 'water', 'power', 'bus', 'other']

function manual(input, reports) {
  const { id, site, lat, lng, source, kind, title, text, attach, urgent, scenario, separate = false } = input
  if (
    typeof id !== 'string' ||
    !/^[a-f0-9]{8}$/.test(id) ||
    (scenario !== undefined &&
      (typeof scenario !== 'string' ||
        !scenario.trim() ||
        scenario.trim() !== scenario ||
        scenario.length > 50)) ||
    typeof separate !== 'boolean' ||
    (separate && attach !== undefined) ||
    typeof title !== 'string' ||
    !title.trim() ||
    title.length > 80 ||
    typeof text !== 'string' ||
    !text.trim() ||
    !text.isWellFormed() ||
    text.length > 800 ||
    !Number.isFinite(lat) ||
    lat < extent.south ||
    lat > extent.north ||
    !Number.isFinite(lng) ||
    lng < extent.west ||
    lng > extent.east ||
    !kinds.includes(kind) ||
    !Object.keys(sourceName).includes(source) ||
    typeof urgent !== 'boolean'
  )
    throw Error('Invalid report')
  const expected = sites.find((r) => r.site === site) ?? mapPoint(lat, lng)
  if (expected.site !== site || expected.lat !== lat || expected.lng !== lng) throw Error('Invalid location')
  if (
    attach !== undefined &&
    !reports.some((r) => r.id === attach && r.site === site && r.scenario === scenario)
  )
    throw Error('Unknown incident')
  return {
    id,
    site,
    lat,
    lng,
    source,
    kind,
    title,
    text,
    attach,
    urgent,
    scenario,
    separate,
    manual: true,
    minute: reports.at(-1)?.minute ?? 0,
  }
}

export class Desk {
  constructor(predict, route) {
    this.predict = predict
    this.route = route
    this.reset(0)
  }

  reset(epoch) {
    this.state = {
      reports: [],
      corrections: [],
      defaults,
      settings: defaults,
      reviewed: {},
      acked: [],
      speed: 'auto',
      running: false,
      done: false,
      epoch,
      position: 0,
    }
  }

  get pace() {
    const { speed, position } = this.state
    if (speed !== 'auto') return speed
    return position < 4 ? 'slow' : position < 5 ? 'normal' : 'fast'
  }

  get delay() {
    // Same-minute reports land in bursts. Hold a new connection long enough to read it.
    if (this.pace === 'fast' && this.state.position > 0) {
      const previous = arrivals[this.state.position - 1]
      if (previous.reference) return 5200
      if (previous.minute === arrivals[this.state.position]?.minute) return 1100
    }
    return intervals[this.pace] * 1000
  }

  async ingest(input) {
    const { reports, reviewed, acked, settings, corrections } = this.state
    if (input && reports.some((r) => r.id === input.id)) throw Error('Duplicate report')
    const r = input ? manual(input, reports) : arrivals[this.state.position]
    if (!r) return
    const { incidents, owners, groups, corrected } = this.inspect()
    const candidates = incidents
      .filter((g) =>
        r.attach
          ? g.root.id === owners.get(r.attach)
          : g.root.scenario === r.scenario && g.root.site === r.site && !g.candidate && !g.closed,
      )
      .slice(0, 3)
      .map((g) => g.reports.filter((p) => corrected.get(p.id)?.kind !== 'duplicate').slice(-6))
      .filter((rows) => rows.length)
    let decision = candidates.length ? await this.predict({ report: r, candidates }) : {}
    // A replay only knows scores for its recorded anchor. A corrected timeline
    // must never silently attach new reports to an ineligible incident.
    if (
      decision.recorded &&
      decision.prior?.length &&
      !candidates.some((rows) => rows.some((p) => owners.get(p.id) === owners.get(decision.prior[0])))
    )
      decision = { recorded: true, missingAnchor: true }
    if (decision.overflow && input) throw Error('Report too long')
    const incoming = { ...r, ...decision, settings }
    incoming.advice = advise(incoming, settings, { reports, corrections, owners, groups })
    // Use the same incident ownership as the timeline, including explicit attachments.
    const assigned = aggregate([...reports, incoming], reviewed, acked, corrections)
    const prior = assigned.groups
      .get(assigned.owners.get(r.id))
      .reports.slice(0, -1)
      .filter((p) => corrected.get(p.id)?.kind !== 'duplicate')
    const previous = prior.findLast((row) => row.recipients !== undefined)?.recipients ?? null
    const routing = await this.route({
      report: r,
      history: prior.slice(-6),
      previous,
      threshold: settings.recipient / 100,
    })
    reports.push({ ...incoming, routing })
    if (!input) this.state.position++
    if (this.state.position === arrivals.length) {
      this.state.done = true
      this.state.running = false
    }
  }

  inspect() {
    const { reports, reviewed, acked, corrections } = this.state
    return aggregate(reports, reviewed, acked, corrections)
  }

  correct(msg) {
    const { reports, corrections, settings } = this.state
    if (msg.revision !== corrections.length) throw Error('Corrections changed')
    if (msg.action === 'undo') {
      if (!corrections.length) throw Error('Nothing to undo')
      corrections.pop()
      return
    }
    const { id, target, kind, scope = 'once', reason = '' } = msg
    const row = reports.find((r) => r.id === id)
    if (
      !row ||
      !actions.includes(kind) ||
      !['once', 'incident', 'scenario'].includes(scope) ||
      typeof reason !== 'string' ||
      reason.length > 240 ||
      (scope !== 'once' && ['close', 'reopen', 'merge'].includes(kind))
    )
      throw Error('Invalid correction')
    const { groups, owners } = this.inspect()
    const source = groups.get(owners.get(id))
    const destination = groups.get(target)
    if (needsTarget(kind)) {
      if (
        !destination ||
        destination === source ||
        destination.candidate ||
        destination.root.scenario !== row.scenario
      )
        throw Error('Invalid target')
    } else if (target !== undefined) throw Error('Unexpected target')
    if (kind === 'split' && source.reports.length === 1 && !source.related && !source.candidate)
      throw Error('Already separate')
    if ((kind === 'close' && source.closed) || (kind === 'reopen' && !source.closed))
      throw Error('Status changed')
    const edit = {
      after: reports.findLast((r) => r.scenario === row.scenario).id,
      id,
      kind,
      target,
      scope,
      reason: reason.trim(),
      from: source.reports.find((r) => r.id !== id)?.id ?? row.advice?.anchor ?? row.prior?.[0] ?? id,
      profile: settings.instruction,
      delta: scope === 'once' ? undefined : gradient(kind, row.advice),
    }
    // Validate the resulting graph before publishing a change to any client.
    aggregate(reports, this.state.reviewed, this.state.acked, [...corrections, edit])
    corrections.push(edit)
  }

  async command(msg) {
    const s = this.state
    if (msg.epoch !== s.epoch) throw Error('Shift changed')
    if (msg.action === 'restart') {
      this.reset(s.epoch + 1)
    } else if (msg.action === 'step' && !s.running && !s.done && msg.position === s.position) {
      await this.ingest()
    } else if (msg.action === 'correct' || msg.action === 'undo') {
      this.correct(msg)
    } else if (msg.action === 'policy') {
      s.settings = nextSettings(s.settings, msg.settings)
    } else if (msg.action === 'recipients') {
      const report = s.reports.find((r) => r.id === msg.id)
      const ids = msg.recipients
      if (
        !report ||
        !Array.isArray(ids) ||
        new Set(ids).size !== ids.length ||
        !ids.every((id) => report.routing.centers.some((center) => center.id === id))
      )
        throw Error('Invalid recipients')
      s.reports = s.reports.map((r) => (r === report ? { ...r, recipients: [...ids] } : r))
    } else if (msg.action === 'report' && msg.report) {
      if (msg.create && (!msg.report.scenario || s.reports.some((r) => r.scenario === msg.report.scenario)))
        throw Error('Scenario already exists')
      if (!msg.create && msg.report.scenario && !s.reports.some((r) => r.scenario === msg.report.scenario))
        throw Error('Unknown scenario')
      await this.ingest(msg.report)
    } else if (msg.action === 'running' && !s.done && typeof msg.value === 'boolean') s.running = msg.value
    else if (
      msg.action === 'speed' &&
      typeof msg.value === 'string' &&
      (msg.value === 'auto' || Object.hasOwn(intervals, msg.value))
    )
      s.speed = msg.value
    else {
      const { alerts, groups } = this.inspect()
      if (msg.action === 'ack' && alerts.some((a) => a.report.id === msg.id)) s.acked.push(msg.id)
      else if (msg.action === 'review' && typeof msg.merge === 'boolean' && groups.get(msg.id)?.candidate) {
        const next = { ...s.reviewed, [msg.id]: msg.merge }
        aggregate(s.reports, next, s.acked, s.corrections)
        s.reviewed = next
      } else throw Error('Invalid command')
    }
  }
}
