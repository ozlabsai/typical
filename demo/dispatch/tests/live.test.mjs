import assert from 'node:assert/strict'
import { test } from 'node:test'
import { arrivals } from '../emergencies.mjs'
import { Desk, sites } from '../desk.mjs'
import { aggregate, mapPoint, extent } from '../src/stream.ts'

const first = {
  id: 'aaaaaaaa',
  ...sites.find((s) => s.site === 'Habima Square'),
  kind: 'fire',
  urgent: true,
  scenario: 'תרגיל אש',
  source: 'internal',
  title: 'שריפה',
  text: 'פרצה שריפה באולם אורן',
}
const next = {
  ...first,
  id: 'bbbbbbbb',
  urgent: false,
  source: 'operational',
  text: 'הכבאים הגיעו לאולם אורן',
}
const submit = (report, create = false) => ({ action: 'report', epoch: 0, report, create })
const groups = ({ state: s }) => aggregate(s.reports, s.reviewed, s.acked)

async function fixture(label = 'Same incident') {
  const requests = []
  const routes = []
  const route = async (request) => {
    routes.push(request)
    return {
      centers: [
        { id: 'fire', proposed: true },
        { id: 'medical', proposed: false },
      ],
      history: request.history.length,
      usedPrevious: request.previous !== null,
    }
  }
  const predict = async ({ report, candidates }) => {
    assert.equal(report.scores, undefined)
    assert.equal(report.prior, undefined)
    requests.push({ report, candidates })
    return {
      prior: candidates[0].map((r) => r.id),
      scores: [label, 'Development', 'Same scenario'].map((label) => ({ label, p: 0.8 })),
    }
  }
  return { desk: new Desk(predict, route), requests, routes }
}

const save = (id, recipients) => ({ action: 'recipients', id, recipients, epoch: 0 })

test('routing starts advisory and uses only confirmed selections for later incident updates', async () => {
  const { desk, routes } = await fixture()
  assert.equal(routes.length, 0)
  await desk.ingest()
  const opening = desk.state.reports[0]
  assert.equal(opening.routing.history, 0)
  assert.equal(opening.recipients, undefined)
  assert.equal(routes[0].previous, null)
  const ids = ['medical']
  await desk.command(save(opening.id, ids))
  ids.push('fire')
  assert.deepEqual(desk.state.reports[0].recipients, ['medical'])
  assert.equal(opening.recipients, undefined)
  await desk.ingest()
  const update = desk.state.reports[1]
  assert.deepEqual(
    routes[1].history.map((r) => r.id),
    [opening.id],
  )
  assert.deepEqual(routes[1].previous, ['medical'])
  assert.equal(update.routing.usedPrevious, true)
  assert.equal(update.recipients, undefined)
  await desk.command(save(update.id, []))
  await desk.ingest()
  assert.deepEqual(routes[2].previous, [])
  assert.deepEqual(routes[1].previous, ['medical'])
  await desk.command({ action: 'restart', epoch: 0 })
  assert.deepEqual(desk.state.reports, [])
  await assert.rejects(desk.command(save(opening.id, [])), /Shift changed/)
})

test('routing rejects ineligible, duplicate or malformed selections and ignores supplied predictions', async () => {
  const { desk } = await fixture()
  await desk.command(submit({ ...first, recipients: ['fire'], routing: { centers: [] } }, true))
  const report = desk.state.reports.at(-1)
  assert.equal(report.routing.centers.length, 2)
  assert.equal(report.recipients, undefined)
  for (const list of [['unknown'], ['fire', 'fire'], ['fire', null], 'fire', null, undefined]) {
    await assert.rejects(desk.command(save(report.id, list)), /Invalid recipients/)
  }
  await assert.rejects(desk.command(save('unknown', [])), /Invalid recipients/)
  assert.equal(desk.state.reports.at(-1).recipients, undefined)
})

test('related or pending incidents start fresh while explicit attachments use the chosen history', async () => {
  for (const label of ['Separate', 'Uncertain']) {
    const { desk, routes } = await fixture(label)
    await desk.command(submit(first, true))
    await desk.command(save(first.id, ['fire']))
    await desk.command(submit(next))
    assert.equal(routes.at(-1).previous, null)
    assert.deepEqual(routes.at(-1).history, [])
    await desk.command(submit({ ...next, id: 'cccccccc', attach: first.id }))
    assert.deepEqual(routes.at(-1).previous, ['fire'])
    assert.deepEqual(
      routes.at(-1).history.map((r) => r.id),
      [first.id],
    )
  }
})

test('a named scenario starts clean, compares new reports and ignores injected scores', async () => {
  const { desk, requests } = await fixture()
  await desk.command(submit({ ...first, scores: [{}], prior: ['demo-0'] }, true))
  assert.equal(requests.length, 0)
  await desk.command(submit(next))
  assert.equal(requests.length, 1)
  assert.deepEqual(
    requests[0].candidates.map((rows) => rows.map((r) => r.id)),
    [[first.id]],
  )
  assert.equal(groups(desk).owners.get(next.id), first.id)
  await desk.command({ epoch: 0, action: 'ack', id: first.id })
  assert.ok(!groups(desk).alerts.some((a) => a.report.id === first.id))
  await assert.rejects(
    desk.command(submit({ ...next, id: 'cccccccc', attach: 'demo-0' })),
    /Unknown incident/,
  )
  await assert.rejects(desk.command(submit({ ...next, id: 'cccccccc' }, true)), /already exists/)
})

test('explicit grouping beats predictions, reviews and resets are shared', async () => {
  const { desk } = await fixture('Uncertain')
  await desk.command(submit(first, true))
  await desk.command(submit(next))
  assert.equal(groups(desk).groups.get(next.id).candidate, first.id)
  await desk.command({ epoch: 0, action: 'review', id: next.id, merge: true })
  assert.equal(groups(desk).owners.get(next.id), first.id)
  await desk.command(submit({ ...next, id: 'cccccccc', attach: first.id }))
  assert.equal(groups(desk).owners.get('cccccccc'), first.id)
  assert.ok(!groups(desk).alerts.some((a) => a.report.id === 'cccccccc'))
  await desk.command({ epoch: 0, action: 'restart' })
  assert.equal(desk.state.reports.length, 0)
  await assert.rejects(desk.command(submit(next)), /Shift changed/)
})

test('separate incidents stay linked and the newest three are compared even with equal times', async () => {
  const { desk, requests } = await fixture()
  await desk.command(submit(first, true))
  for (const id of ['bbbbbbbb', 'cccccccc', 'dddddddd', 'eeeeeeee']) {
    await desk.command(submit({ ...next, id, separate: true }))
  }
  assert.deepEqual(
    requests.at(-1).candidates.map((rows) => rows[0].id),
    ['dddddddd', 'cccccccc', 'bbbbbbbb'],
  )
  assert.equal(groups(desk).groups.get('eeeeeeee').related, 'dddddddd')
  await assert.rejects(desk.command(submit({ ...next, id: 'ffffffff', lat: -2 })), /Invalid report/)
})

test('empty shift, first report, then a live comparison, progressive playback and manual pace', async () => {
  const { desk, requests } = await fixture()
  const state = desk.state
  assert.equal(state.position, 0)
  assert.deepEqual(state.reports, [])
  assert.deepEqual(groups(desk).alerts, [])
  await desk.command({ action: 'step', epoch: 0, position: 0 })
  assert.deepEqual(
    state.reports.map((r) => r.title),
    ['Oren Hall fire'],
  )
  assert.equal(requests.length, 0)
  assert.equal(state.running, false)
  const step = { action: 'step', epoch: 0, position: 1 }
  await desk.command(step)
  assert.equal(requests[0].report.title, 'Firefighters arrived')
  assert.equal(requests[0].candidates[0][0].id, state.reports[0].id)
  assert.equal(state.running, false)
  await assert.rejects(desk.command(step))
  assert.equal(desk.delay, 12000)
  await desk.command({ action: 'running', value: true, epoch: 0 })
  await assert.rejects(desk.command({ ...step, position: 2 }))
  while (state.position < 4) await desk.ingest()
  assert.equal(desk.delay, 7000)
  while (state.position < 8) await desk.ingest()
  assert.equal(desk.delay, 1100)
  while (state.position < 10) await desk.ingest()
  assert.equal(desk.delay, 4000)
  while (state.position < 12) await desk.ingest()
  assert.equal(desk.delay, 5200)
  await desk.command({ action: 'speed', value: 'slow', epoch: 0 })
  assert.equal(desk.delay, 12000)
  while (!state.done) await desk.ingest()
  assert.equal(state.running, false)
  assert.equal(new Set(state.reports.map((r) => r.id)).size, arrivals.length)
  assert.ok(state.reports.every((r, i) => !i || r.minute >= state.reports[i - 1].minute))
  await desk.command({ action: 'restart', epoch: 0 })
  assert.equal(desk.state.speed, 'auto')
  assert.equal(desk.state.running, false)
  assert.equal(desk.state.position, 0)
})

test('all sites are mapped and a clicked point survives manual submission', async () => {
  const { desk } = await fixture()
  assert.equal(sites.length, 7)
  for (const { lat, lng } of sites) {
    assert.ok(lat > extent.south && lat < extent.north)
    assert.ok(lng > extent.west && lng < extent.east)
  }
  const pin = mapPoint(32.07123456, 34.78654321)
  assert.equal(pin.site, 'Map point 32.07123 · 34.78654')
  const report = { ...first, scenario: undefined, ...pin }
  await assert.rejects(desk.command(submit({ ...report, site: first.site })), /Invalid location/)
  await assert.rejects(desk.command(submit({ ...report, lat: 34, lng: 32 })), /Invalid report/)
  await desk.command(submit(report))
  assert.equal(desk.state.reports.at(-1).site, pin.site)
  assert.equal(desk.state.reports[0].minute, 0)
  assert.equal(desk.state.position, 0)
  await desk.command(submit({ ...report, id: next.id }))
  assert.equal(groups(desk).owners.get(next.id), first.id)
})

test('the emergency shift opens at one site and leaves each decision to the model', async () => {
  const { desk, requests } = await fixture('Separate')
  while (!desk.state.done) await desk.ingest()
  const reports = desk.state.reports
  assert.deepEqual(
    reports.slice(0, 4).map((r) => r.id),
    ['oren', 'crew', 'witness', 'count'],
  )
  assert.ok(reports.slice(0, 4).every((r) => r.site === 'Habima Square'))
  const wave = reports.filter((r) => r.minute === 6)
  assert.equal(new Set(wave.map((r) => r.site)).size, 3)
  assert.ok(wave.every((r) => r.urgent))
  const repeated = reports.find((r) => r.id === 'repeat')
  assert.equal(repeated.text, reports[0].text)
  assert.equal(repeated.source, 'telegram')
  assert.equal(new Set(reports.map((r) => r.site)).size, sites.length)
  assert.ok(reports.every((r) => r.title && r.titleHe && r.text && !r.attach && !r.separate))
  assert.equal(requests.length, reports.length - sites.length)
  assert.equal(groups(desk).incidents.length, reports.length)
})

test('rejects stale or invalid policy edits atomically', async () => {
  const { desk } = await fixture()
  const defaults = { ...desk.state.settings }
  const apply = (settings) => desk.command({ action: 'policy', epoch: 0, settings })
  for (const bad of [-1, 101, 1.5, NaN, null, '80', undefined]) {
    await assert.rejects(apply({ ...defaults, merge: 99, recipient: bad }), /Invalid policy/)
    assert.deepEqual(desk.state.settings, defaults)
  }
  await apply({ ...defaults, merge: 80 })
  await assert.rejects(apply(defaults), /Policy changed/)
  await desk.ingest()
  await desk.ingest()
  assert.equal(groups(desk).owners.get('crew'), 'oren')
  assert.equal(desk.state.settings.merge, 80)
})

test('manual grouping wins over thresholds and submitted settings are ignored', async () => {
  const { desk, routes } = await fixture()
  await desk.command({ action: 'policy', epoch: 0, settings: { ...desk.state.settings, merge: 99, recipient: 75 } })
  await desk.command(submit(first, true))
  await desk.command(submit({ ...next, attach: first.id, settings: { merge: 0 } }))
  assert.equal(groups(desk).owners.get(next.id), first.id)
  assert.equal(desk.state.reports.at(-1).settings.merge, 99)
  assert.equal(routes.at(-1).threshold, 0.75)
})

test('speed and policy can be set before playback without creating a report', async () => {
  const { desk, routes } = await fixture()
  await desk.command({ action: 'speed', epoch: 0, value: 'fast' })
  await desk.command({ action: 'policy', epoch: 0, settings: { ...desk.state.settings, recipient: 75 } })
  assert.equal(desk.delay, 4000)
  assert.equal(desk.state.reports.length, 0)
  assert.equal(routes.length, 0)
  await desk.command({ action: 'running', epoch: 0, value: true })
  await desk.ingest()
  assert.equal(desk.state.reports.length, 1)
  assert.equal(desk.state.reports[0].id, 'oren')
  assert.equal(routes[0].threshold, 0.75)
  await desk.command({ action: 'restart', epoch: 0 })
  assert.equal(desk.state.reports.length, 0)
  assert.equal(groups(desk).alerts.length, 0)
  assert.equal(desk.state.position, 0)
})
