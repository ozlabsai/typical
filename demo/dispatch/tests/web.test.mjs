import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Desk } from '../desk.mjs'
import { aggregate } from '../src/stream.ts'
import { arrivals } from '../emergencies.mjs'
import { route } from '../web/route.ts'
import { predictor } from '../web/predict.ts'
import data from '../web/replay.json' with { type: 'json' }
import access from '../access.mjs'

test('all recorded decisions still point to a real candidate in the current shift', async () => {
  const desk = await Desk.create(({ report, candidates }) => {
    const decision = data.replay[report.id]
    const keys = (rows) => rows.map((r) => r.id).join(',')
    assert.deepEqual(decision.comparisons.map((c) => c.prior.join(',')).sort(), candidates.map(keys).sort())
    return decision
  }, route)
  while (!desk.state.done) await desk.ingest()
  assert.equal(desk.state.reports.length, arrivals.length)
  for (const r of desk.state.reports) {
    assert.deepEqual(r.scores, data.replay[r.id].scores)
    assert.equal(r.routing.centers.length, 8)
  }
})

test('adaptive browser routing keeps explicit operator selections', () => {
  const routing = route({ report: arrivals[1], history: [arrivals[0]], previous: ['medical'] })
  assert.deepEqual(
    routing.centers.filter((c) => c.prior).map((c) => c.id),
    ['medical'],
  )
  assert.equal(routing.usedPrevious, true)
  assert.equal(routing.history, 1)
})

test('a match outranks a confident separation, followups run only on its history', async () => {
  const calls = []
  const runtime = {
    encode: (state) => state,
    choice: async (state, index) => {
      calls.push({ state, index })
      return state.includes(arrivals[0].text) ? [0.7, 0.2, 0.1] : [0.01, 0.99, 0]
    },
  }
  const questions = Array(3).fill({ labels: ['Same incident', 'Separate'] })
  const predict = predictor(runtime, { questions })
  const result = await predict({ report: arrivals[1], candidates: [[arrivals[2]], [arrivals[0]]] })
  assert.deepEqual(result.prior, [arrivals[0].id])
  assert.deepEqual(
    calls.map((c) => c.index),
    [0, 0, 1, 2],
  )
  assert.match(calls[1].state, /2035-04-01T17:22:00/)
  assert.ok(calls.slice(1).every((c) => c.state === calls[1].state))
  assert.deepEqual(
    await predict({ report: { ...arrivals[1], text: 'x'.repeat(1100) }, candidates: [[arrivals[0]]] }),
    { overflow: true },
  )
})

test('private assets require a valid signed session', async () => {
  const env = { DEMO_PASSWORD: 'test', ASSETS: { fetch: () => new Response('private') } }
  const origin = 'https://signal.ozlabs.ai'
  const model = (cookie = '') =>
    access.fetch(new Request(origin + '/model/manifest.json', { headers: { cookie } }), env)
  const login = (password) =>
    access.fetch(
      new Request(origin, {
        method: 'POST',
        headers: { origin },
        body: new URLSearchParams({ password }),
      }),
      env,
    )
  assert.equal((await model()).status, 401)
  assert.equal((await login('invalid')).status, 401)
  const response = await login('test')
  assert.equal(response.status, 303)
  const cookie = response.headers.get('set-cookie').split(';')[0]
  assert.equal(await (await model(cookie)).text(), 'private')
  assert.equal((await model(cookie + 'x')).status, 401)
  env.DEMO_PASSWORD = ''
  assert.equal((await model(cookie)).status, 503)
})

test('desk references appear only when the evidence arrives and never merge sites', async () => {
  const desk = await Desk.create(({ report }) => data.replay[report.id], route)
  const inspect = () => aggregate(desk.state.reports, {}, [])
  while (!desk.state.done) {
    const previous = inspect().links.length
    await desk.ingest()
    const last = desk.state.reports.at(-1)
    const { links, owners, storyOf } = inspect()
    assert.equal(links.length, previous + Number(Boolean(last.reference)))
    if (!last.reference) continue
    const { report, prior } = links[0]
    assert.equal(report.id, last.id)
    assert.equal(prior.id, last.reference)
    assert.notEqual(prior.site, last.site)
    assert.notEqual(owners.get(prior.id), owners.get(last.id))
    assert.notEqual(storyOf.get(prior.id), storyOf.get(last.id))
  }
  assert.equal(inspect().links.length, 7)
  await desk.command({ action: 'restart', epoch: 0 })
  assert.equal(inspect().links.length, 0)
})

test('editing policy while running affects only new decisions and respects review and reset', async () => {
  const desk = await Desk.create(({ report }) => data.replay[report.id], route)
  const inspect = () => aggregate(desk.state.reports, desk.state.reviewed, desk.state.acked)
  const apply = (changes) => desk.command({
    action: 'policy', epoch: 0, settings: { ...desk.state.settings, ...changes },
  })
  const original = { ...desk.state.settings }
  await desk.command({ action: 'running', epoch: 0, value: true })
  await apply({ merge: 99, scenario: 90, conflict: 85, recipient: 100 })
  assert.equal(desk.state.running, true)
  await desk.ingest()
  const [fire, crew] = desk.state.reports
  assert.deepEqual(fire.settings, original)
  assert.equal(crew.settings.version, 2)
  assert.equal(crew.routing.threshold, 1)
  assert.equal(crew.routing.review, true)
  assert.ok(!crew.routing.centers.some((c) => c.proposed))
  assert.equal(inspect().groups.get('crew').candidate, 'oren')
  assert.equal(inspect().alerts[0].reason, 'Below grouping threshold')
  await desk.ingest()
  assert.equal(inspect().storyOf.get('witness'), 'witness')
  assert.equal(inspect().alerts[0].reason, 'Priority incident')
  await apply({ ...original, version: 2 })
  assert.equal(inspect().groups.get('crew').candidate, 'oren')
  assert.equal(inspect().storyOf.get('witness'), 'witness')
  await desk.command({ action: 'review', epoch: 0, id: 'crew', merge: true })
  assert.equal(inspect().owners.get('crew'), 'oren')
  await desk.ingest()
  assert.equal(inspect().alerts[0].reason, 'Conflicting reports')
  assert.equal(desk.state.reports.at(-1).settings.version, 3)
  assert.equal(desk.state.reports.at(-1).routing.threshold, fire.routing.threshold)
  await desk.command({ action: 'restart', epoch: 0 })
  assert.deepEqual(desk.state.settings, original)
})
