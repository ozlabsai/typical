import { test } from 'node:test'
import assert from 'node:assert/strict'
import { Desk } from '../desk.mjs'
import { route } from '../web/route.ts'
import { aggregate, policy } from '../src/stream.ts'
import { policies } from '../src/policyFeatures.ts'
import data from '../web/replay.json' with { type: 'json' }

async function shift(n, instruction = '') {
  const d = new Desk(({ report }) => data.replay[report.id], route)
  if (instruction) await configure(d, { instruction })
  while (d.state.position < n) await d.ingest()
  return d
}
const configure = (d, fields) =>
  d.command({ action: 'policy', epoch: 0, settings: { ...d.state.settings, ...fields } })
const correct = (d, id, kind, target, scope = 'once') =>
  d.command({
    action: 'correct',
    epoch: 0,
    revision: d.state.corrections.length,
    id,
    kind,
    target,
    scope,
    reason: 'test',
  })
const undo = (d) => d.command({ action: 'undo', epoch: 0, revision: d.state.corrections.length })
const last = (d) => d.state.reports.at(-1)

test('policy text changes a frozen decision in Hebrew and English, not the History scores', async () => {
  for (const instruction of policies[1]) {
    const d = await shift(2, instruction)
    assert.equal(d.inspect().groups.get('crew').related, 'oren')
    assert.equal(last(d).advice.policy, 'link')
    assert.deepEqual(last(d).scores, data.replay.crew.scores)
    await configure(d, { instruction: policies[3][0] })
    await d.ingest()
    assert.equal(d.inspect().groups.get('witness').candidate, 'oren')
    assert.equal(policy(last(d)).reason, 'Policy review')
    assert.equal(d.inspect().groups.get('crew').related, 'oren')
  }
})

test('move one row to a later incident and undo without losing another report', async () => {
  const d = await shift(5)
  const original = structuredClone(d.state.reports)
  await correct(d, 'crew', 'move', 'sirens')
  assert.equal(d.inspect().owners.get('crew'), 'sirens')
  assert.equal(d.inspect().owners.get('count'), 'oren')
  assert.deepEqual(
    d
      .inspect()
      .groups.get('sirens')
      .reports.map((r) => r.id),
    ['crew', 'sirens'],
  )
  assert.deepEqual(d.state.reports, original)
  await d.ingest()
  await undo(d)
  assert.equal(d.inspect().owners.get('crew'), 'oren')
  assert.equal(d.inspect().owners.get('coach'), 'coach')
  assert.deepEqual(d.state.reports.slice(0, 5), original)
})

test('splitting a root promotes a sibling, duplicate stays traceable, merge is explicit', async () => {
  const d = await shift(5)
  await correct(d, 'oren', 'split')
  assert.equal(d.inspect().owners.get('count'), 'crew')
  assert.equal(d.inspect().storyOf.get('witness'), 'crew')
  await correct(d, 'oren', 'duplicate', 'crew')
  assert.equal(d.inspect().corrected.get('oren').kind, 'duplicate')
  assert.equal(d.inspect().owners.get('oren'), 'crew')
  await correct(d, 'count', 'merge', 'sirens')
  for (const id of ['oren', 'crew', 'count']) assert.equal(d.inspect().owners.get(id), 'sirens')
  await undo(d)
  assert.equal(d.inspect().owners.get('count'), 'crew')
  await correct(d, 'crew', 'close')
  assert.ok(d.inspect().groups.get('crew').closed)
  await correct(d, 'crew', 'reopen')
  assert.ok(!d.inspect().groups.get('crew').closed)
  await undo(d)
  assert.ok(d.inspect().groups.get('crew').closed)
})

test('invalid, cross-scenario or stale edits never publish', async () => {
  const d = await shift(5)
  await d.command({
    epoch: 0,
    action: 'report',
    create: true,
    report: { ...d.state.reports[0], id: 'aaaaaaaa', scenario: 'other' },
  })
  for (const args of [
    ['crew', 'move', 'aaaaaaaa'],
    ['crew', 'move', 'crew'],
    ['crew', 'move', 'oren'],
    ['crew', 'move', 'missing'],
    ['crew', 'other'],
    ['crew', 'split', undefined, 'everyone'],
    ['bad', 'split'],
  ])
    await assert.rejects(correct(d, ...args))
  await assert.rejects(d.command({ action: 'correct', epoch: 0, id: 'crew', kind: 'split', revision: 4 }))
  assert.equal(d.state.corrections.length, 0)
  await correct(d, 'crew', 'split')
  const filtered = aggregate(
    d.state.reports.filter((r) => !r.scenario),
    {},
    [],
    d.state.corrections,
  )
  assert.equal(filtered.owners.get('crew'), 'crew')
  assert.equal(filtered.owners.size, 5)
})

test('only an opted-in example changes unseen similar reports. Disable and undo remove future influence', async () => {
  for (const mode of ['once', 'incident', 'scenario', 'disabled', 'undo', 'different policy']) {
    const d = await shift(3)
    await correct(
      d,
      'witness',
      'split',
      undefined,
      mode === 'once' ? 'once' : mode === 'scenario' ? 'scenario' : 'incident',
    )
    if (mode === 'disabled') await configure(d, { adapt: false })
    if (mode === 'undo') await undo(d)
    if (mode === 'different policy') await configure(d, { instruction: policies[2][0] })
    await d.ingest()
    const r = last(d)
    assert.equal(r.advice.baseline, 'join')
    const learn = ['incident', 'scenario'].includes(mode)
    assert.equal(d.inspect().owners.get('count'), learn ? 'count' : 'oren')
    assert.deepEqual(r.advice.examples, learn ? ['witness'] : [])
    if (learn) {
      while (d.state.position < 9) await d.ingest()
      assert.equal(last(d).id, 'repeat')
      assert.deepEqual(last(d).advice.examples, [])
      await undo(d)
      assert.equal(d.inspect().owners.get('count'), 'count')
      while (d.state.position < 18) await d.ingest()
      assert.deepEqual(last(d).advice.examples, [])
    }
  }
})

test('a live predictor and recipient selection see corrected history', async () => {
  const d = await shift(2)
  await d.command({ epoch: 0, action: 'recipients', id: 'crew', recipients: ['medical'] })
  await correct(d, 'crew', 'split')
  d.predict = ({ candidates }) => {
    assert.deepEqual(
      candidates.map((c) => c.map((r) => r.id)),
      [['crew'], ['oren']],
    )
    return { ...data.replay.crew, prior: ['crew'] }
  }
  await d.ingest()
  assert.equal(last(d).routing.history, 1)
  assert.equal(last(d).routing.usedPrevious, true)
  assert.equal(d.inspect().owners.get('witness'), 'crew')
  await d.command({ epoch: 0, action: 'restart' })
  assert.deepEqual(d.state.corrections, [])
})

test('duplicate stays visible but is excluded from live comparison and routing evidence', async () => {
  const d = await shift(3)
  await correct(d, 'witness', 'duplicate', 'oren')
  assert.equal(d.inspect().owners.get('witness'), 'oren')
  d.predict = ({ candidates }) => {
    assert.deepEqual(
      candidates.flat().map((r) => r.id),
      ['oren', 'crew'],
    )
    return data.replay.count
  }
  await d.ingest()
  assert.equal(last(d).routing.history, 2)
})

test('a replay cannot silently rejoin a closed incident', async () => {
  const d = await shift(3)
  await correct(d, 'oren', 'close')
  d.predict = () => ({ ...data.replay.count, recorded: true })
  await d.ingest()
  assert.ok(last(d).missingAnchor)
  assert.equal(d.inspect().owners.get('count'), 'count')
})

test('a correction may teach the destination but cannot jump to a different scenario', async () => {
  const d = await shift(3)
  await correct(d, 'crew', 'move', 'witness', 'scenario')
  const input = {
    ...d.state.reports[1],
    id: 'abcdefab',
    urgent: false,
    text: 'צוותי כיבוי נוספים הגיעו כעת לאולם אורן בעקבות השריפה.',
  }
  d.predict = () => data.replay.crew
  const submit = (report, create = false) => d.command({ epoch: 0, action: 'report', report, create })
  await submit(input)
  assert.deepEqual(last(d).advice.examples, ['crew'])
  assert.equal(d.inspect().owners.get(input.id), 'witness')
  await submit({ ...input, id: 'aaaaaaaa', scenario: 'other' }, true)
  d.predict = () => ({ ...data.replay.crew, prior: ['aaaaaaaa'] })
  await submit({ ...input, id: 'bbbbbbbb', scenario: 'other' })
  assert.deepEqual(last(d).advice.examples, [])
  assert.equal(d.inspect().owners.get('bbbbbbbb'), 'aaaaaaaa')
})

test('an explicit correction is reversible after more unrelated reports arrive', async () => {
  const d = await shift(4)
  const original = d.inspect()
  await correct(d, 'count', 'link', 'witness')
  assert.equal(d.inspect().groups.get('count').related, 'witness')
  assert.equal(d.inspect().owners.get('count'), 'count')
  await d.ingest()
  await undo(d)
  for (const [id, owner] of original.owners) assert.equal(d.inspect().owners.get(id), owner)
})
