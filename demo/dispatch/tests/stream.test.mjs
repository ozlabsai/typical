import { test } from 'node:test'
import assert from 'node:assert/strict'
import { aggregate } from '../src/stream.ts'
import reports from '../src/shift.json' with { type: 'json' }

test('only earlier reports are considered and each report has exactly one owner', () => {
  const seen = new Set()
  for (const r of reports) {
    assert.ok(!seen.has(r.id) && r.prior?.every((id) => seen.has(id)) !== false)
    if (r.prior) assert.equal(r.scores.length, 3)
    seen.add(r.id)
  }
  const { incidents, owners } = aggregate(reports, {}, [])
  assert.equal(owners.size, seen.size)
  assert.equal(incidents.flatMap((i) => i.reports).length, seen.size)
})

test('firefighters develop the fire, elevator is separate and cancellation related', () => {
  const { groups, alerts } = aggregate(reports.slice(0, 15), {}, [])
  assert.deepEqual(
    groups.get('90-0').reports.map((r) => r.id),
    ['90-0', '90-2', '90-3'],
  )
  assert.equal(groups.get('90-1').related, undefined)
  assert.equal(groups.get('97-4').related, '97-0')
  assert.equal(alerts.length, 2)
})

test('review can join or separate an uncertain report, alerts can be acknowledged', () => {
  const { groups, alerts } = aggregate(reports, {}, ['90-0'])
  assert.equal(groups.get('90-8').candidate, '90-0')
  assert.ok(!alerts.some((a) => a.report.id === '90-0'))
  assert.ok(groups.get('90-0').closed)
  for (const merge of [true, false]) {
    const updated = aggregate(reports, { '90-8': merge }, [])
    assert.equal(updated.owners.get('90-8'), merge ? '90-0' : '90-8')
    assert.ok(!updated.alerts.some((a) => a.report.id === '90-8'))
  }
})

test('manual updates keep their chosen incident and can raise alerts', () => {
  const note = { ...reports[0], id: 'added', attach: reports[0].id, urgent: true }
  const { incidents, alerts } = aggregate([reports[0], note], {}, [])
  assert.equal(incidents.length, 1)
  assert.equal(incidents[0].reports.length, 2)
  assert.equal(alerts[0].report.id, 'added')
})

test('reviewing a pending incident also moves its manual updates', () => {
  const note = { ...reports[0], id: 'added', attach: '90-8', manual: true }
  const result = aggregate([...reports, note], { '90-8': true }, [])
  assert.equal(result.owners.get('added'), '90-0')
})

test('story cards follow links transitively without merging nearby or uncertain incidents', () => {
  const report = (id, parent, same, related = false) => ({
    ...reports[0],
    id,
    urgent: false,
    prior: parent ? [parent] : undefined,
    scores: parent
      ? [same, 'Development', related ? 'Same scenario' : 'Different scenario'].map((label) => ({ label, p: 0.8 }))
      : undefined,
  })
  const rows = [
    report('tree'),
    report('other', 'tree', 'Separate'),
    report('diners', 'tree', 'Separate', true),
    report('crew', 'tree', 'Same incident'),
    report('call', 'diners', 'Separate', true),
    report('maybe', 'crew', 'Uncertain', true),
  ]
  const desk = aggregate(rows, {}, [])
  assert.deepEqual(
    desk.stories.map((s) => s.root.id),
    ['maybe', 'tree', 'other'],
  )
  assert.deepEqual(
    desk.stories[1].reports.map((r) => r.id),
    ['tree', 'diners', 'crew', 'call'],
  )
  assert.equal(desk.owners.get('call'), 'call')
  assert.equal(desk.storyOf.get('call'), 'tree')
  assert.equal(aggregate(rows, { maybe: true }, []).storyOf.get('maybe'), 'tree')
  assert.equal(aggregate(rows, { maybe: false }, []).storyOf.get('maybe'), 'maybe')
})

test('closing one branch leaves the combined card open until all branches close', () => {
  const base = { ...reports[0], id: 'fire' }
  const follow = (id, prior, same, change) => ({
    ...base,
    id,
    prior: [prior],
    scores: [same, change, 'Same scenario'].map((label) => ({ label, p: 1 })),
  })
  const evacuation = follow('evacuation', 'fire', 'Separate', 'Separate')
  const fireOut = follow('out', 'fire', 'Same incident', 'Resolution')
  const end = follow('clear', 'evacuation', 'Same incident', 'Resolution')
  const open = aggregate([base, evacuation, fireOut], {}, [])
  assert.equal(open.stories.length, 1)
  assert.equal(open.stories[0].closed, false)
  assert.equal(aggregate([base, evacuation, fireOut, end], {}, []).stories[0].closed, true)
  assert.equal(aggregate([base, { ...evacuation, separate: true }, end], {}, []).stories.length, 2)
})
