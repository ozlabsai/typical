import { del, get, set } from 'idb-keyval'
import { Desk, sites } from '../desk.mjs'
import data from './replay.json' with { type: 'json' }
import { route } from './route'
import { predictor } from './predict'
import type { Manifest } from './typical'
import type { Report } from '../src/stream'

const { replay } = data
let live: ReturnType<typeof predictor> | undefined
let timer: ReturnType<typeof setTimeout>
let storageKey = ''
let desk: Desk
let loading = false
let restored = false
const send = (message: object) => self.postMessage(message)
const snapshot = (processing = false) =>
  send({
    device: live ? 'WebGPU · INT8' : 'Replay',
    state: { ...desk.state, processing, delay: desk.delay, sites },
  })

async function init(key: string) {
  storageKey = 'civil-defense-v1:' + key
  desk = new Desk((input: { report: Report; candidates: Report[][] }) => {
    if (live) return live(input)
    if (input.report.manual) throw Error('Live model required')
    const recorded = replay[input.report.id as keyof typeof replay]
    if (!recorded) throw Error('Missing replay decision')
    return { ...recorded, recorded: true }
  }, route)
  const saved = await get(storageKey).catch(() => undefined)
  restored = !!saved
  if (saved) {
    const defaults = desk.state!.settings
    desk.state = {
      ...desk.state,
      ...saved,
      defaults,
      settings: { ...defaults, ...saved.settings },
      reports: saved.reports.map((r: Report) => ({ ...r, settings: { ...defaults, ...r.settings } })),
      running: false,
    }
  }
  snapshot()
}

async function enable() {
  if (live || loading) return
  loading = true
  try {
    const root = '/model/'
    const response = await fetch(root + 'manifest.json', { cache: 'no-store' })
    if (!response.ok) throw Error('Missing model')
    const manifest: Manifest = await response.json()
    const { loadTypical } = await import('./typical')
    const model = await loadTypical(root, manifest, (value) => send({ progress: value }))
    live = predictor(model, manifest)
    snapshot()
    send({ ready: true })
  } catch (error) {
    console.error(error)
    send({ unavailable: true })
  } finally {
    loading = false
  }
}

function schedule(immediate = false) {
  clearTimeout(timer)
  if (desk.state!.running && !desk.state!.done)
    timer = setTimeout(() => enqueue({ action: 'tick' }), immediate ? 0 : desk.delay)
}

async function handle(msg: Record<string, any>) {
  if (msg.action === 'init') return init(msg.key)
  if (msg.action === 'enable') return void enable()
  if (restored && !live && ['step', 'running'].includes(msg.action)) throw Error('Live model required')
  if (!live && msg.action === 'report') throw Error('Live model required')
  if (msg.action === 'tick' && !desk.state!.running) return
  if (['tick', 'step', 'report'].includes(msg.action)) snapshot(true)
  if (msg.action === 'tick') await desk.ingest()
  else await desk.command(msg)
  if (msg.action === 'restart') {
    restored = false
    await del(storageKey).catch(() => send({ rejected: 'Storage unavailable' }))
  } else if (live || restored)
    await set(storageKey, desk.state).catch(() => send({ rejected: 'Storage unavailable' }))
  snapshot()
  if (['tick', 'running', 'speed', 'restart'].includes(msg.action))
    schedule(msg.action === 'running' && msg.value)
}

let queue = Promise.resolve()
function enqueue(msg: Record<string, any>) {
  queue = queue
    .then(() => handle(msg))
    .catch((error) => {
      console.error(error)
      if (!desk) return send({ error: 'Model unavailable' })
      if (!['correct','undo','policy'].includes(msg.action)) desk.state!.running = false
      snapshot()
      send({
        rejected: ['Scenario already exists', 'Report too long'].includes(error.message)
          ? error.message
          : 'Action failed',
      })
    })
}
self.onmessage = ({ data }) => enqueue(data)
