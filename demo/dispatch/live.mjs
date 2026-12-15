import { spawn } from 'node:child_process'
import { createInterface } from 'node:readline'
import { createServer } from 'vite'
import { WebSocketServer, WebSocket } from 'ws'
import { Desk, sites } from './desk.mjs'

const port = 5193
const app = await createServer({ server: { host: '127.0.0.1', port, strictPort: true } })
const clients = new WebSocketServer({ noServer: true, maxPayload: 8192 })
app.httpServer.on('upgrade', (request, socket, head) => {
  if (request.url !== '/live') return
  if (!['127.0.0.1', 'localhost'].some((host) => request.headers.origin === 'http://' + host + ':' + port))
    return socket.destroy()
  clients.handleUpgrade(request, socket, head, (ws) => clients.emit('connection', ws))
})
await app.listen()
app.printUrls()

const worker = spawn(
  'uv',
  [
    'run',
    '--offline',
    '--no-project',
    '--with',
    'torch',
    '--with',
    'transformers',
    '--with',
    'httpx',
    'python',
    'predict.py',
  ],
  {
    env: {
      ...process.env,
      HF_HUB_OFFLINE: '1',
      HF_HUB_DISABLE_PROGRESS_BARS: '1',
      PYTHONPATH: '../../inference:../../scripts',
    },
    stdio: ['pipe', 'pipe', 'inherit'],
  },
)
const lines = createInterface({ input: worker.stdout })[Symbol.asyncIterator]()
async function response() {
  const { done, value } = await lines.next()
  if (done) throw Error('Model unavailable')
  return JSON.parse(value)
}
async function ask(request) {
  worker.stdin.write(JSON.stringify(request) + '\n')
  return response()
}

let desk,
  processing = false,
  device,
  failed = false,
  timer
const send = (socket, data) => {
  if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(data))
}
const snapshot = () =>
  failed
    ? { error: 'Model unavailable' }
    : device
      ? { state: { ...desk.state, processing, delay: desk.delay, sites }, device }
      : { loading: true }
function broadcast() {
  const data = snapshot()
  for (const client of clients.clients) send(client, data)
}
function fail(error) {
  console.error(error)
  failed = true
  clearTimeout(timer)
  broadcast()
}
worker.on('error', fail)
worker.on('exit', () => fail('History worker stopped'))
worker.stdin.on('error', fail)
app.httpServer.on('close', () => worker.stdin.end())

// All commands, including generated arrivals, share a single model and a single mutation order.
let queue = Promise.resolve()
async function advance(msg) {
  processing = true
  broadcast()
  try {
    if (msg) await desk.command(msg)
    else await desk.ingest()
  } finally {
    processing = false
    broadcast()
  }
}

function schedule(immediate = false) {
  clearTimeout(timer)
  if (failed || !device || !clients.clients.size || !desk.state.running || desk.state.done) return
  timer = setTimeout(
    () => {
      queue = queue
        .then(async () => {
          if (!desk.state.running || !clients.clients.size) return
          await advance()
          schedule()
        })
        .catch(fail)
    },
    immediate ? 0 : desk.delay,
  )
}
clients.on('connection', (client) => {
  client.on('error', () => client.terminate())
  send(client, snapshot())
  if (clients.clients.size === 1) schedule()
  client.on('message', (raw) => {
    queue = queue
      .then(async () => {
        if (!device || failed) return send(client, snapshot())
        try {
          const msg = JSON.parse(raw)
          if (msg.action === 'step') return await advance(msg)
          await desk.command(msg)
          broadcast()
          if (['restart', 'speed', 'running'].includes(msg.action)) schedule(msg.action === 'running' && msg.value)
        } catch (e) {
          send(client, {
            rejected: ['Report too long', 'Scenario already exists', 'Policy changed'].includes(e.message)
              ? e.message
              : 'Action failed',
          })
        }
      })
      .catch(fail)
  })
})
try {
  const ready = await response()
  desk = await Desk.create(ask, (routing) => ask({ routing }))
  device = ready.device
  console.log('History and routing ready on', device)
  broadcast()
  schedule()
} catch (error) {
  fail(error)
}
