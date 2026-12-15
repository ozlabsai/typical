import type { Correction } from './corrections'
import { useEffect, useRef, useState } from 'react'
import type { Report, Settings, Site } from './stream'

export type Snapshot = {
  defaults: Settings
  settings: Settings
  reports: Report[]
  corrections: Correction[]
  reviewed: Record<string, boolean>
  acked: string[]
  sites: Site[]
  processing: boolean
  position: number
  delay: number
  speed: string
  running: boolean
  done: boolean
  epoch: number
}

export const browserMode = import.meta.env.MODE === 'browser'

export function useLive() {
  const worker = useRef<Worker | null>(null)
  const [progress, setProgress] = useState<number>()
  const [prompt, setPrompt] = useState(false)
  const [failed, setFailed] = useState(false)
  const socket = useRef<WebSocket | null>(null)
  const [state, setState] = useState<Snapshot>()
  const [device, setDevice] = useState('')
  const [status, setStatus] = useState('Connecting…')
  const [error, setError] = useState('')
  useEffect(() => {
    function receive(message: any) {
      if ('progress' in message) return setProgress(message.progress)
      if (message.ready) {
        setError('')
        setPrompt(false)
        setProgress(undefined)
        return
      }
      if (message.unavailable) {
        setFailed(true)
        setProgress(undefined)
        return
      }
      if (message.rejected) return setError(message.rejected)
      if (!message.state) return setStatus(message.error ?? 'Loading History model…')
      setState(message.state)
      setDevice(message.device)
      setStatus('')
    }
    if (browserMode) {
      const thread = new Worker(new URL('../web/desk.worker.ts', import.meta.url), { type: 'module' })
      worker.current = thread
      thread.onmessage = ({ data }) => receive(data)
      thread.onerror = () => setStatus('Model unavailable')
      let key = crypto.randomUUID()
      try {
        key = sessionStorage.signalKey ??= key
      } catch {
        /* A tab without storage can still run. */
      }
      thread.postMessage({ action: 'init', key })
      return () => thread.terminate()
    }
    let retry: number
    function connect() {
      const ws = new WebSocket('/live')
      socket.current = ws
      ws.onmessage = ({ data }) => receive(JSON.parse(data))
      ws.onclose = () => {
        setStatus('Reconnecting…')
        retry = window.setTimeout(connect, 1200)
      }
    }
    connect()
    return () => {
      clearTimeout(retry)
      if (socket.current) {
        socket.current.onclose = null
        socket.current.close()
      }
    }
  }, [])
  function send(command: object) {
    if (status) return false
    setError('')
    const message = { ...command, epoch: state?.epoch }
    if (worker.current) worker.current.postMessage(message)
    else if (socket.current?.readyState === WebSocket.OPEN) socket.current.send(JSON.stringify(message))
    else return false
    return true
  }
  function enable() {
    setFailed(false)
    setProgress(0)
    worker.current?.postMessage({ action: 'enable' })
  }
  return {
    state,
    device,
    status,
    error,
    send,
    clearError: () => setError(''),
    prompt: prompt || error === 'Live model required',
    setPrompt,
    progress,
    failed,
    enable,
  }
}
