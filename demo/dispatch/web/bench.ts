import { loadTypical } from './typical'

export async function start(root: string) {
  const manifest = await (await fetch(root + 'manifest.json')).json()
  const runtime = await loadTypical(root, manifest, () => {})
  return async (state: string, index: number) => {
    const start = performance.now()
    const probs = await runtime.choice(state, index)
    return { probs, ms: Math.round(performance.now() - start), tokens: runtime.encode(state).length }
  }
}
