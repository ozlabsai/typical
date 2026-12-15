import { globSync, unlinkSync, cpSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { gzipSync } from 'node:zlib'
import { resolve } from 'node:path'

const out = resolve('../../.context/tmp/signal-site')
const source = resolve(process.env.SIGNAL_MODEL || '../../.context/tmp/web/model8')
const model = JSON.parse(readFileSync(source + '/manifest.json'))
if (model.bits !== 8) throw Error('Use the validated INT8 export')
mkdirSync(out + '/model', { recursive: true })
for (const name of ['manifest.json', ...Object.keys(model.files)]) {
  cpSync(source + '/' + name, out + '/model/' + name)
}
const wasm = readFileSync(
  new URL(import.meta.resolve('onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm')),
)
writeFileSync(out + '/runtime.bin', gzipSync(wasm))
// Vite emits ORT's default runtime too. The worker loads the compressed binary explicitly.
for (const path of globSync(out + '/assets/ort-wasm-*.wasm')) unlinkSync(path)
cpSync('web/QWEN-LICENSE.txt', out + '/model/QWEN-LICENSE.txt')
