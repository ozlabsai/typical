import { Tokenizer } from '@huggingface/tokenizers'
import { env, InferenceSession, Tensor } from 'onnxruntime-web/webgpu'

type Question = { labels: string[]; ids: number[]; pool: number[][] }
export type Manifest = {
  bits: 4 | 8
  block: number
  vocab: number
  embeddingRows: number
  layers: Record<string, [number, number]>[]
  chunks: number
  questions: Question[]
  prefix: string
  files: Record<string, { size: number; sha: string }>
}

// One invocation expands eight adjacent weights into four pairs of half floats.
// Unpack once on the GPU and keep the matrices resident across all decisions.
function unpacker(device: GPUDevice, { bits, block }: Manifest) {
  const module = device.createShaderModule({
    code: `
    @group(0) @binding(0) var<storage, read> src: array<u32>;
    @group(0) @binding(1) var<storage, read_write> dst: array<u32>;
    @compute @workgroup_size(128)
    fn main(@builtin(global_invocation_id) id: vec3u) {
      let start = (id.x / ${block / 8}u) * ${1 + (block * bits) / 32}u;
      let scale = bitcast<f32>(src[start]);
      for (var j = 0u; j < 4u; j++) {
        let bit = (id.x * 8u % ${block}u + j * 2u) * ${bits}u;
        let word = src[start + 1u + bit / 32u] >> (bit % 32u);
        let pair = vec2u(word, word >> ${bits}u) & vec2u(${2 ** bits - 1}u);
        dst[id.x * 4u + j] = pack2x16float((vec2f(pair) - ${2 ** (bits - 1)}.0) * scale);
      }
    }`,
  })
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module } })
  return (bytes: Uint8Array, dims: number[]) => {
    const count = dims[0] * dims[1]
    const src = device.createBuffer({
      size: bytes.byteLength,
      usage: GPUBufferUsage.STORAGE,
      mappedAtCreation: true,
    })
    new Uint8Array(src.getMappedRange()).set(bytes)
    src.unmap()
    const dst = device.createBuffer({
      size: count * 2,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    })
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setPipeline(pipeline)
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [src, dst].map((buffer, binding) => ({ binding, resource: { buffer } })),
      }),
    )
    pass.dispatchWorkgroups(count / 1024)
    pass.end()
    device.queue.submit([encoder.finish()])
    src.destroy()
    return Tensor.fromGpuBuffer(dst, { dataType: 'float16', dims })
  }
}

const tensor = (data: Float32Array, dims: number[]) => new Tensor('float32', data, dims)
const width = 2048
function positions(n: number) {
  const cos = new Float32Array(n * 128)
  const sin = new Float32Array(n * 128)
  const mask = new Float32Array(n * n)
  for (let i = 0; i < n; i++) {
    mask.fill(-1e30, i * n + i + 1, (i + 1) * n)
    for (let j = 0; j < 128; j++) {
      const angle = i / 1e6 ** ((j % 64) / 64)
      cos[i * 128 + j] = Math.cos(angle)
      sin[i * 128 + j] = Math.sin(angle)
    }
  }
  return { cos: tensor(cos, [n, 1, 128]), sin: tensor(sin, [n, 1, 128]), mask: tensor(mask, [n, n]) }
}

// Token lookups touch only a handful of rows, so keep the vocabulary packed in system memory.
function embed(ids: number[], tables: Uint8Array[], m: Manifest) {
  const x = new Float32Array(ids.length * width)
  const stride = (m.block * m.bits) / 8 + 4
  const zero = 1 << (m.bits - 1)
  ids.forEach((id, row) => {
    const table = tables[Math.floor(id / m.embeddingRows)]
    const view = new DataView(table.buffer, table.byteOffset)
    let pos = (((id % m.embeddingRows) * width) / m.block) * stride
    for (let j = 0; j < width; j += m.block, pos += stride) {
      const scale = view.getFloat32(pos, true)
      for (let k = 0; k < m.block; k++) {
        const byte = table[pos + 4 + Math.floor((k * m.bits) / 8)]
        const value = m.bits === 8 ? byte : (byte >> ((k % 2) * 4)) & 15
        x[row * width + j + k] = scale * (value - zero)
      }
    }
  })
  return tensor(x, [ids.length, width])
}

async function readout(head: InferenceSession, h: Float32Array, q: Question) {
  const candidates = new Float32Array(9 * width)
  const base = h.length - q.ids.length * width
  q.pool.forEach((pool, row) =>
    pool.forEach((factor, token) => {
      if (!factor) return
      for (let j = 0; j < width; j++) candidates[row * width + j] += factor * h[base + token * width + j]
    }),
  )
  const valid = new Uint8Array(8).fill(1, 0, q.labels.length)
  const { result } = await head.run({
    hidden: tensor(h.slice(-width), [1, width]),
    valid: new Tensor('bool', valid, [1, 8]),
    candidates: tensor(candidates, [1, 9, width]),
  })
  const p = result.data as Float32Array
  if (!p.every(Number.isFinite)) throw Error('Non-finite decision')
  return [...p.slice(0, q.labels.length), p[8]]
}

export async function loadTypical(root: string, m: Manifest, progress: (loaded: number) => void) {
  env.wasm.numThreads = 1
  const runtime = await fetch('/runtime.bin')
  if (!runtime.ok || !runtime.body) throw Error('Missing WebAssembly runtime')
  env.wasm.wasmBinary = await new Response(
    runtime.body.pipeThrough(new DecompressionStream('gzip')),
  ).arrayBuffer()
  const total = Object.values(m.files).reduce((sum, f) => sum + f.size, 0)
  // Cache only verified shards, keyed by hash. Private browsing and small quotas can refuse writes.
  const cache = await globalThis.caches?.open('typical-weights-v1').catch(() => undefined)
  let loaded = 0
  async function get(name: string) {
    const { size, sha } = m.files[name]
    const url = root + name + '?v=' + sha
    const cached = await cache?.match(url).catch(() => undefined)
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        const hit = attempt === 0 && cached
        const res = hit || (await fetch(url, { cache: 'no-store' }))
        if (!res.ok) throw Error('Cannot load ' + name)
        const bytes = new Uint8Array(await res.arrayBuffer())
        const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
        if (
          bytes.length !== size ||
          Array.from(hash, (x) => x.toString(16).padStart(2, '0')).join('') !== sha
        )
          throw Error('Invalid model shard ' + name)
        if (!hit) await cache?.put(url, new Response(bytes)).catch(() => undefined)
        loaded += size
        progress(loaded / total)
        return bytes
      } catch (error) {
        if (attempt === 2) throw error
        await new Promise((resolve) => setTimeout(resolve, 500 * (attempt + 1)))
      }
    }
    throw Error('Model unavailable')
  }
  const json = async (name: string) => JSON.parse(new TextDecoder().decode(await get(name)))
  const trunk = await InferenceSession.create(await get('trunk.onnx'), {
    logSeverityLevel: 3,
    executionProviders: ['webgpu'],
  })
  const device = await env.webgpu.device
  if (!device?.features.has('shader-f16')) throw Error('WebGPU with shader-f16 required')
  const unpack = unpacker(device, m)
  const head = await InferenceSession.create(await get('choice.onnx'), { executionProviders: ['wasm'] })
  const tokenizer = new Tokenizer(await json('tokenizer.json'), await json('tokenizer_config.json'))
  const weights: Record<string, Tensor> = {}
  const tables: Uint8Array[] = []
  // Limit concurrent fetches and temporary buffers during initialization.
  const tasks = m.layers.map((matrices, i) => async () => {
    const parts = await Promise.all(Array.from({ length: m.chunks }, (_, j) => get(`layer-${i}-${j}.bin`)))
    const bytes = new Uint8Array(parts.reduce((sum, p) => sum + p.length, 0))
    let cursor = 0
    for (const part of parts) {
      bytes.set(part, cursor)
      cursor += part.length
    }
    let offset = 0
    for (const [name, dims] of Object.entries(matrices)) {
      const length = dims[0] * dims[1] * (m.bits / 8 + 4 / m.block)
      weights[name] = unpack(bytes.subarray(offset, offset + length), dims)
      offset += length
    }
  })
  for (let i = 0; i * m.embeddingRows < m.vocab; i++)
    tasks.push(async () => {
      tables[i] = await get(`embed-${i}.bin`)
    })
  await Promise.all(
    [0, 1, 2].map(async () => {
      while (tasks.length) await tasks.shift()!()
    }),
  )
  const encode = (text: string) => tokenizer.encode(text, { add_special_tokens: false }).ids
  return {
    encode,
    async choice(state: string, index: number) {
      const question = m.questions[index]
      const ids = encode(m.prefix + state)
        .slice(0, 1024)
        .concat(question.ids)
      const { result } = await trunk.run({ ...weights, x: embed(ids, tables, m), ...positions(ids.length) })
      return readout(head, result.data as Float32Array, question)
    },
  }
}
