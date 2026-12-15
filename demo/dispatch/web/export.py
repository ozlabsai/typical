# /// script
# requires-python = ">=3.11"
# dependencies = ["torch==2.15.0", "transformers==5.27.1", "httpx", "onnx==1.23.2", "onnxscript"]
# ///
"""Export the History checkpoint to a local, browser-only Signal bundle."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import onnx
import torch
from torch import nn

DESK = Path(__file__).resolve().parents[1]
ROOT = DESK.parents[1]
sys.path[:0] = list(map(str, (DESK, ROOT / "inference", ROOT / "scripts")))

from predict import CHECKPOINT, LABELS, OPTIONS, QUESTIONS
from typical import Typical
from typical.backbone import LoRALinear
from typical.native import _pool_matrix, _render_row, _semif_head_tail, _truncate_options

OUTPUT = ROOT / ".context/tmp/web"
BLOCK = 64


def merged(module):
    if isinstance(module, LoRALinear):
        return module.base.weight.float() + module.scale * (module.B @ module.A)
    return module.weight.float()


def pack(matrix, bits):
    """Symmetric block quantization. Each block is one fp32 scale followed by low bits first."""
    rows = matrix.contiguous().view(-1, BLOCK)
    zero = 1 << (bits - 1)
    scale = rows.abs().amax(1, keepdim=True).clamp_min(1e-12) / (zero - 1)
    values = ((rows / scale).round() + zero).byte()
    if bits == 4:
        values = values[:, ::2] | (values[:, 1::2] << 4)
    return torch.cat((scale.view(torch.uint8), values), dim=1).numpy().tobytes()


def rms(x, weight):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight.float()


def rotary(x, norm, cos, sin):
    x = rms(x, norm.weight)
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), -1) * sin


class Trunk(nn.Module):
    """Single sequence prefill, no generation. Projection matrices live on the GPU between runs."""
    def __init__(self, model):
        super().__init__()
        self.layers = model.layers
        self.norm = model.norm

    def forward(self, x, cos, sin, mask, *weights):
        for i, layer in enumerate(self.layers):
            qkv, out, gate_up, down = weights[4 * i:4 * i + 4]
            z = rms(x, layer.input_layernorm.weight)
            q, k, v = (z.half() @ qkv).float().split((2048, 1024, 1024), -1)
            attn = layer.self_attn
            q = rotary(q.view(-1, 16, 128), attn.q_norm, cos, sin)
            k = rotary(k.view(-1, 8, 128), attn.k_norm, cos, sin)
            # Each pair of query heads shares a key/value head.
            q = q.transpose(0, 1).reshape(8, 2, -1, 128)
            k = k.transpose(0, 1).unsqueeze(1)
            v = v.view(-1, 8, 128).transpose(0, 1).unsqueeze(1)
            p = ((q @ k.transpose(-2, -1)) * (128 ** -0.5) + mask).softmax(-1)
            context = (p @ v).reshape(16, -1, 128).transpose(0, 1).reshape(-1, 2048)
            x = x + (context.half() @ out).float()
            z = rms(x, layer.post_attention_layernorm.weight)
            gate, up = (z.half() @ gate_up).float().chunk(2, dim=-1)
            x = x + ((nn.functional.silu(gate) * up).half() @ down).float()
        return rms(x, self.norm.weight)


class Choice(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, hidden, valid, candidates):
        # Only multilingual choice questions, never the binary yes/no branch.
        is_binary = torch.zeros(1, dtype=torch.bool)
        return self.head(hidden, valid, candidates, bern_mask=is_binary).softmax(-1)


def graph(module, inputs, path, dynamic=None):
    torch.onnx.export(module.eval(), tuple(inputs.values()), path, dynamo=False, opset_version=17,
                      input_names=list(inputs), output_names=["result"], dynamic_axes=dynamic)
    onnx.checker.check_model(str(path))


def questions(tok):
    for question, choices in zip(QUESTIONS.values(), OPTIONS, strict=True):
        suffix, spans = _render_row(tok, "semif", question, _truncate_options(tok, choices, 24))
        encoded = tok(suffix, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded.input_ids
        pool = _pool_matrix(spans, encoded.offset_mapping, 0, 8, len(ids), len(choices))
        yield dict(ids=ids, pool=pool.tolist(), labels=[LABELS[x] for x in choices])


@torch.no_grad()
def export(path, bits, dest):
    dest.mkdir(parents=True, exist_ok=True)
    model = Typical.from_pretrained(str(path), device="cpu", max_state=1024)
    lm = model.head.backbone.model
    if (lm.config.model_type, lm.config.hidden_size, len(lm.layers), model.model.nc_head,
        model.model.render, model.model.score_head) != ("qwen3", 2048, 20, "n3", "semif", "choice"):
        raise ValueError("Expected the Signal History checkpoint")
    tok = model.tok
    tok.save_pretrained(dest)
    inputs = dict(x=torch.randn(8, 2048), cos=torch.ones(8, 1, 128),
                  sin=torch.zeros(8, 1, 128), mask=torch.zeros(8, 8))
    shards = []
    for i, layer in enumerate(lm.layers):
        attn, mlp = layer.self_attn, layer.mlp
        groups = [(attn.q_proj, attn.k_proj, attn.v_proj), (attn.o_proj,),
                  (mlp.gate_proj, mlp.up_proj), (mlp.down_proj,)]
        info = {}
        packed = bytearray()
        for j, group in enumerate(groups):
            name = f"w{i}_{j}"
            w = torch.cat([merged(m) for m in group]).T
            info[name] = list(w.shape)
            packed.extend(pack(w, bits))
            # Trace with placeholders. The actual matrices are external graph inputs.
            inputs[name] = torch.zeros(1, dtype=torch.float16).expand(w.shape)
        chunk = 16 * 1024 ** 2
        for index, start in enumerate(range(0, len(packed), chunk)):
            (dest / f"layer-{i}-{index}.bin").write_bytes(packed[start:start+chunk])
        shards.append(info)
    for i, part in enumerate(lm.embed_tokens.weight.split(8192)):
        (dest / f"embed-{i}.bin").write_bytes(pack(part.float(), bits))
    graph(Trunk(lm), inputs, dest / "trunk.onnx",
          {**{k: {0: "tokens"} for k in ("x", "cos", "sin", "result")}, "mask": {0: "tokens", 1: "tokens"}})
    graph(Choice(model.model), dict(hidden=torch.ones(1, 2048), valid=torch.ones(1, 8, dtype=torch.bool),
                                    candidates=torch.zeros(1, 9, 2048)), dest / "choice.onnx")
    manifest = dict(chunks=(len(packed) + chunk - 1) // chunk, bits=bits, layers=shards, block=BLOCK, embeddingRows=8192, vocab=lm.config.vocab_size,
                    prefix=_semif_head_tail(tok)[0], questions=list(questions(tok)),
                    checkpoint=hashlib.sha256(path.read_bytes()).hexdigest())
    files = [dest / name for name in ("trunk.onnx", "choice.onnx", "tokenizer.json", "tokenizer_config.json")]
    files += [dest / f"layer-{i}-{j}.bin" for i in range(len(shards)) for j in range(manifest["chunks"])]
    files += [dest / f"embed-{i}.bin" for i in range((manifest["vocab"] + 8191) // 8192)]
    manifest["files"] = {p.name: dict(size=p.stat().st_size, sha=hashlib.sha256(p.read_bytes()).hexdigest())
                         for p in files}
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False))
    print(dest, sum(p.stat().st_size for p in files), "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--bits", choices=[4, 8], type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.bits, args.out or OUTPUT / f"model{args.bits}")
