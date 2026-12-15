# Signal in the browser

[Open Signal](https://signal.ozlabs.ai/), [use the password-protected alternate address](https://typical-signal.guy-na8.workers.dev/) or [open the Hebrew login](https://signal.ozlabs.ai/?lang=he#he). This is a synthetic demo. Use fictional reports only. It sends no notifications.

The app starts with a 33-report civil defense exercise. **Fast** plays overlapping bursts. **Linked reports** shows explicit exercise references between sites, separate from the model’s within-site comparisons. The feed and map start empty. Use **Next** once for the fire and again for the firefighters’ arrival. Select **Enable model** or **New report** to download the History model (1.42 GB). A desktop browser with WebGPU, shader-f16 and several GB of available memory is required. Replay works without it. Only the initial download and website assets use the network. The page itself requires a connection and sign-in.

See [Teaching Signal](../POLICIES.md) for the bilingual policy model, report corrections, learning scopes, undo and two replay examples.

**Policy** works during playback and live inference. Set automatic grouping to 99% before the first update to send the firefighters’ 97.4% match to review. The preview holds scores fixed for up to 20 recent reports and counts proposed decisions before operator review. It does not simulate how changing history would affect later scores. Replay always uses the original recorded comparisons. You can resolve reviews without downloading the model. Live inference compares new arrivals against the resulting histories. Thresholds change how scores are used and leave model weights unchanged.

The worker reuses the desk state machine for replay and live decisions. Earlier recorded decisions remain labeled Replay. After activation, new reports are evaluated against the current incident histories. The decision inspector shows model scores and elapsed time. The adaptive recipient model always runs locally. Approval of recipient labels affects subsequent recommendations.

A live simulation is stored in IndexedDB with a per-tab key. Reloading pauses the shift. Enable the model again to resume. Restart clears that shift. The browser may keep model files and local data after sign-out or tab closure. Clear site data to remove them. Anyone with the demo password can obtain a copy of the weights.

## Reproduce

Use Node 24, UV and desktop Chrome. From `demo/dispatch` run these commands. The export requires the original local History checkpoint and the matching Qwen3-1.7B-Base snapshot in the Hugging Face cache. Pass `--checkpoint PATH` if necessary.

```sh
npm ci
HF_HUB_OFFLINE=1 uv run web/export.py
npm run build:browser
npm test
uv run web/benchmark.py --cases 2
uv run --no-project python -m http.server 5197 --bind 127.0.0.1 --directory ../../.context/tmp/signal-site
```

The export merges LoRA into 20 layers. It quantizes each group of 64 weights for transport, then a WebGPU kernel expands the matrices once to FP16. The trunk runs through ONNX Runtime Web. The tokenizer processes new text locally. Python pre-renders the three fixed question suffixes and their exact token pooling matrices at export. The original decision head runs in WebAssembly. This runtime supports this checkpoint and its three questions. It does not yet provide arbitrary Typical questions or prefix KV caching.

`web/replay.py` reads an uninterrupted Python desk snapshot from stdin and emits `web/replay.json`. It includes the original comparisons, score distributions and routing vocabulary. The browser tests check each saved comparison against the current stream.

## Benchmark

Run `uv run web/benchmark.py` with the synthetic History predictions available locally. Pass `--predictions DIR` for a directory containing the two original JSONL files. To compare the smaller model, export with `--bits 4` and benchmark with `--model ../../.context/tmp/web/model4`. Deployment accepts only INT8.

Chrome on Apple Silicon, 2026-12-15. Agreement compares the highest probability label including abstention with saved Python predictions. Correctness compares the same decision with synthetic labels.

| Set | Browser / Python agreement | Browser correct | Python correct |
| --- | ---: | ---: | ---: |
| Standard | 360/363 | 341/363 | 344/363 |
| Challenge | 90/90 | 37/90 | 37/90 |

The median sum for three questions on one history was 1.67 s and the 95th percentile was 2.79 s. These measurements exclude download and startup. Additional candidate histories add work. The INT4 smoke test agreed on 17 of the first 24 decisions across both sets. The challenge results are a limitation of this model for unfamiliar situations.

## Publish

`npm run build:browser` writes the authenticated site's assets to `.context/tmp/signal-site`. Rebuild before deploying. The Worker authenticates before every asset request. The login uses a shared password and signed 12-hour cookies. The Worker fails closed if the secret is absent. Keep the secret outside the build tree.

```sh
npx wrangler deploy --dry-run
npx wrangler deploy --secrets-file ../../.context/signal-access.json
```

The file is private, gitignored JSON with one `DEMO_PASSWORD` field. Rotating that secret invalidates existing cookies. The original shared Python desk remains available via `npm run dev`.
