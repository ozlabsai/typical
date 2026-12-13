# Helipad desk: live mode

Date: 2026-11-22. Builds on the recorded desk (`helipad-demo/`, contract in `helipad-demo/DATA.md`) and the Plan 3 models
(`docs/research/HELIPAD_PLAN3_RESULTS.md`). The repo is public: coordinates, real site names, expert calls, the partner
pipeline (`lz_check`) and every secret stay out of git.

## Intent

Today the desk replays recorded results. In a meeting, the audience should watch the system judge a site they pick:
someone enters a location and (optionally) a site video, and a few minutes later the desk shows the same screen as a
recorded site (verdict, every protocol item with every option's probability, the map, the frames), produced live by
the two Typical models. Goal: the audience leaves believing the system works on sites nobody prepared.

Who runs it: a presenter (us), during a meeting, at typical-helipad.ozlabs.ai behind the existing password. The GPU is
switched on before the meeting and off after.

## Goals

- "New inspection" works end to end on a new pin: map fetch, optional video, vision model, decision model, result.
- The result is a `Site` record in the DATA.md shape, rendered by the existing `Inspection` component. The UI does
  not get a second result screen.
- Progress is shown step by step while it runs (about 4-6 min, mostly the map fetch), not a spinner.
- Same models and the same scoring code as the recorded results, so the probabilities match what an offline run
  would give for the same case.
- Works from any laptop, independent of the machine that started the GPU.

## Non-goals

- Visitor self-serve, queues, multi-tenant use, quotas.
- Storing live runs long-term or adding them to the recorded index.
- A real interactive map picker (lat/lon entry is enough for v1).
- Changing the models, the protocol rules or the recorded desk.

## Anti-goals (a failure even if it technically works)

- The GPU keeps billing after the meeting because someone forgot to stop it.
- A live result disagrees with the protocol rule on a hazard (the protocol floor stays on in live mode too, as in
  the bake).
- Hedging copy on screen ("the model may be wrong", "fallback"); uncertainty lives in the probabilities
  (memory: demo copy without hedging).
- Any secret, coordinate or the partner pipeline ending up in the repo or a public image.

## Constraints

- **GovMap** is read through its public WMS (`/api/geoserver/ows/public/`, no login; checked 2026-11-22: identical
  zones on 16/16 sites). An old note says it answers Israeli IPs only, so the map work runs in an Israeli region.
- **Map fetch** (`lz_check` + `helipad_lz_full`) takes about 3 min per site and needs the geo libraries (shapely,
  pyproj, rasterio, mercantile, requests, numpy, pillow). It runs as the partner pipeline does today; its code comes
  from `$HELIPAD_PRIVATE/heli_lz`, never from git.
- **Models:** decision = Typical medium (Qwen3.5-4B + LoRA + readout), `.context/helipads/results_plan3/best.pt`.
  Vision = Gemma-4-12B (pinned revision) + the Plan 2 LoRA (`.context/helipads/vision/results/adapter`). Qwen3.5 needs
  the fla / causal-conv1d kernels: GPU only (MPS is too slow).
- **Videos** are small (2-15 MB, median 4 MB in our set); cap uploads at 30 MB.
- **Hosting today:** a Cloudflare Worker (`helipad-demo/deploy/`) serves the static export behind an HMAC-cookie
  password gate.
- **RunPod lessons** (memory: remote job hygiene): pods must delete themselves when nobody stops them; runpodctl v3.

## Approaches considered

1. **Everything on one GPU pod**, the Worker proxies to it. Simplest topology, but GovMap from an IP abroad is
   unverified, the private pipeline is copied to a fresh pod each session, and the 3-minute map fetch runs on a
   $4/h machine.
2. **This Mac runs the pipeline, the pod runs the models.** GovMap is certain, but it only works from this Mac and
   fails on its network drops (three today).
3. **CPU pipeline in an Israeli cloud region, GPU pod for inference only. Chosen.** The CPU side is always available
   and cheap, sits in Israel for GovMap, and holds the private pipeline on one service we control; the GPU does only
   model work and is switched on for meetings. Cost: two moving parts instead of one.

Within 3, the CPU side runs on **Cloud Run in me-west1 (Tel Aviv)** (the team GCP project),
rather than a VM: Cloud Run gives an HTTPS URL with no domain or certificate work, scales to zero (near-zero idle
cost) and needs no server upkeep. Videos fit Cloud Run's request limit.

## Design

### Pieces

```
browser (desk, behind password) --/api/live/*--> Worker --(shared secret header)--> Cloud Run "helipad-live" (me-west1, CPU)
                                                                                        | map fetch (lz_check), keyframes, cases,
                                                                                        | site_record, protocol floor
                                                                                        v
                                                                        GPU pod (RunPod) "helipad-infer": /vision, /decide
```

1. **GPU inference service** (on a RunPod pod). A small HTTP server that loads both models once and answers:
   - `POST /vision`: keyframe images + the frame question set -> every option's probability for each question
     (the code path of `scripts/helipad_vision_eval.py score`: same prompt, image encoding and option scoring).
   - `POST /decide`: Decision Factory rows (`helipad.rows.case_rows`) -> every candidate's probability per row
     (the code path of `scripts/helipad_score.py`).
   - `GET /health`: models loaded, versions.
   Bearer-token auth. Reached through RunPod's HTTPS proxy URL.
2. **CPU pipeline** (Cloud Run service `helipad-live`). One container with Python, the geo libraries, ffmpeg,
   `helipad/`, the needed `scripts/`, and the private `heli_lz` added at build time from `$HELIPAD_PRIVATE` (the image
   lives in the project's private Artifact Registry). Per run:
   1. `lz_check` on the pin -> `lz.json` (+ `helipad_lz_full`, + GovMap zones as `helipad_govmap` does).
   2. Esri satellite crop for the map (as the bake does).
   3. If a video came: keyframes (`helipad_frames` selection, same fps / k / size) -> `/vision` -> video findings
      (`helipad.frames.video_findings`) merged into the case, as the Plan 2 end-to-end run does.
   4. Case -> rows -> `/decide` -> item and verdict probabilities.
   5. `helipad.demo.site_record` (protocol floor included) -> the `Site` JSON, with image paths pointing at the
      service.
   Progress events are streamed back while it runs (one per step, plus the final record).
3. **Worker** (existing `typical-helipad`). Routes `/api/live/*` to the Cloud Run URL for signed-in users only,
   adding a shared secret header; Cloud Run rejects requests without it. Static pages unchanged.
4. **Desk UI** (existing `helipad-demo`). The "New inspection" sheet gets: lat/lon (and a "lat, lon" paste),
   aircraft type (1 or 2; default 1), optional video, Start. Start is enabled only when the GPU service reports
   healthy; otherwise the sheet says the models are offline. While a run goes, the desk shows the steps as they
   finish; at the end it renders the record with `Inspection`. EN/HE strings in `lib/i18n.ts`.
5. **Operator script** `scripts/helipad_live.py` (run from any machine with runpodctl + gcloud):
   - `gpu up [--hours 4]`: create the pod, ship the models, start the service, wait for `/health`, point Cloud Run at
     it (env var update). Prints the cost per hour.
   - `gpu down`: delete the pod, clear the pointer.
   - `status`: pod, health, Cloud Run revision.
   - `deploy`: build and deploy the Cloud Run image (adds the private pipeline at build time).
   The pod runs its own watchdog: it deletes itself after `--hours`, or after 60 min with no requests, whichever
   comes first.

### Decided

- Presenter-driven, GPU on for meetings (user).
- CPU pipeline separate from GPU inference (user), in GCP (user), me-west1.
- Same JSON contract and `Inspection` component as the recorded desk.
- Protocol floor on in live mode.
- Every option's probability shown, as everywhere in the desk.

### My calls (correct me)

- Cloud Run over a VM (HTTPS URL, scale to zero, no upkeep).
- Video optional; without one the result is map-only, like the recorded sites with no video.
- Aircraft type is an input (the protocol differs by aircraft), default 1.
- Live results kept only in memory on the service (Cloud Run max instances 1) and lost on restart; no storage.
- GPU: H100 on RunPod, the setup that already runs these models (about $4.4/h). A 48 GB card would fit both models
  more cheaply; try it later.
- One run at a time; a second Start while one runs is refused with a plain message.
- First step of the build: verify GovMap (and every other source `lz_check` calls) answers from Cloud Run in
  me-west1 before building the rest. If GovMap refuses Cloud Run's shared egress: give the service a static egress
  IP in me-west1 (Serverless VPC connector + Cloud NAT, a few dollars a month) and retest. If it still refuses, ship
  without GovMap: `zones` then reads `not_checked` (`helipad/rules.py`), which shows as a check before use and does
  not block an approved verdict (only missing core data does). Any other blocked source: stop and report.
- Incomplete map data in a live run (Overpass often 504s): retry inside the run, capped so the map step stays under
  about 6 min in total. If OSM or the elevation data is still missing, end the run with a plain "The map service
  did not answer. Start again." and no result, instead of showing a `not_checked` verdict that reads as a system
  failure to an audience. A missing GovMap does not end the run (above).

## Left to the builder

- Streaming mechanism (SSE vs NDJSON) and the exact event shape, as long as the desk can show each step.
- How the models get onto the pod (HF download vs scp) and the image/bootstrap, as long as `gpu up` finishes in
  about 10 min.
- Container layout and dependency pinning.
- Exact progress copy (no hedging; EN/HE).
- Tests: probability parity between the inference service and the offline scoring scripts on a few recorded cases;
  the Worker route rejects signed-out requests; the pipeline produces a valid `Site` for a recorded site's
  coordinates.
