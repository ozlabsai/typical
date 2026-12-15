# Typical demo

A local Gradio app that runs `OzLabs/typical-small` / `typical-medium` / `typical-small-preview`
on this machine and doubles as the release page (launch copy, model family table, latency ladder).

## Run

```bash
uv run --no-sync python demo/app.py
```

Open http://127.0.0.1:7860.

## What it does

- **Header** -- the launch copy: what Typical is, the three primitives (Choice / Noul / Score),
  model links, latency headline.
- **Model selector** -- pick a model; it lazy-loads on first use (or when you change the dropdown)
  and stays cached until you switch, so only one model is ever resident.
- **Playground** -- one state, one question, run Choice / Score / Noul, see a bar chart of the
  probability distribution (including &#8709;), the argmax, `p_null`, and wall-clock latency. Four
  preloaded examples, including one designed to abstain (the state contradicts the question's
  premise).
- **Batch** -- one state, several `type | question | labels` lines, all scored against a single
  KV-encode of the state (`typical.native.native_kv_decide`) -- this is what "cached state" buys you:
  the state is read once, every query only pays for its own short suffix.
- **Results** -- static: the model family table and JevBench numbers from `releases/typical-*.md`,
  the latency ladder from REPORT.md &sect;3ab, and the JevBench disclosure.

## Model download

First use of a model downloads its checkpoint (`best.pt`) from Hugging Face Hub via
`huggingface_hub` -- backbone weights are not re-downloaded per model (`Qwen/Qwen3-1.7B-Base` /
`Qwen3-4B-Base` come from the `transformers` cache the first time any typical-* model needs them);
the LoRA + tower state in `best.pt` itself is on the order of tens of MB. If `HF_TOKEN` is needed
for a gated/private repo, this app reads it from the project's `.env` (never printed).

## Device notes

- **MPS (Apple Silicon):** `Typical.from_pretrained(..., device="auto")` picks `mps` automatically.
  This is what the demo was built and verified against.
- **CPU:** works, just slower per decision (still fine for the Playground tab; the Batch tab's
  single-KV-encode design keeps the per-query cost down regardless of device).
- **CUDA:** picked automatically if present; not exercised for this demo.

## Signal incident desk

[Signal on the web](https://signal.ozlabs.ai/) starts with a recorded shift and offers optional live WebGPU inference. See the [browser build and benchmark](dispatch/web/README.md) for setup and limitations. The following instructions run the shared Python version.

[Signal](dispatch/) runs the local History checkpoint on fictional Hebrew reports. It needs Node 24, uv, the cached Qwen3-1.7B-Base backbone and the trained adapter at `.context/tmp/incident/runs/history/best.pt`. Set `SIGNAL_CHECKPOINT` to an absolute checkpoint path to override it. The worker runs offline. To populate the uv package cache on a connected development machine, run `uv run --no-project --with torch --with transformers --with httpx python -V` once.

From the repository root, run

```sh
cd demo/dispatch
npm ci
npm run dev
```

Open [Hebrew](http://127.0.0.1:5193/#he) or [English](http://127.0.0.1:5193/#en). A fresh shift opens paused with no reports or map pins. Select **Start stream** or **Next** to receive the Oren Hall fire report. The first report starts an incident without a model comparison. The local WebSocket server shares reports, playback controls, reviews and acknowledgements across tabs. Each tab keeps its own language, filters and selection.

- Choose **Next** to process one report at a time. The firefighters’ arrival comes second. **Incidents** opens the most recently updated card. Reports for the same incident and explicitly related incidents appear together. The **Related incident** label preserves the distinction. Uncertain matches wait for review separately. A shared location alone never joins two cards.
- Expand or collapse any number of cards. **Earlier reports** shows the rest of a long history. Use **Follow latest updates** to return to automatic expansion. **Reports** shows individual messages. Open **Decision details** for the evidence and scores, or **Timeline** for the complete connected history.
- Open the recipient summary to inspect eight eligible centers. Change the checkboxes and choose **Save selection**. This only records a shared simulated choice. Later updates of that same incident can use it. A related incident keeps its own recipient history. See [routing results and limitations](../docs/research/ROUTING_RESULTS.md).
- **Start stream** processes the next report immediately. **Auto** leaves 12 seconds to read each result, then 7 seconds after the fourth report. From report five, **Fast** plays same-minute reports 1.1 seconds apart, leaves 4 seconds between waves and holds for 5.2 seconds after a cross-site reference. Model processing time is additional. Select a fixed speed or pause at any time. Manually expanded cards stay open during playback.
- Choose **New scenario** in the stream. Name the exercise, select a site, and enter a first incident such as “באולם אורן פרצה שריפה”. The first report opens a timeline without a model comparison.
- Choose **Add update** and enter “צוותי הכיבוי הגיעו לאולם אורן בעקבות השריפה והחלו בסריקות.” Leave grouping on automatic. The decision window shows the comparisons, scores and action. Open **How the desk decides** to see the policy. Use **View decision** on any timeline entry to reopen it.
- Try **New report** or click the map. Choose the simulated shift or a named scenario. Automatic grouping compares up to three recent open incidents at the same site in that scenario. Each history contains up to six reports. You can force a separate incident, or attach an update to an incident manually. An operator choice overrides the grouping prediction.
- Open **Decision details → Correct decision** to move or split a report, merge incidents or teach the browser from a correction. See [Teaching Signal](dispatch/POLICIES.md) for two walkthroughs and evaluation limits.
- Open **Policy** while streaming to change minimum scores for grouping, scenario links, conflict alerts and recipient suggestions. The preview compares the current settings with the draft on up to 20 recent reports. Apply starts a new policy version for incoming reports across all scenarios. **Decision details** shows the policy at arrival. Restart restores the defaults.
- Use the bell to acknowledge alerts and review uncertain matches. Map counts, timelines and alerts reflect the scenario filter. **All scenarios** restores the full view.
- Run `npm test` for grouping and shared state checks. `npm run build` typechecks and bundles the client in `.context/tmp/dispatch-build`. Serving that directory alone does not run the worker or the WebSocket server.

### Data and limits

[The live shift](dispatch/emergencies.mjs) contains 33 fictional reports at seven sites. The civil defense exercise starts with a hall fire. Simultaneous evacuations, conflicting counts and delayed messages connect a shelter, two buses and a field clinic. Seven explicit report references appear as dashed lines and linked evidence. These references are supplied by the exercise and do not merge incident histories. The simulated sources, timing and priority flags are scripted. [History](../docs/research/EMERGENCY_RESULTS.md) evaluates the incoming text against available candidates during playback.

[The evaluation fixture](dispatch/src/shift.json) preserves the original held-out examples and scores for regression tests. The live shift uses only its site names and coordinates. The model reads source, time, site and report body. The selected history gets all three questions. The remaining candidates get continuity only. Scores can be overconfident on unfamiliar examples. The evaluation covered supplied histories, and did not measure the live candidate selection policy.

Scheduled arrivals run while a client is connected. Pausing or reaching the end of the shift leaves manual input available. Refreshing reconnects to the shared in-memory shift. Restarting the shift or server clears manual reports, reviews and recipient selections for everyone. This is a local simulation with no external feeds or emergency dispatch. Use fictional reports only.

To verify the fixture, run this from the repository root with the synthetic History evaluation output.

```sh
uv run --no-project python demo/dispatch/extract.py "$PREDICTIONS/history/history/import_oneliner.jsonl" | diff - demo/dispatch/src/shift.json
```

### Map and credits

The seven sites use real Tel Aviv–Yafo landmarks. The events, hall names and timelines are fictional. Click the map to use a new latitude and longitude, rounded to five decimal places. To add a follow-up at exactly the same site, select it from the location list. Grouping uses the selected site and scenario, without a proximity search.

Leaflet displays a [local Web Mercator map](dispatch/src/tel-aviv.webp) with [Hebrew and English labels](dispatch/src/labels.ts). Coverage runs from 32.025° to 32.120° N and 34.722° to 34.840° E. Panning, zooming and manual placement work without external tile or geocoding requests. Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), licensed under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/), from the [Geofabrik extract](https://download.geofabrik.de/asia/israel-and-palestine.html) dated 2026-12-13.

The clean Button, Icon Button, Badge and Segmented Control components in `src/ui` come from [affectUI](https://github.com/flohoeller/affectui) under its included MIT license. The segmented control adapts horizontal arrow keys for right-to-left navigation.

## Incident continuity replay

The [interactive replay](incident/) uses six synthetic Hebrew examples and the recorded scores from the [incident experiment](../docs/research/EMERGENCY_RESULTS.md). Select a case to see the finished decision, then choose Replay to watch the incoming report arrive. History uses the displayed timeline. Pair sees only the last two reports. Each mode uses its own tuned checkpoint and the labels for that input.

With Node 20.19+ and the Stageshow skill from `skills-lock.json` installed at `.agents/skills/stageshow`, run from the repository root.

```sh
sh demo/incident/build.sh
open .context/tmp/incident-show/index.html
```

The first build installs the skill's locked dependencies in the temporary build directory. The resulting HTML works offline. It contains the selected fixture, with no checkpoint, authentication or model service required.

To verify the fixture against the original synthetic run, set `PREDICTIONS` to its predictions directory and run the following command. The extractor expects the original case IDs and Hebrew labels. The example titles and review notes were written for these cases.

```sh
uv run --no-project python demo/incident/extract.py "$PREDICTIONS" | diff - demo/incident/cases.json
```
