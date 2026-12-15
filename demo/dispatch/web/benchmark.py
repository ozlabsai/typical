# /// script
# dependencies = ["playwright"]
# ///
"""Compare the WebGPU implementation with the original, held-out Python predictions."""
import argparse
from contextlib import contextmanager
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import threading

from playwright.sync_api import sync_playwright

DESK = Path(__file__).resolve().parents[1]
TMP = DESK.parents[1] / ".context/tmp"


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@contextmanager
def serve(model):
    with tempfile.TemporaryDirectory(dir=TMP) as directory:
        build = """
            import {build} from 'vite'
            await build({configFile:false,base:'./',build:{outDir:process.argv[1],emptyOutDir:true,rollupOptions:{
              input:'web/bench.ts',preserveEntrySignatures:'strict',output:{entryFileNames:'bench.js'}
            }}})
        """
        subprocess.run(["node", "--input-type=module", "-e", build, directory], cwd=DESK, check=True)
        site = Path(directory)
        (site / "index.html").write_text("<title>Typical Web benchmark</title>")
        (site / "model").symlink_to(model.resolve(), target_is_directory=True)
        (site / "runtime.bin").symlink_to(TMP / "signal-site/runtime.bin")
        handler = functools.partial(QuietHandler, directory=directory)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                yield f"http://127.0.0.1:{server.server_port}/"
            finally:
                server.shutdown()


def bench(page, source, checkpoint, limit):
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    matches = correct = python_correct = 0
    times = []
    for i, row in enumerate(rows[:limit]):
        assert row["checkpoint_sha256"] == checkpoint and not row["overflow"]
        assert row["task"] == ("import_רציפות", "import_תרומה", "import_תרחיש")[i % 3]
        result = page.evaluate("([s,i])=>window.choose(s,i)", [row["state"], i % 3])
        probs, ref = result["probs"], row["probs"]
        assert len(probs) == len(ref) and abs(sum(probs) - 1) < 1e-4
        predicted = probs.index(max(probs))
        reference = ref.index(max(ref))
        matches += predicted == reference
        correct += predicted == row["label"]
        python_correct += reference == row["label"]
        if i % 3 == 0:
            times.append(0)
        times[-1] += result["ms"]
    count = len(rows[:limit])
    print(f"{source.stem}   {matches}/{count} agree   {correct} browser correct   "
          f"{python_correct} reference correct   median {statistics.median(times)} ms per three decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=TMP / "web/model8")
    parser.add_argument("--predictions", type=Path, default=TMP / "incident/predictions/history/history")
    parser.add_argument("--cases", type=int, default=121)
    args = parser.parse_args()
    checkpoint = json.loads((args.model / "manifest.json").read_text())["checkpoint"]
    with serve(args.model) as url, sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.goto(url)
        page.evaluate("async()=>{window.choose=await (await import('/bench.js')).start('/model/')}")
        for filename in ("import_oneliner.jsonl", "challenge.jsonl"):
            bench(page, args.predictions / filename, checkpoint, 3 * args.cases)
        browser.close()
