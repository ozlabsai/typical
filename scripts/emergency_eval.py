"""Score the frozen synthetic replay and challenge with one native checkpoint."""
import argparse
import hashlib
import json
import math
import tempfile
import time
from pathlib import Path

from atomic_publish import publish_directory_noreplace
from eval_wf import BATCH, PCDMDecider, _score_native
from native import MAX_SUFFIX, _render_row, _semif_head_tail


def preflight(rows, tok, render, max_state=1024):
    prefix = _semif_head_tail(tok)[0] if render == "semif" else ""
    seen = set()
    for r in rows:
        key = (r["meta"]["case_id"], r["task"])
        if key in seen:
            raise ValueError(f"Duplicate decision {key}")
        seen.add(key)
        suffix = _render_row(tok, render, r["query"], r["candidates"])[0]
        ids = tok([prefix + r["state"], suffix], add_special_tokens=False)["input_ids"]
        r["state_tokens"], r["suffix_tokens"] = map(len, ids)
        if r["state_tokens"] > max_state or r["suffix_tokens"] > MAX_SUFFIX:
            raise ValueError(f"Token overflow for {key}: {r['state_tokens']} state, {r['suffix_tokens']} suffix")


def predict(dec, rows, sha):
    if not rows:
        raise ValueError("Empty evaluation set")
    preflight(rows, dec.tok, dec.native["m"].render, dec.max_state)
    # Warm up at the same batch size. Copying the scores to CPU synchronizes the forward pass.
    _score_native(dec, rows[:BATCH])
    for start in range(0, len(rows), BATCH):
        batch = rows[start:start + BATCH]
        before = time.perf_counter()
        scores, overflow = _score_native(dec, batch)
        latency = 1000 * (time.perf_counter() - before) / len(batch)
        if overflow:
            raise RuntimeError(f"Native fallback on {overflow} rows in batch starting at {start}")
        for row, p in zip(batch, scores, strict=True):
            # Strip mixed-K padding but preserve the final null probability.
            probs = p[:len(row["candidates"])].tolist() + [float(p[-1])]
            if not all(0 <= x <= 1 for x in probs) or not math.isclose(sum(probs), 1, abs_tol=1e-5):
                raise ValueError(f"Invalid probabilities for {row['meta']['case_id']}")
            yield dict(row, checkpoint_sha256=sha, probs=probs, latency_ms=latency, overflow=False)


def evaluate(run, data, out, incoming_only=False):
    if out.exists():
        raise FileExistsError(out)
    with (run / "best.pt").open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    dec = PCDMDecider(str(run), mode="native", max_state=1024)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        for name in ("import_oneliner.jsonl", "challenge.jsonl"):
            rows = [json.loads(line) for line in (data / "eval" / name).read_text().splitlines()]
            if incoming_only:
                for r in rows:
                    _, incoming = r["state"].split("\n\nדיווח חדש:\n", 1)
                    r["state"] = "דיווח חדש:\n" + incoming
                    r["meta"]["view"] = "incoming"
            with (Path(tmp) / name).open("w", encoding="utf-8") as f:
                for result in predict(dec, rows, sha):
                    print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=f)
        publish_directory_noreplace(tmp, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--incoming-only", action="store_true")
    evaluate(**vars(parser.parse_args()))
