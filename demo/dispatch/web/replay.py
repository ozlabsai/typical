"""Build the lightweight browser replay from a fresh, uninterrupted Python desk snapshot."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
from emergency_routing import CENTERS, TERMS

state = json.load(sys.stdin)["state"]
assert state["done"] and not state["reviewed"]
replay = {}
for r in state["reports"]:
    assert not r.get("manual")
    replay[r["id"]] = {k: r[k] for k in ("prior", "scores", "comparisons") if k in r}
print(json.dumps(dict(centers=CENTERS, terms=TERMS, replay=replay), ensure_ascii=False))
