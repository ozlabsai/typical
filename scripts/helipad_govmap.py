"""GovMap firing zones and reserves for the real sites, from GovMap's rendered map layers (public WMS GetMap; no login:
checked 2026-11-22 that sessionless renders give the stored result on all 16 sites). Feature queries (GetFeatureInfo)
are forbidden, so each layer is rendered around the touchdown point and read as pixels: inside (paint at the point),
within 500 m, within 1 km. Writes the result into each site's lz.json `govmap` field in the shape lz_check uses, so
helipad.from_lz turns it into zones.

uv run --no-project --with truststore --with pillow python scripts/helipad_govmap.py [--only slug,...]
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITES = ROOT / ".context" / "helipads" / "sites"
# GovMap catalog ids that render on the geoserver (checked 2026-11-22); captions as lz_check reports them
LAYERS = {"layer_243555": "שטחי אש - ציבורי", "layer_216477": "שמורות וגנים בתכניות מפורטות",
          "layer_216478": "שמורות וגנים מוצעים", "layer_226187": "שמורות יער"}
HALF_M, PX = 1100, 440   # 5 m per pixel, a little beyond the 1 km circle


def zone_hits(painted: list[list[int]], half_m: float) -> dict[str, bool]:
    """Painted-pixel grid (rows top to bottom, centre = touchdown, spanning 2*half_m) -> {"5","500","1000": hit?},
    by the distance from touchdown to the nearest painted pixel."""
    n = len(painted)
    m_per_px = 2 * half_m / n
    c = (n - 1) / 2
    d = min((math.hypot(r - c, k - c) * m_per_px for r, row in enumerate(painted) for k, v in enumerate(row) if v),
            default=math.inf)
    return {"5": d <= max(5.0, m_per_px) or _enclosed(painted, round(c), HATCH_REACH_M / m_per_px),
            "500": d <= 500, "1000": d <= 1000}


HATCH_REACH_M = 150   # firing zones are drawn as diagonal hatching (~70 m apart at this scale): a point inside has a hatch
                      # line within this distance in each of the four directions; just outside a zone, one direction is empty


def _enclosed(painted: list[list[int]], c: int, reach_px: float) -> bool:
    n, reach = len(painted), int(reach_px)
    def hit(dr: int, dk: int) -> bool:
        return any(painted[c + dr * i][c + dk * i] for i in range(1, reach + 1) if 0 <= c + dr * i < n and 0 <= c + dk * i < n)
    return all(hit(dr, dk) for dr, dk in ((-1, 0), (1, 0), (0, -1), (0, 1)))


HEADERS = {"accept": "application/json, text/plain, */*", "referer": "https://www.govmap.gov.il/",
           "user-agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36"}


def _render(hdr: dict, layer: str, lat: float, lon: float) -> list[list[int]]:
    from PIL import Image
    x = lon * 20037508.34 / 180
    y = math.log(math.tan((90 + lat) * math.pi / 360)) / (math.pi / 180) * 20037508.34 / 180
    h = HALF_M / math.cos(math.radians(lat))   # ground metres -> Web Mercator metres
    q = {"service": "WMS", "version": "1.3.0", "REQUEST": "GetMap", "FORMAT": "image/png", "TRANSPARENT": "TRUE",
         "LAYERS": f"govmap:{layer}", "STYLES": f"govmap:{layer}", "CRS": "EPSG:3857", "WIDTH": str(PX), "HEIGHT": str(PX),
         "BBOX": f"{x - h},{y - h},{x + h},{y + h}"}
    req = urllib.request.Request("https://www.govmap.gov.il/api/geoserver/ows/public/?" + urllib.parse.urlencode(q), headers=hdr)
    with urllib.request.urlopen(req, timeout=60) as r:
        a = Image.open(io.BytesIO(r.read())).convert("RGBA").getchannel("A")
    return [[1 if a.getpixel((k, r)) > 20 else 0 for k in range(PX)] for r in range(PX)]


def main() -> None:
    import truststore
    truststore.inject_into_ssl()
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = set(filter(None, a.only.split(",")))
    hdr = HEADERS
    for f in sorted(SITES.glob("*/lz.json")):
        if only and f.parent.name not in only:
            continue
        lz = json.loads(f.read_text())
        lat, lon = lz["verdict"]["center_used"]
        hits: dict[str, list] = {"5": [], "500": [], "1000": []}
        try:
            for layer, caption in LAYERS.items():
                for tol, hit in zone_hits(_render(hdr, layer, lat, lon), HALF_M).items():
                    if hit:
                        hits[tol].append({"layer": caption, "name": None, "objectId": None})
        except Exception as e:   # GovMap down or changed: keep the old value, say so
            print(f"{f.parent.name}: FAILED ({getattr(e, 'code', type(e).__name__)}); unchanged")
            continue
        lz["govmap"] = {"source": "GovMap WMS (rendered layers, user session) 2026-11-22", "hits": hits}
        f.write_text(json.dumps(lz, ensure_ascii=False, indent=1))
        print(f"{f.parent.name}: " + ", ".join(f"{t}m:{len(v)}" for t, v in hits.items()))


if __name__ == "__main__":
    sys.exit(main())
