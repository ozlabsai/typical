#!/usr/bin/env bash
# Rebuild the site's data from the research artefacts before touching demos or results.
set -euo pipefail
cd "$(dirname "$0")/.."

uv run site/precompute.py >/dev/null && uv run scripts/precompute_research.py >/dev/null
echo "--- changed:"; git status --short inference releases runs site/data | head -40
echo "--- newest REPORT sections:"; grep '^## ' REPORT.md | tail -3
