#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
src="$PWD/demo/incident"
skill=.agents/skills/stageshow
work=.context/tmp/incident-show
mkdir -p "$work/scene"
cp -R "$skill/kit" "$skill/package.json" "$skill/package-lock.json" "$work/"
cp "$src"/index.tsx "$src"/cases.json "$src"/pace.css "$work/scene/"
cd "$work"
if ! cmp -s package-lock.json installed.lock || [ ! -d node_modules ]; then
  npm ci --no-audit --no-fund
  cp package-lock.json installed.lock
fi
node_modules/.bin/tsc --noEmit --strict --skipLibCheck --target es2022 --module esnext \
  --moduleResolution bundler --jsx react-jsx --types vite/client --resolveJsonModule scene/index.tsx
# Use React’s timer fallback because Conductor sandbox pages cannot send messages.
node_modules/.bin/esbuild scene/index.tsx --bundle --define:MessageChannel=undefined --jsx=automatic --minify --format=esm --outfile=app.js
{
  echo '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="conductor-theme" content="none"><meta name="conductor-embed-aspect" content="4:3"><link rel="icon" href="data:,"><title>Incident continuity · Decision Factory</title><style>'
  cat app.css
  echo '</style><div id="root"></div><script type="module">'
  cat app.js
  echo '</script><!--'
  cat "$src/STAGESHOW-LICENSE" node_modules/react/LICENSE node_modules/lucide-react/LICENSE
  echo '--></html>'
} > index.html
echo "Built $PWD/index.html"
