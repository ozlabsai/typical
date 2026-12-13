# Helipad demo

An inspection desk that replays recorded landing-zone inspections (data contract: [DATA.md](DATA.md)).
The UI is stock shadcn/ui (Radix) on the default neutral theme: light by default, with a dark toggle (next-themes), in English and Hebrew (RTL).

```bash
npm install
npm run dev                         # fixtures/ (synthetic S2, S4, O7)
HELIPAD_DEMO_DATA=/path/to/demo npm run dev   # recorded data, e.g. $HELIPAD_PRIVATE/demo
npm test                            # vitest: i18n coverage, data parsing, overlay geometry
npm run build
HELIPAD_DEMO_DATA=/path/to/demo npm run build:static   # static export to out/ (images included) for hosting
npm run fixtures                    # regenerate fixtures/ (synthetic records and placeholder images)
```

## Static mode and hosting

`npm run build:static` sets `HELIPAD_STATIC=1`. In that mode `next.config.ts` switches to `output: "export"` and turns Cache Components off, because Next refuses Cache Components in export mode. Dev and `npm run build` keep it on.
- The data is read at build time. `generateStaticParams` gives one page per site in `index.json`, and `app/data/[...path]` writes every image of the data dir to `out/data/`. Nothing is copied into the repo, and `out/` is gitignored.
- No route uses `cookies()` or a segment `instant` export, because both break one of the two modes.
  - The language cookie is applied in the browser. An inline script hides the page for Hebrew visitors until `LangProvider` re-mounts in Hebrew.
  - The root `<Suspense>` lets the per-request data reads stream under Cache Components.

`deploy/` holds the hosted demo: a Worker on the Cloudflare free plan, serving `out/` behind a shared password. The route is one line in `deploy/wrangler.jsonc`.

```bash
cd deploy && npm install
HELIPAD_DEMO_DATA=$HELIPAD_PRIVATE/demo npm run build    # refuses to run without the data dir
npx wrangler dev --var DEMO_PASSWORD:local-test           # http://localhost:8787
npx wrangler secret put DEMO_PASSWORD                     # once; never in a file
npx wrangler deploy
```
The Worker's auth tests run with `npm test` (`tests/worker.test.ts`).
