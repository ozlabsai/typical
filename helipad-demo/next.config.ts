import type { NextConfig } from "next";

// HELIPAD_STATIC=1 (npm run build:static): a static export to out/ for the hosted demo (deploy/).
// Cache Components needs a server (Next refuses it with output: "export"), so the export turns it off.
// Dev and `npm run build` keep it, and read the language cookie and the data per request. Blocking is fine for
// a local desk, so instant-navigation validation is off app-wide here rather than by `instant = false` per segment
// (a segment export that is a build error once Cache Components is off).
const STATIC = process.env.HELIPAD_STATIC === "1";

const nextConfig: NextConfig = {
  ...(STATIC
    ? { output: "export" }
    : { cacheComponents: true, partialPrefetching: true, experimental: { instantInsights: { validationLevel: "manual-warning" } } }),
  devIndicators: false, // demo: no Next.js badge on screen
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
