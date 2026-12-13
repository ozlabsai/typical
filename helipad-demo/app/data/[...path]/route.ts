// Serves the data dir's images (evidence.satellite.image, frame images) to the browser.
import { readdir, readFile } from "node:fs/promises";
import { assetPath, dataDir } from "@/lib/data";

const TYPES: Record<string, string> = { jpg: "image/jpeg", jpeg: "image/jpeg", png: "image/png", webp: "image/webp", svg: "image/svg+xml" };

// the static export (npm run build:static) writes every image of the data dir to out/data/, so nothing is copied into the repo
export async function generateStaticParams() {
  const files = await readdir(dataDir(), { recursive: true });
  return files.filter((f) => TYPES[f.split(".").pop()?.toLowerCase() ?? ""]).map((f) => ({ path: f.split(/[\\/]/) }));
}

export async function GET(_req: Request, ctx: RouteContext<"/data/[...path]">) {
  const rel = (await ctx.params).path.join("/");
  const type = TYPES[rel.split(".").pop()?.toLowerCase() ?? ""];
  const file = type ? assetPath(rel) : null;
  if (!file) return new Response("not found", { status: 404 });
  try {
    return new Response(new Uint8Array(await readFile(file)), { headers: { "content-type": type, "cache-control": "public, max-age=3600" } });
  } catch {
    return new Response("not found", { status: 404 });
  }
}
