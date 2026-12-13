"use client";
// The satellite crop with the pad, the 10/50/300 m rings and the obstacles, and its key (counts, legend, data sources).
// Geometry is SVG over the image; dots and text are HTML on top, so they take focus and tooltips, and text follows the
// language's direction while the map itself never mirrors.
import { ArrowRight, Check, CircleSlash } from "lucide-react";
import { motion } from "motion/react";
import { useLang } from "@/components/lang";
import { StatusDot, stColor } from "@/components/status";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { dotLines, obstacleText } from "@/lib/describe";
import { apart, fracToVb, ringRect, ringRelation, scaleBar, sweepMax, VB } from "@/lib/geometry";
import { fill, ltr, tr } from "@/lib/i18n";
import { type Obstacle, RINGS, ROTOR_M, type Site } from "@/lib/protocol";
import { cn } from "@/lib/utils";

export type Highlight = { obstacles: Map<number, string>; labels: Set<number>; ring: string | null; ringStatus?: string };

const pctOf = (vb: number) => `${vb / 10}%`;
const WHITE = "#ffffff";
const HALO = { filter: "drop-shadow(0 0 1.5px rgb(0 0 0 / 0.7))" };
const chip = "rounded-md border bg-background/90 px-2 py-1 text-xs text-foreground shadow-sm backdrop-blur-sm";
const ON_IMAGE = "text-[11px] font-medium whitespace-nowrap text-white [text-shadow:0_0_3px_rgb(0_0_0/0.9)]";
const SEVERITY = ["passes", "not_checked", "prep", "coordination", "probably_fails", "fails"];
const worse = (a: string | undefined, b: string) => (a && SEVERITY.indexOf(a) >= SEVERITY.indexOf(b) ? a : b);

// video sightings have no bearing: listed beside the map, never placed on it
const isVideo = (o: Obstacle) => o.bearing === null && !o.in_pad;

/** Per obstacle, the status it gives: the worst item that lists it as a finding, else its own standing against the rings. */
function dotStatuses(site: Site): Map<number, string> {
  const rotor = ROTOR_M[site.aircraft] ?? 1;
  const out = new Map<number, string>();
  for (const it of site.items) for (const k of it.findings) out.set(k, worse(out.get(k), it.status));
  site.findings.obstacles.forEach((o, k) => {
    if (!out.has(k)) out.set(k, ringRelation(o, rotor).status);
  });
  return out;
}

export function SatMap({ site, progress, highlight }: { site: Site; progress: number; highlight: Highlight | null }) {
  const { d } = useLang();
  const sat = site.evidence.satellite;
  const hw = sat.half_width_m;
  const [cx, cy] = fracToVb(sat.pad_xy);
  const sweep = progress * sweepMax(sat.pad_xy);
  const scale = scaleBar(hw);
  const status = dotStatuses(site);
  // obstacles at one spot (a pole and its line, two sheds in the pad) share one dot and one tooltip
  const spots = new Map<string, { p: [number, number]; ks: number[] }>();
  site.findings.obstacles.forEach((o, k) => {
    if (!o.xy) return;
    const p = fracToVb(o.xy);
    if (Math.hypot(p[0] - cx, p[1] - cy) > sweep) return;
    const key = p.map((v) => Math.round(v)).join(",");
    spots.set(key, { p, ks: [...(spots.get(key)?.ks ?? []), k] });
  });
  const shown = [...spots.values()].map((s) => ({ ...s, st: s.ks.map((k) => status.get(k)!).reduce((a, b) => worse(a, b)) }))
    .sort((a, b) => SEVERITY.indexOf(a.st) - SEVERITY.indexOf(b.st)); // deciding dots on top
  const labels = apart(shown.flatMap(({ p, ks }) => ks.filter((k) => highlight?.labels.has(k)).slice(0, 1).map((k) => ({ p, k }))));
  const pad = ringRect(sat.pad_xy, hw);

  return (
    <div className="relative aspect-square w-full overflow-hidden rounded-lg bg-muted">
      <svg viewBox={`0 0 ${VB} ${VB}`} className="absolute inset-0 size-full" role="img" aria-label={d.ui.map}>
        <image href={`/data/${sat.image}`} width={VB} height={VB} preserveAspectRatio="xMidYMid slice" />
        <g style={HALO}>
          {Object.entries(RINGS).reverse().map(([item, m]) => {
            const r = ringRect(sat.pad_xy, hw, m);
            const on = highlight?.ring === item;
            return (
              <motion.rect key={item} {...{ x: r.x, y: r.y, width: r.w, height: r.h, rx: r.rx }} fill="none"
                stroke={on ? stColor(highlight?.ringStatus ?? "not_checked") : WHITE} strokeOpacity={on ? 1 : 0.85}
                strokeWidth={on ? 2.5 : 1.25} strokeDasharray={on ? undefined : "6 5"} vectorEffect="non-scaling-stroke"
                initial={{ opacity: 0 }} animate={{ opacity: progress > 0.05 ? 1 : 0 }} transition={{ duration: 0.4 }} />
            );
          })}
          <rect x={pad.x} y={pad.y} width={pad.w} height={pad.h} fill={WHITE} fillOpacity={0.2} stroke={WHITE} strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
          {progress < 1 && (
            <circle cx={cx} cy={cy} r={sweep} fill={WHITE} fillOpacity={0.06} stroke={WHITE} strokeOpacity={0.7} strokeWidth={1} vectorEffect="non-scaling-stroke" />
          )}
        </g>
      </svg>

      {/* ring labels, at the end of each ring's top edge */}
      {Object.entries(RINGS).map(([item, m]) => {
        const r = ringRect(sat.pad_xy, hw, m);
        return (
          <span key={item} className={`pointer-events-none absolute -translate-x-full -translate-y-full pb-0.5 ${ON_IMAGE}`}
            style={{ left: pctOf(r.x + r.w - r.rx), top: pctOf(r.y), opacity: progress > 0.05 ? 1 : 0 }}>
            <span className="num">{m}</span> {d.ui.metres}
          </span>
        );
      })}

      {shown.map(({ p, ks, st }) => {
        const deciding = st !== "passes";
        const hl = ks.some((k) => highlight?.obstacles.has(k));
        const dim = highlight && highlight.obstacles.size > 0 && !hl;
        const lines = ks.map((k) => dotLines(site.findings.obstacles[k], ROTOR_M[site.aircraft] ?? 1, d));
        return (
          <Tooltip key={ks.join("-")}>
            <TooltipTrigger asChild>
              <button type="button" aria-label={lines.map((l) => `${l.kind}. ${l.height}. ${l.where}. ${l.result}`).join(" ")}
                className={cn("absolute grid size-5 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full outline-none focus-visible:ring-2 focus-visible:ring-white",
                  "animate-in fade-in-0 zoom-in-75 duration-300 motion-reduce:animate-none", dim && "opacity-50")}
                style={{ left: pctOf(p[0]), top: pctOf(p[1]) }}>
                <span className={cn("rounded-full", deciding ? "size-2.5 ring-2 ring-white shadow-sm" : "size-2 bg-neutral-200 ring-1 ring-neutral-700")}
                  style={deciding ? { background: stColor(st), boxShadow: hl ? `0 0 0 5px color-mix(in oklab, ${stColor(st)} 45%, transparent)` : undefined } : undefined} />
              </button>
            </TooltipTrigger>
            <TooltipContent side="top" className="max-w-72">
              <div className="flex flex-col gap-2 py-0.5">
                {lines.map((l, i) => (
                  <div key={i} className="flex flex-col gap-0.5">
                    <span className="font-medium first-letter:uppercase">{l.kind}</span>
                    <span className="opacity-75">{l.height}</span>
                    <span className="opacity-75">{l.where}</span>
                    <span className="mt-0.5 flex items-center gap-1.5">
                      <StatusDot status={l.status} />
                      {l.result}
                      {l.status !== "passes" && <><ArrowRight className="size-3 rtl:rotate-180" aria-hidden /> {d.status[l.status]}</>}
                    </span>
                  </div>
                ))}
              </div>
            </TooltipContent>
          </Tooltip>
        );
      })}

      {/* labels of the focused item's obstacles */}
      {labels.map(({ p, k }) => (
        <span key={k} className={`pointer-events-none absolute -translate-y-1/2 whitespace-nowrap ${chip}`}
          style={p[0] < 600 ? { left: `calc(${pctOf(p[0])} + 16px)`, top: pctOf(p[1]) } : { right: `calc(${pctOf(VB - p[0])} + 16px)`, top: pctOf(p[1]) }}>
          {obstacleText(site.findings.obstacles[k], d)}
        </span>
      ))}

      <div aria-hidden className={`absolute end-3 top-3 flex flex-col items-center leading-4 ${chip} px-1.5`}>
        <span>↑</span><span className="font-medium">{d.ui.north}</span>
      </div>
      <div className={`absolute end-3 bottom-3 ${chip}`} style={{ width: `calc(${pctOf(scale.vb)} + 1.25rem)` }}>
        <div className="h-1.5 border-x-2 border-b-2 border-foreground" />
        <div className="num mt-0.5 text-center">{scale.m} {d.ui.metres}</div>
      </div>
    </div>
  );
}

/** Beside the map: what was mapped, how to read the map, sightings with no map position, and the data sources. */
export function MapKey({ site, progress }: { site: Site; progress: number }) {
  const { d } = useLang();
  const f = site.findings;
  const count = (n: number) => <span className="num font-medium text-foreground">{Math.round(n * progress)}</span>;
  const video = f.obstacles.filter(isVideo);
  const onMap = f.obstacles.filter((o) => o.xy).length;
  const swatch = "flex h-4 w-[18px] shrink-0 items-center justify-center";
  const row = "flex items-start gap-2.5";
  return (
    <div className="flex flex-col gap-5 text-xs text-muted-foreground">
      <section className="flex flex-col gap-1">
        <span className="text-sm">{count(f.counts.obstacles_total)} {d.ui.obstaclesMapped}</span>
        <span className="text-sm">{count(f.counts.within_300)} {d.ui.within300}</span>
        <span>{fill(d.ui.shownOnMap, { n: ltr(onMap) })}</span>
        {site.touchdown.moved && <span>{d.ui.moved} {ltr(site.touchdown.moved.m)} {d.ui.metres} {tr(d.dirs, site.touchdown.moved.dir)}</span>}
      </section>

      <section className="flex flex-col gap-2" aria-label={d.ui.legend}>
        <h3 className="text-sm font-medium text-foreground">{d.ui.legend}</h3>
        <div className={row}><span aria-hidden className={swatch}><span className="size-3.5 rounded-[2px] border-[1.5px] border-foreground/60 bg-foreground/10" /></span>{d.ui.legendPad}</div>
        {[d.ui.legendRing10, d.ui.legendRing50, d.ui.legendRing300].map((t) => (
          <div key={t} className={row}><span aria-hidden className={swatch}><span className="size-3.5 rounded-[5px] border-[1.5px] border-dashed border-foreground/50" /></span>{t}</div>
        ))}
        <div className={row}>
          <span aria-hidden className={cn(swatch, "gap-0.5")}>
            {["fails", "probably_fails"].map((s) => <span key={s} className="size-2 rounded-full" style={{ background: stColor(s) }} />)}
          </span>
          {d.ui.legendDeciding}
        </div>
        <div className={row}><span aria-hidden className={swatch}><span className="size-2 rounded-full bg-neutral-200 ring-1 ring-neutral-700" /></span>{d.ui.legendClear}</div>
        <p>{d.ui.legendHover}</p>
      </section>

      {video.length > 0 && (
        <section className="flex flex-col gap-1.5">
          <h3 className="text-sm font-medium text-foreground">{d.ui.videoOnly}</h3>
          <ul className="flex flex-col gap-1">{video.map((o, i) => <li key={i}>{obstacleText(o, d)}</li>)}</ul>
        </section>
      )}

      <section className="flex flex-col gap-2" aria-label={d.ui.dataSources}>
        <h3 className="text-sm font-medium text-foreground">{d.ui.dataSources}</h3>
        {Object.entries(f.layers).map(([k, ok]) => {
          const name = tr(d.sourceName, k);
          return ok ? (
            <div key={k} className={row}><Check className="mt-px size-3.5 shrink-0 text-foreground" aria-hidden /><span className="text-foreground">{name}</span></div>
          ) : (
            <Tooltip key={k}>
              <TooltipTrigger asChild>
                <button type="button" className={cn(row, "rounded-sm text-start outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50")}>
                  <CircleSlash className="mt-px size-3.5 shrink-0" aria-hidden />
                  <span>
                    <span className="text-foreground">{name}</span>: <span className="underline decoration-dotted underline-offset-2">{tr(d.sourceOff, k)}</span>
                  </span>
                </button>
              </TooltipTrigger>
              <TooltipContent side="bottom" className="max-w-64">{tr(d.sourceWhy, k)}</TooltipContent>
            </Tooltip>
          );
        })}
      </section>
    </div>
  );
}
