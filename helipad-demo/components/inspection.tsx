"use client";
// One site. The analysis plays on opening (map, video keyframes, the 11 protocol items, the verdict), each step a
// skeleton first and then its content, and settles on the result: the verdict card beside the evidence tabs.
import { Check, ClipboardList, Info, Loader2, Map as MapIcon, RotateCcw, UserRound, X } from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { Frames } from "@/components/frames";
import { ItemsTable } from "@/components/items-table";
import { useLang } from "@/components/lang";
import { ProbBar, ProbLegend } from "@/components/prob-bar";
import { type Highlight, MapKey, SatMap } from "@/components/sat-map";
import { FloorBadge, StatusBadge, StatusDot, useReduceMotion } from "@/components/status";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { agreesWithExpert, decidedBy } from "@/lib/describe";
import { ltr, tr } from "@/lib/i18n";
import { FAILING, type Item, ITEMS, ordered, RINGS, type Site, VERDICTS } from "@/lib/protocol";
import { framesDone, into, itemsDone, mapProgress, type Schedule, schedule, type Step, stepAt } from "@/lib/timeline";
import { cn } from "@/lib/utils";

const EASE = [0.23, 1, 0.32, 1] as const;
const reveal = { initial: { opacity: 0, transform: "translateY(4px)" }, animate: { opacity: 1, transform: "translateY(0px)" }, transition: { duration: 0.3, ease: EASE } };
const FADE = "animate-in fade-in-0 duration-300 ease-out motion-reduce:animate-none";

/** Milliseconds since the run started, ticking until `end`; reduced-motion users start at the end. */
function useClock(end: number) {
  const reduce = useReduceMotion();
  const [t, setT] = useState(0);
  useEffect(() => {
    if (reduce) return;
    const t0 = performance.now();
    let raf = 0;
    const tick = (now: number) => {
      const e = Math.max(0, Math.min(end, now - t0));
      setT(e);
      if (e < end) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [end, reduce]);
  return reduce ? end : t;
}

export function Inspection({ site }: { site: Site }) {
  const [run, setRun] = useState(0);
  return <Analysis key={`${site.id}-${run}`} site={site} onReplay={() => setRun((r) => r + 1)} />;
}

function Analysis({ site, onReplay }: { site: Site; onReplay: () => void }) {
  const { d, lang } = useLang();
  const frames = useMemo(() => [...(site.evidence.frames?.items ?? [])].sort((a, b) => a.t - b.t), [site]);
  const s = useMemo(() => schedule(frames.length), [frames.length]);
  const t = useClock(s.end);
  const step = stepAt(t, s);
  const [userTab, setUserTab] = useState<string | null>(null);
  const [focus, setFocus] = useState<Item | null>(null);
  const items = useMemo(() => ITEMS.map((id) => site.items.find((i) => i.id === id)).filter((i) => !!i), [site]);
  const verdictIn = into(t, s, "verdict") >= 0;
  const nFrames = framesDone(t, s, frames.length);
  const tab = userTab ?? (step === "map" ? "map" : step === "video" ? "video" : "protocol");

  const highlight = useMemo<Highlight | null>(() => {
    // the item picked from the verdict's "Decided by"; otherwise every dot shows in its own colour
    const pick = focus ? items.filter((i) => i.id === focus) : [];
    if (!pick.length) return null;
    const obstacles = new Map<number, string>();
    const labels = new Set<number>();
    for (const it of pick) {
      for (const k of it.findings) obstacles.set(k, it.status);
      // one label per item, on its nearest finding, so labels do not pile up
      const near = it.findings.filter((k) => site.findings.obstacles[k].xy).sort((a, b) => site.findings.obstacles[a].dist_m - site.findings.obstacles[b].dist_m)[0];
      if (near !== undefined) labels.add(near);
    }
    const ring = pick.length === 1 && pick[0].id in RINGS ? pick[0].id : null;
    return { obstacles, labels, ring, ringStatus: pick[0].status };
  }, [focus, items, site.findings.obstacles]);

  const showOnMap = (id: Item) => {
    setFocus(id);
    setUserTab("map");
  };

  return (
    <div className="flex flex-col gap-6 p-6">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight"><bdi>{site.name[lang] || site.name.en}</bdi></h1>
          <p className="text-sm text-muted-foreground">
            {d.ui.round} <span className="num">{site.round}</span>
            <span className="mx-2 text-border">|</span>
            {d.ui.aircraft} <span className="num">{site.aircraft}</span>
          </p>
        </div>
        <Stepper s={s} step={step} className="ms-auto" />
        <HowToRead />
        <Button variant="outline" size="sm" onClick={onReplay} className="active:scale-[0.97]">
          <RotateCcw aria-hidden /> {d.ui.replay}
        </Button>
      </div>

      <div className="grid grid-cols-[21rem_minmax(0,1fr)] items-start gap-6">
        <div className="flex flex-col gap-4">
          <VerdictCard site={site} shown={verdictIn} onShow={showOnMap} />
          <BeforeUse site={site} shown={verdictIn} />
          {site.expert && verdictIn && <Expert site={site} />}
        </div>

        <Tabs value={tab} onValueChange={setUserTab}>
          <TabsList>
            <TabsTrigger value="map">{d.ui.stepMap}</TabsTrigger>
            {frames.length > 0 && <TabsTrigger value="video">{d.ui.video}</TabsTrigger>}
            <TabsTrigger value="protocol">{d.ui.items}</TabsTrigger>
          </TabsList>
          <TabsContent value="map">
            <Card>
              <CardContent className="grid grid-cols-[minmax(0,1fr)_13rem] items-start gap-6">
                <div className="relative w-full max-w-[calc(100svh-17rem)]">
                  {into(t, s, "map") < 0 ? <Skeleton className="aspect-square w-full rounded-lg" /> : (
                    <motion.div {...reveal}>
                      <SatMap site={site} progress={mapProgress(t, s)} highlight={highlight} />
                    </motion.div>
                  )}
                  {focus && (
                    <div className="absolute start-3 top-3 flex items-center gap-2 rounded-md border bg-background/90 py-1 ps-2.5 pe-1 text-sm shadow-sm backdrop-blur-sm">
                      <StatusDot status={items.find((i) => i.id === focus)!.status} /> {tr(d.items, focus)}
                      <Button variant="ghost" size="icon-xs" aria-label={d.ui.showDeciding} onClick={() => setFocus(null)}><X aria-hidden /></Button>
                    </div>
                  )}
                </div>
                <MapKey site={site} progress={mapProgress(t, s)} />
              </CardContent>
            </Card>
          </TabsContent>
          {frames.length > 0 && (
            <TabsContent value="video">
              <Frames frames={frames} done={nFrames} active={step === "video" && nFrames > 0 ? nFrames - 1 : -1} />
            </TabsContent>
          )}
          <TabsContent value="protocol">
            <Card className="py-0">
              <ItemsTable site={site} items={items} done={itemsDone(t, s)} fade={FADE} />
            </Card>
          </TabsContent>
        </Tabs>
      </div>
    </div>
  );
}

const STEP_LABEL = { map: "stepMap", video: "stepFrames", protocol: "stepItems", verdict: "stepVerdict" } as const;

/** Map → Video → Protocol → Verdict, with the step playing now. */
function Stepper({ s, step, className }: { s: Schedule; step: Step | null; className?: string }) {
  const { d } = useLang();
  const cur = step === null ? s.steps.length : s.steps.indexOf(step);
  return (
    <div className={cn("flex items-center gap-3", className)}>
      <span className="sr-only" aria-live="polite">{step === null ? d.ui.analysisDone : `${d.ui.analyzing}: ${d.ui[STEP_LABEL[step]]}`}</span>
      <ol className="flex items-center gap-2 text-sm" aria-hidden>
        {s.steps.map((st, i) => (
          <li key={st} className="flex items-center gap-2">
            {i > 0 && <span className={cn("h-px w-5 bg-border", i <= cur && "bg-foreground/40")} />}
            <span className={cn("flex size-5 items-center justify-center rounded-full border text-[11px] font-medium transition-colors duration-200",
              i < cur && "border-primary bg-primary text-primary-foreground", i === cur && "border-foreground", i > cur && "text-muted-foreground")}>
              {i < cur ? <Check className="size-3" strokeWidth={3} /> : i === cur ? <Loader2 className="size-3 animate-spin" /> : <span className="num">{i + 1}</span>}
            </span>
            <span className={cn(i > cur && "text-muted-foreground", i === cur && "font-medium")}>{d.ui[STEP_LABEL[st]]}</span>
          </li>
        ))}
      </ol>
    </div>
  );
}

/** The focal point: the verdict, its full distribution, and the findings that decided it. */
function VerdictCard({ site, shown, onShow }: { site: Site; shown: boolean; onShow: (i: Item) => void }) {
  const { d } = useLang();
  const v = site.verdict;
  const entries = ordered(v.probs, VERDICTS);
  const deciding = v.deciding.filter((i) => FAILING.includes(site.items.find((x) => x.id === i)?.status ?? ""));
  return (
    <Card aria-live="polite">
      <CardHeader>
        <CardDescription>{d.ui.verdict}</CardDescription>
        {shown ? (
          <motion.div {...reveal}>
            <CardTitle className="flex items-center gap-2.5 text-3xl font-semibold tracking-tight">
              <StatusDot status={v.status} className="size-3" />
              {d.verdict[v.status]}
            </CardTitle>
            {v.floored && v.model_status && (
              <div className="mt-2">
                <FloorBadge modelLabel={d.verdict[v.model_status]} badge={d.ui.floorBadge} note={d.ui.floorNote} />
              </div>
            )}
          </motion.div>
        ) : <Skeleton className="my-1 h-8 w-44" />}
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        {shown ? (
          <motion.div {...reveal} className="flex flex-col gap-3">
            <ProbBar entries={entries} names={d.verdictOption} label={d.ui.verdict} size="lg" />
            <ProbLegend entries={entries} names={d.verdictOption} top={v.status} stacked />
          </motion.div>
        ) : (
          <div className="flex flex-col gap-3">
            <Skeleton className="h-3 w-full" />
            <div className="flex flex-col gap-2">{VERDICTS.map((k) => <Skeleton key={k} className="h-4" />)}</div>
          </div>
        )}
        <Separator />
        <div className="flex flex-col gap-1">
          <div className="text-sm text-muted-foreground">{d.ui.decidedBy}</div>
          {!shown ? (
            <div className="flex flex-col gap-2 pt-1"><Skeleton className="h-4 w-3/4" /><Skeleton className="h-3 w-1/2" /></div>
          ) : !deciding.length ? (
            <p className={cn("text-sm", FADE)}>{d.ui.noneFail}</p>
          ) : (
            <ul className={cn("-mx-2 flex flex-col", FADE)}>
              {deciding.map((id) => {
                const it = site.items.find((x) => x.id === id)!;
                const f = decidedBy(id, site, d);
                return (
                  <li key={id}>
                    <button type="button" onClick={() => onShow(id)} aria-label={`${tr(d.items, id)}: ${f.text}. ${d.ui.showOnMap}`}
                      className="group flex w-full items-start gap-2.5 rounded-md px-2 py-1.5 text-start transition-colors duration-150 outline-none hover:bg-muted focus-visible:ring-[3px] focus-visible:ring-ring/50">
                      <StatusDot status={it.status} className="mt-[7px]" />
                      <span className="min-w-0 flex-1">
                        <span className="block text-sm font-medium">{tr(d.items, id)}</span>
                        <span className="block text-xs text-muted-foreground">
                          {f.text}{f.more > 0 && <> (+{ltr(f.more)} {d.ui.more})</>}
                        </span>
                      </span>
                      <MapIcon className="mt-0.5 size-4 shrink-0 text-muted-foreground opacity-0 transition-opacity duration-150 group-hover:opacity-100 group-focus-visible:opacity-100" aria-hidden />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </CardContent>
    </Card>
  );
}

/** Conditions to meet and prep to do before the zone is used. */
function BeforeUse({ site, shown }: { site: Site; shown: boolean }) {
  const { d } = useLang();
  const rows = [...site.conditions.map((c) => ({ c, prep: false })), ...site.prep.map((c) => ({ c, prep: true }))];
  if (!rows.length) return null;
  return (
    <Card size="sm">
      <CardHeader>
        <CardTitle className="flex items-center gap-2"><ClipboardList className="size-4 text-muted-foreground" aria-hidden /> {d.ui.conditions}</CardTitle>
      </CardHeader>
      <CardContent>
        <ul className="flex flex-col gap-2">
          {rows.map(({ c, prep }) => (
            <li key={c} className="flex items-center gap-2.5 text-sm">
              {shown ? (
                <span className={cn("flex flex-1 items-center gap-2.5", FADE)}>
                  <span aria-hidden className="size-1.5 shrink-0 rounded-full bg-muted-foreground/50" />
                  <span className="flex-1">{prep ? tr(d.prep, c) : tr(d.conditions, c)}</span>
                  {prep && <StatusBadge status="prep">{d.ui.prep}</StatusBadge>}
                </span>
              ) : <Skeleton className="h-4 w-full" />}
            </li>
          ))}
        </ul>
      </CardContent>
    </Card>
  );
}

function Expert({ site }: { site: Site }) {
  const { d, lang } = useLang();
  const agrees = agreesWithExpert(site);
  const reason = site.expert!.reason[lang];
  return (
    <Alert className={FADE}>
      <UserRound aria-hidden />
      <AlertTitle className="flex items-center gap-2">
        {d.ui.expert}: {d.expertCall[site.expert!.call]}
        {agrees !== null && <Badge variant={agrees ? "secondary" : "outline"} className="ms-auto">{agrees ? d.ui.expertAgrees : d.ui.expertDiffers}</Badge>}
      </AlertTitle>
      {reason && <AlertDescription>{reason}</AlertDescription>}
    </Alert>
  );
}

/** Three lines on how the result is decided, in the page header. */
function HowToRead() {
  const { d } = useLang();
  return (
    <Popover>
      <PopoverTrigger asChild>
        <Button variant="ghost" size="sm" className="text-muted-foreground">
          <Info aria-hidden /> {d.ui.howToRead}
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-96">
        <ul className="flex flex-col gap-2.5 text-sm">
          {[d.ui.howVerdict, d.ui.howProbably, d.ui.howRule].map((t) => {
            const [head, ...rest] = t.split(": ");
            return <li key={t}><span className="font-medium">{head}:</span> <span className="text-muted-foreground">{rest.join(": ")}</span></li>;
          })}
        </ul>
      </PopoverContent>
    </Popover>
  );
}
