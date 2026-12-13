"use client";
// The 11 protocol items: reported status, the full distribution (every option with its percentage) and the deciding
// finding. Hovering or focusing an item shows all its findings.
import { useLang } from "@/components/lang";
import { ProbBar, ProbLegend } from "@/components/prob-bar";
import { FloorBadge, StatusBadge } from "@/components/status";
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card";
import { Skeleton } from "@/components/ui/skeleton";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { evidence, obstacleText } from "@/lib/describe";
import { ltr, tr } from "@/lib/i18n";
import { ordered, type Site, type SiteItem, STATUSES } from "@/lib/protocol";
import { cn } from "@/lib/utils";

const SHOWN_FINDINGS = 6;

export function ItemsTable({ site, items, done, fade }: { site: Site; items: SiteItem[]; done: number; fade: string }) {
  const { d } = useLang();
  return (
    <Table className="table-fixed">
      <TableHeader>
        <TableRow className="hover:bg-transparent">
          <TableHead className="w-[22%] ps-4">{d.ui.colItem}</TableHead>
          <TableHead className="w-[16%]">{d.ui.colStatus}</TableHead>
          <TableHead className="w-[37%]">{d.ui.colDistribution}</TableHead>
          <TableHead className="pe-4">{d.ui.colFinding}</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {items.map((it, i) => {
          const name = tr(d.items, it.id);
          if (i >= done) {
            return (
              <TableRow key={it.id} className="hover:bg-transparent">
                <TableCell className="ps-4 align-top whitespace-normal">
                  <div className="font-medium text-muted-foreground">{name}</div>
                  <div className="text-xs text-muted-foreground">{tr(d.hints, it.id)}</div>
                </TableCell>
                <TableCell className="align-top"><Skeleton className="h-5 w-20 rounded-full" /></TableCell>
                <TableCell className="align-top"><Skeleton className="mt-1.5 h-2 w-full" /><Skeleton className="mt-2 h-3 w-3/4" /></TableCell>
                <TableCell className="pe-4 align-top"><Skeleton className="h-4 w-4/5" /></TableCell>
              </TableRow>
            );
          }
          const entries = ordered(it.probs, STATUSES);
          const ev = evidence(it.id, site, d);
          return (
            <TableRow key={it.id} className={fade}>
              <TableCell className="ps-4 align-top whitespace-normal">
                <HoverCard openDelay={150} closeDelay={50}>
                  <HoverCardTrigger asChild>
                    <button type="button" className="rounded-sm text-start font-medium underline decoration-muted-foreground/40 decoration-dotted underline-offset-4 outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50">
                      {name}
                    </button>
                  </HoverCardTrigger>
                  <HoverCardContent align="start" className="w-80">
                    <Findings site={site} item={it} />
                  </HoverCardContent>
                </HoverCard>
                <div className="text-xs text-muted-foreground">{tr(d.hints, it.id)}</div>
              </TableCell>
              <TableCell className="align-top">
                <div className="flex flex-wrap items-center gap-1.5">
                  <StatusBadge status={it.status}>{d.status[it.status]}</StatusBadge>
                  {it.floored && it.model_status && (
                    <FloorBadge modelLabel={d.status[it.model_status]} badge={d.ui.floorBadge} note={d.ui.floorNote} />
                  )}
                </div>
              </TableCell>
              <TableCell className="align-top whitespace-normal">
                <ProbBar className="mt-1.5" entries={entries} names={d.status} label={name} />
                <ProbLegend className="mt-1.5" entries={entries} names={d.status} top={it.status} />
              </TableCell>
              <TableCell className={cn("pe-4 align-top whitespace-normal", ev ? "text-foreground" : "text-muted-foreground")}>
                {ev ? <>{ev.text}{ev.more > 0 && <span className="text-muted-foreground"> (+{ltr(ev.more)} {d.ui.more})</span>}</> : "—"}
              </TableCell>
            </TableRow>
          );
        })}
      </TableBody>
    </Table>
  );
}

/** All the findings behind an item, nearest first; else the evidence that decided it. */
function Findings({ site, item }: { site: Site; item: SiteItem }) {
  const { d } = useLang();
  const obs = [...item.findings].map((k) => site.findings.obstacles[k]).sort((a, b) => a.dist_m - b.dist_m);
  const ev = evidence(item.id, site, d);
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center justify-between gap-2">
        <span className="font-medium">{tr(d.items, item.id)}</span>
        <StatusBadge status={item.status}>{d.status[item.status]}</StatusBadge>
      </div>
      <div className="text-xs text-muted-foreground">{d.ui.findings}</div>
      {obs.length ? (
        <ul className="flex list-disc flex-col gap-1 ps-4 text-sm">
          {obs.slice(0, SHOWN_FINDINGS).map((o, k) => <li key={k}>{obstacleText(o, d)}</li>)}
          {obs.length > SHOWN_FINDINGS && <li className="list-none text-muted-foreground">+{ltr(obs.length - SHOWN_FINDINGS)} {d.ui.more}</li>}
        </ul>
      ) : <p className="text-sm">{ev ? ev.text : d.ui.noFindings}</p>}
    </div>
  );
}
