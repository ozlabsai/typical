"use client";
import { useSyncExternalStore } from "react";
import { ShieldCheck } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

const RM = "(prefers-reduced-motion: reduce)";
/** prefers-reduced-motion, hydration-safe: the server and the first client render both say false. */
export function useReduceMotion() {
  return useSyncExternalStore(
    (cb) => {
      const m = matchMedia(RM);
      m.addEventListener("change", cb);
      return () => m.removeEventListener("change", cb);
    },
    () => matchMedia(RM).matches,
    () => false,
  );
}

/** Status colours live in CSS (--st-<status>) and are used in badges and bars only. */
export const stColor = (s: string) => `var(--st-${s}, var(--st-not_checked))`;

export function StatusDot({ status, className }: { status: string; className?: string }) {
  return <span aria-hidden className={cn("inline-block size-1.5 shrink-0 rounded-full", className)} style={{ background: stColor(status) }} />;
}

/** An outline badge tinted by its status. */
export function StatusBadge({ status, children, className }: { status: string; children: React.ReactNode; className?: string }) {
  const c = stColor(status);
  return (
    <Badge variant="outline" className={cn("gap-1.5 font-medium", className)}
      style={{ background: `color-mix(in oklab, ${c} 10%, transparent)`, borderColor: `color-mix(in oklab, ${c} 35%, transparent)` }}>
      <StatusDot status={status} />
      {children}
    </Badge>
  );
}

/** Shown where the protocol rule raised the model's call (the protocol floor). The model's own distribution stays as is. */
export function FloorBadge({ modelLabel, badge, note }: { modelLabel: string; badge: string; note: string }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Badge variant="outline" className="h-5 cursor-default gap-1 px-1.5 text-[11px] font-normal text-muted-foreground">
          <ShieldCheck className="size-3" aria-hidden />
          {badge}
        </Badge>
      </TooltipTrigger>
      <TooltipContent className="max-w-64">{note.replace("{model}", modelLabel)}</TooltipContent>
    </Tooltip>
  );
}
