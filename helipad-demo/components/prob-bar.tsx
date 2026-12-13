"use client";
// A stacked probability bar (one segment per option, sized by its probability) and its legend.
// Every option is listed with its number, never only the top one.
import { motion } from "motion/react";
import { useLang } from "@/components/lang";
import { stColor, useReduceMotion } from "@/components/status";
import { pct, probsSentence } from "@/lib/describe";
import { tr } from "@/lib/i18n";
import { cn } from "@/lib/utils";

type Color = (option: string, i: number) => string;
type Props = {
  entries: [string, number][];
  names: Record<string, string>;
  label: string;
  /** status colour per option; frame answers use neutral shades */
  color?: Color;
  size?: "sm" | "md" | "lg";
  className?: string;
};

// shades of the text colour, so frame answers read in light and dark alike
const SHADES = [80, 50, 32, 20, 13, 8];
export const neutral: Color = (_, i) => `color-mix(in oklab, var(--foreground) ${SHADES[i % SHADES.length]}%, transparent)`;

export function ProbBar({ entries, names, label, color = stColor, size = "md", className }: Props) {
  const { lang } = useLang();
  const reduce = useReduceMotion();
  const shown = entries.map((e, i) => [...e, i] as const).filter(([, p]) => p > 0);
  return (
    <motion.ul
      role="img"
      aria-label={`${label}: ${probsSentence(entries, names)}`}
      className={cn("flex w-full gap-0.5", size === "sm" ? "h-1.5" : size === "md" ? "h-2" : "h-3", className)}
      initial={reduce ? false : { clipPath: lang === "he" ? "inset(0 0 0 100%)" : "inset(0 100% 0 0)" }}
      animate={{ clipPath: "inset(0 0% 0 0%)" }}
      transition={{ duration: 0.5, ease: [0.23, 1, 0.32, 1] }}
    >
      {shown.map(([k, p, i]) => (
        <li key={k} className="h-full min-w-0.5 rounded-[2px] first:rounded-s-full last:rounded-e-full"
          style={{ flexGrow: p, flexBasis: 0, background: color(k, i) }} />
      ))}
    </motion.ul>
  );
}

/** Every option with its percentage, in the bar's order; the reported one in the text colour. */
export function ProbLegend({ entries, names, top, color = stColor, stacked, className }: {
  entries: [string, number][]; names: Record<string, string>; top?: string; color?: Color; stacked?: boolean; className?: string;
}) {
  return (
    <ul aria-hidden className={cn(stacked ? "flex flex-col gap-1 text-sm" : "flex flex-wrap gap-x-3 gap-y-0.5 text-xs",
      "text-muted-foreground", className)}>
      {entries.map(([k, p], i) => (
        <li key={k} className={cn("flex items-center gap-1.5", stacked && "justify-between", k === top && "font-medium text-foreground")}>
          <span className="flex items-center gap-1.5">
            <span className="inline-block size-1.5 shrink-0 rounded-full" style={{ background: color(k, i) }} />
            {tr(names, k)}
          </span>
          <span className="num">{pct(p)}%</span>
        </li>
      ))}
    </ul>
  );
}
