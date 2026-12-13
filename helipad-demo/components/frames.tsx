"use client";
// Video keyframes and the model's answers: a row of keyframe cards and the selected one in full, with every option of
// all 9 questions and its probability. During the analysis the selection follows the keyframe being read.
import { motion } from "motion/react";
import { useState } from "react";
import { useLang } from "@/components/lang";
import { neutral, ProbBar, ProbLegend } from "@/components/prob-bar";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { ltr, tr } from "@/lib/i18n";
import { NULL_OPTION, ordered, QUESTION_OPTIONS, QUESTIONS, type Frame, type Question } from "@/lib/protocol";

export function Frames({ frames, done, active }: { frames: Frame[]; done: number; active: number }) {
  const { d } = useLang();
  const [picked, setPicked] = useState(0);
  const i = active >= 0 ? active : Math.min(picked, Math.max(0, done - 1));
  const f = frames[i];
  const time = (f: Frame) => `${ltr(f.t.toFixed(1))} ${d.ui.seconds}`;
  const questions = [...QUESTIONS.filter((q) => q in f.answers), ...Object.keys(f.answers).filter((q) => !(QUESTIONS as readonly string[]).includes(q))];
  return (
    <div className="flex flex-col gap-4">
      <ToggleGroup type="single" value={String(i)} onValueChange={(v) => v && setPicked(Number(v))} spacing={2}
        aria-label={d.ui.video} className="grid w-full grid-cols-6">
        {frames.map((fr, j) => (
          <ToggleGroupItem key={fr.image} value={String(j)} disabled={j >= done}
            className="h-auto flex-col items-stretch gap-1.5 rounded-lg border p-1.5 data-[state=on]:border-foreground/40 data-[state=on]:bg-accent">
            {j < done ? (
              // eslint-disable-next-line @next/next/no-img-element -- served from the data dir by /data
              <img src={`/data/${fr.image}`} alt="" className="aspect-[4/3] w-full rounded-md object-cover" />
            ) : (
              <Skeleton className="aspect-[4/3] w-full rounded-md" />
            )}
            <span className="text-xs text-muted-foreground">{time(fr)}</span>
          </ToggleGroupItem>
        ))}
      </ToggleGroup>

      <Card>
        <CardHeader>
          <CardTitle>{d.ui.frameAt} {time(f)}</CardTitle>
        </CardHeader>
        <CardContent className="grid grid-cols-[13rem_1fr] gap-6">
          {/* eslint-disable-next-line @next/next/no-img-element -- served from the data dir by /data */}
          <img src={`/data/${f.image}`} alt={`${d.ui.frameAt} ${time(f)}`} className="aspect-[9/16] w-full rounded-lg border object-cover" />
          <div className="columns-2 gap-x-8">
            {questions.map((q, j) => {
              const entries = ordered(f.answers[q], [...(QUESTION_OPTIONS[q as Question] ?? []), NULL_OPTION]);
              const top = entries.reduce((a, b) => (b[1] > a[1] ? b : a))[0];
              const ready = i < done;
              return (
                <div key={q} className="mb-5 flex break-inside-avoid flex-col gap-1.5">
                  <div className="text-sm font-medium">{tr(d.questions, q)}</div>
                  {ready ? (
                    <motion.div className="flex flex-col gap-1.5" initial={active === i ? { opacity: 0 } : false} animate={{ opacity: 1 }}
                      transition={{ duration: 0.2, delay: active === i ? j * 0.03 : 0 }}>
                      <ProbBar size="sm" entries={entries} names={d.options} label={tr(d.questions, q)} color={neutral} />
                      <ProbLegend entries={entries} names={d.options} top={top} color={neutral} />
                    </motion.div>
                  ) : (
                    <div className="flex flex-col gap-2 pt-0.5">
                      <Skeleton className="h-1.5 w-full" />
                      <Skeleton className="h-3 w-2/3" />
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
