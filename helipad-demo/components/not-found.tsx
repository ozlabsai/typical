"use client";
import { MapPinOff } from "lucide-react";
import Link from "next/link";
import { useLang } from "@/components/lang";
import { Button } from "@/components/ui/button";

/** An unknown site id, or (empty) a data dir with no sites yet. */
export function NotFound({ empty }: { empty?: boolean }) {
  const { d } = useLang();
  return (
    <div className="grid h-full place-content-center justify-items-center gap-3 p-8 text-center">
      <span className="flex size-10 items-center justify-center rounded-lg bg-muted"><MapPinOff className="size-5 text-muted-foreground" aria-hidden /></span>
      <p className="text-sm text-muted-foreground">{empty ? d.ui.noSites : d.ui.notFound}</p>
      {!empty && <Button variant="outline" size="sm" asChild><Link href="/">{d.ui.back}</Link></Button>}
    </div>
  );
}
