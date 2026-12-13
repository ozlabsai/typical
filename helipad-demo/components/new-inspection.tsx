"use client";
// New inspection: a pin and a video, in a sheet. Live mode is not wired yet, so the form says so plainly and produces no result.
import { MapPin } from "lucide-react";
import { useState } from "react";
import { useLang } from "@/components/lang";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Sheet, SheetContent, SheetDescription, SheetFooter, SheetHeader, SheetTitle, SheetTrigger } from "@/components/ui/sheet";

export function NewInspection({ children }: { children: React.ReactNode }) {
  const { d, lang } = useLang();
  const [pin, setPin] = useState<[number, number] | null>(null);
  return (
    <Sheet>
      <SheetTrigger asChild>{children}</SheetTrigger>
      <SheetContent side={lang === "he" ? "left" : "right"} className="sm:max-w-md">
        <SheetHeader>
          <SheetTitle className="flex items-center gap-2">
            {d.ui.newTitle} <Badge variant="secondary">{d.ui.comingSoon}</Badge>
          </SheetTitle>
          <SheetDescription>{d.ui.newLead}</SheetDescription>
        </SheetHeader>
        <form id="new-inspection" className="flex flex-col gap-6 px-4" onSubmit={(e) => e.preventDefault()}>
          <fieldset className="flex flex-col gap-3">
            <legend className="mb-3 text-sm font-medium">{d.ui.pin}</legend>
            <button type="button" aria-label={d.ui.pin} dir="ltr"
              onClick={(e) => {
                const r = e.currentTarget.getBoundingClientRect();
                setPin([(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]);
              }}
              className="relative aspect-video w-full cursor-crosshair overflow-hidden rounded-lg border bg-muted bg-[size:24px_24px] bg-[linear-gradient(to_right,var(--border)_1px,transparent_1px),linear-gradient(to_bottom,var(--border)_1px,transparent_1px)] outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50">
              {pin && (
                <MapPin aria-hidden className="absolute size-6 -translate-x-1/2 -translate-y-full fill-background text-foreground"
                  style={{ left: `${pin[0] * 100}%`, top: `${pin[1] * 100}%` }} />
              )}
            </button>
            <div className="grid grid-cols-2 gap-3">
              <div className="flex flex-col gap-2">
                <Label htmlFor="lat">{d.ui.lat}</Label>
                <Input id="lat" inputMode="decimal" dir="ltr" className="num" />
              </div>
              <div className="flex flex-col gap-2">
                <Label htmlFor="lon">{d.ui.lon}</Label>
                <Input id="lon" inputMode="decimal" dir="ltr" className="num" />
              </div>
            </div>
          </fieldset>
          <div className="flex flex-col gap-2">
            <Label htmlFor="video">{d.ui.videoFile}</Label>
            <Input id="video" type="file" accept="video/*" />
          </div>
        </form>
        <SheetFooter>
          <Button type="submit" form="new-inspection" disabled aria-describedby="live-soon">{d.ui.start}</Button>
          <p id="live-soon" className="text-center text-xs text-muted-foreground">{d.ui.liveSoon}</p>
        </SheetFooter>
      </SheetContent>
    </Sheet>
  );
}
