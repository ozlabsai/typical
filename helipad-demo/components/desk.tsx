"use client";
// The app shell: the sites by round in a collapsible sidebar (on the right in Hebrew), and a header with the
// breadcrumb, the language toggle and the theme toggle.
import { Helicopter, MapPin, Moon, Plus, Sun } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useTheme } from "next-themes";
import { LangToggle, useLang } from "@/components/lang";
import { NewInspection } from "@/components/new-inspection";
import { StatusBadge } from "@/components/status";
import { Breadcrumb, BreadcrumbItem, BreadcrumbLink, BreadcrumbList, BreadcrumbPage, BreadcrumbSeparator } from "@/components/ui/breadcrumb";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import {
  Sidebar, SidebarContent, SidebarFooter, SidebarGroup, SidebarGroupLabel, SidebarHeader, SidebarInset, SidebarMenu,
  SidebarMenuBadge, SidebarMenuButton, SidebarMenuItem, SidebarProvider, SidebarTrigger,
} from "@/components/ui/sidebar";
import type { Index } from "@/lib/protocol";

export function Desk({ index, children }: { index: Index; children: React.ReactNode }) {
  const { d, lang } = useLang();
  const path = usePathname();
  const current = path.match(/^\/sites\/([^/]+)/)?.[1];
  const rounds = Map.groupBy(index.sites, (s) => s.round);
  return (
    <SidebarProvider>
      <Sidebar side={lang === "he" ? "right" : "left"} variant="inset" collapsible="icon">
        <SidebarHeader>
          <SidebarMenu>
            <SidebarMenuItem>
              <SidebarMenuButton size="lg" asChild>
                <Link href="/">
                  <span className="flex aspect-square size-8 items-center justify-center rounded-lg bg-sidebar-primary text-sidebar-primary-foreground">
                    <Helicopter className="size-4" aria-hidden />
                  </span>
                  <span className="truncate font-semibold">{d.ui.appTitle}</span>
                </Link>
              </SidebarMenuButton>
            </SidebarMenuItem>
            <SidebarMenuItem className="mt-1">
              <NewInspection>
                <SidebarMenuButton variant="outline" tooltip={d.ui.newInspection} className="bg-background">
                  <Plus aria-hidden /> <span>{d.ui.newInspection}</span>
                </SidebarMenuButton>
              </NewInspection>
            </SidebarMenuItem>
          </SidebarMenu>
        </SidebarHeader>
        <SidebarContent aria-label={d.ui.siteList}>
          {[...rounds].map(([round, sites]) => (
            <SidebarGroup key={round}>
              <SidebarGroupLabel className="gap-1">{d.ui.round} <span className="num">{round}</span></SidebarGroupLabel>
              <SidebarMenu>
                {sites.map((s) => (
                  <SidebarMenuItem key={s.id}>
                    <SidebarMenuButton asChild isActive={s.id === current} tooltip={`${s.id} · ${d.verdictOption[s.verdict]}`}>
                      <Link href={`/sites/${s.id}`} aria-current={s.id === current ? "page" : undefined}>
                        <MapPin aria-hidden /> <span className="num font-medium">{s.id}</span>
                      </Link>
                    </SidebarMenuButton>
                    <SidebarMenuBadge className="top-1.5!">
                      <StatusBadge status={s.verdict} className="font-normal">{d.verdictOption[s.verdict]}</StatusBadge>
                    </SidebarMenuBadge>
                  </SidebarMenuItem>
                ))}
              </SidebarMenu>
            </SidebarGroup>
          ))}
        </SidebarContent>
        <SidebarFooter className="group-data-[collapsible=icon]:hidden">
          <div className="rounded-md px-2 py-1.5 text-xs text-muted-foreground">
            <div className="truncate"><bdi>{index.model.name}</bdi></div>
            <div className="num truncate">{index.model.version}</div>
          </div>
        </SidebarFooter>
      </Sidebar>
      <SidebarInset className="h-[calc(100svh-1rem)] overflow-hidden">
        <header className="flex h-12 shrink-0 items-center gap-2 border-b px-4">
          <SidebarTrigger className="-ms-1" />
          <Separator orientation="vertical" className="me-2 data-[orientation=vertical]:h-4" />
          <Breadcrumb>
            <BreadcrumbList>
              <BreadcrumbItem>
                {current ? <BreadcrumbLink asChild><Link href="/">{d.ui.inspections}</Link></BreadcrumbLink> : <BreadcrumbPage>{d.ui.inspections}</BreadcrumbPage>}
              </BreadcrumbItem>
              {current && (
                <>
                  <BreadcrumbSeparator />
                  <BreadcrumbItem><BreadcrumbPage className="num">{current}</BreadcrumbPage></BreadcrumbItem>
                </>
              )}
            </BreadcrumbList>
          </Breadcrumb>
          <div className="ms-auto flex items-center gap-2">
            <LangToggle />
            <ThemeToggle label={d.ui.theme} />
          </div>
        </header>
        <div className="min-h-0 flex-1 overflow-y-auto">{children}</div>
      </SidebarInset>
    </SidebarProvider>
  );
}

function ThemeToggle({ label }: { label: string }) {
  const { resolvedTheme, setTheme } = useTheme();
  return (
    <Button variant="ghost" size="icon-sm" aria-label={label} onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}>
      <Sun className="dark:hidden" aria-hidden />
      <Moon className="hidden dark:block" aria-hidden />
    </Button>
  );
}
