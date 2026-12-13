import type { Metadata } from "next";
import { Geist, Noto_Sans_Hebrew } from "next/font/google";
import { ThemeProvider } from "next-themes";
import { Suspense } from "react";
import { LangProvider } from "@/components/lang";
import { TooltipProvider } from "@/components/ui/tooltip";
import "./globals.css";

const geist = Geist({ subsets: ["latin"], variable: "--font-geist" });
const hebrew = Noto_Sans_Hebrew({ subsets: ["hebrew"], variable: "--font-hebrew" });

export const metadata: Metadata = {
  title: "Landing zone inspection",
  description: "Helicopter landing zones checked against the inspection protocol.",
};

// The language is a cookie read in the browser, so the same layout serves `next dev` and the static export.
// Before first paint this sets lang/dir and, for Hebrew, hides the page until LangProvider has switched to it (no English flash).
const LANG_BOOT = `if(document.cookie.split("; ").includes("lang=he")){var e=document.documentElement;e.lang="he";e.dir="rtl";e.style.visibility="hidden"}`;

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" dir="ltr" suppressHydrationWarning className={`${geist.variable} ${hebrew.variable} antialiased`}>
      <head>
        <script dangerouslySetInnerHTML={{ __html: LANG_BOOT }} />
      </head>
      <body>
        <ThemeProvider attribute="class" defaultTheme="light" enableSystem={false} disableTransitionOnChange>
          <LangProvider>
            <TooltipProvider>
              <Suspense>{children}</Suspense>
            </TooltipProvider>
          </LangProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
