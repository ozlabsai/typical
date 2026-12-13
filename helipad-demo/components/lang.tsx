"use client";
import { MotionConfig } from "motion/react";
import { Direction } from "radix-ui";
import { createContext, useContext, useLayoutEffect, useState } from "react";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { DICT, type Dict, type Lang } from "@/lib/i18n";

const Ctx = createContext<{ lang: Lang; d: Dict; setLang: (l: Lang) => void } | null>(null);

export function LangProvider({ children }: { children: React.ReactNode }) {
  const [lang, set] = useState<Lang>("en");
  const setLang = (l: Lang) => {
    set(l);
    document.cookie = `lang=${l}; path=/; max-age=31536000; samesite=lax`;
    document.documentElement.lang = l;
    document.documentElement.dir = l === "he" ? "rtl" : "ltr";
  };
  // The server renders English. For a Hebrew visitor (the cookie) the tree re-mounts in Hebrew right after hydration and
  // before paint (app/layout.tsx hides the page until then). Re-mounting, rather than updating the language, keeps
  // React from hydrating still-dehydrated Suspense content in Hebrew against English HTML (a hydration error).
  const [mount, setMount] = useState(0);
  useLayoutEffect(() => {
    if (document.cookie.split("; ").includes("lang=he")) {
      set("he"); // eslint-disable-line react-hooks/set-state-in-effect -- the cookie exists only in the browser
      setMount(1);
    }
    document.documentElement.style.visibility = "";
  }, []);
  const dir = lang === "he" ? "rtl" : "ltr";
  return (
    <Ctx.Provider value={{ lang, d: DICT[lang], setLang }}>
      <Direction.Provider dir={dir}>
        <MotionConfig key={mount} reducedMotion="user">{children}</MotionConfig>
      </Direction.Provider>
    </Ctx.Provider>
  );
}

export function useLang() {
  const c = useContext(Ctx);
  if (!c) throw new Error("useLang outside LangProvider");
  return c;
}

export function LangToggle() {
  const { lang, d, setLang } = useLang();
  return (
    <ToggleGroup type="single" size="sm" variant="outline" spacing={0} value={lang} aria-label={d.ui.language}
      onValueChange={(v) => v && setLang(v as Lang)}>
      <ToggleGroupItem value="en" lang="en" className="px-3">EN</ToggleGroupItem>
      <ToggleGroupItem value="he" lang="he" className="px-3">עב</ToggleGroupItem>
    </ToggleGroup>
  );
}
