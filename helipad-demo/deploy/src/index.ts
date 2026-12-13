// typical-helipad.ozlabs.ai: a shared-password login in front of the static helipad desk (../out, npm run build:static).
export interface Env {
  ASSETS: { fetch(req: Request): Promise<Response> };
  DEMO_PASSWORD: string; // wrangler secret put DEMO_PASSWORD
}

const COOKIE = "helipad_session";
const enc = new TextEncoder();

async function hmac(secret: string, value: string): Promise<string> {
  const key = await crypto.subtle.importKey("raw", enc.encode(secret), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  const sig = await crypto.subtle.sign("HMAC", key, enc.encode(value));
  return [...new Uint8Array(sig)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/** Constant time: compares SHA-256 digests, so both sides are 32 bytes whatever the inputs. */
export async function sameSecret(a: string, b: string): Promise<boolean> {
  const [x, y] = await Promise.all([a, b].map(async (s) => new Uint8Array(await crypto.subtle.digest("SHA-256", enc.encode(s)))));
  let diff = 0;
  for (let i = 0; i < x.length; i++) diff |= x[i] ^ y[i];
  return diff === 0;
}

const cookie = (req: Request, name: string) =>
  (req.headers.get("Cookie") || "").split(/;\s*/).find((c) => c.startsWith(`${name}=`))?.slice(name.length + 1);

async function signedIn(req: Request, env: Env): Promise<boolean> {
  const [sid, sig] = (cookie(req, COOKIE) || "").split(".");
  return !!sid && !!sig && (await sameSecret(sig, await hmac(env.DEMO_PASSWORD, sid)));
}

// Plain shadcn look (Card, Label, Input, Button; neutral theme, light) and the desk's EN/HE copy; the language is the desk's own `lang` cookie.
const T = {
  en: { title: "Landing zone inspection", sub: "Enter the demo password.", password: "Password", enter: "Sign in", wrong: "Wrong password.", other: "he", otherLabel: "עברית" },
  he: { title: "בדיקת מנחתים", sub: "הזינו את סיסמת ההדגמה.", password: "סיסמה", enter: "כניסה", wrong: "סיסמה שגויה.", other: "en", otherLabel: "English" },
} as const;
type Lang = keyof typeof T;

function loginPage(lang: Lang, wrong = false, status = 200, setLang = false): Response {
  const t = T[lang];
  const headers = new Headers({ "content-type": "text/html; charset=utf-8", "cache-control": "no-store", "x-robots-tag": "noindex" });
  if (setLang) headers.set("Set-Cookie", `lang=${lang}; Path=/; Max-Age=31536000; SameSite=Lax`); // read by the desk too
  return new Response(
    `<!doctype html><html lang="${lang}" dir="${lang === "he" ? "rtl" : "ltr"}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex"><title>${t.title}</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; min-height: 100dvh; display: grid; place-items: center; padding: 1.5rem; background: #fafafa; color: #0a0a0a;
    font: 14px/1.5 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Arial, sans-serif; -webkit-font-smoothing: antialiased; }
  .card { width: 100%; max-width: 24rem; display: grid; gap: 1.5rem; padding: 1.5rem; background: #fff; border: 1px solid #e5e5e5;
    border-radius: .75rem; box-shadow: 0 1px 2px rgb(0 0 0 / .05); }
  h1 { margin: 0; font-size: 1rem; font-weight: 600; line-height: 1.25; }
  .sub { margin: .375rem 0 0; color: #737373; }
  form { display: grid; gap: .75rem; }
  label { font-weight: 500; line-height: 1; }
  input { height: 2.25rem; width: 100%; padding: 0 .75rem; font: inherit; color: inherit; background: #fff; border: 1px solid #e5e5e5;
    border-radius: .5rem; box-shadow: 0 1px 2px rgb(0 0 0 / .05); outline: none; }
  input:focus-visible { border-color: #a1a1a1; box-shadow: 0 0 0 3px rgb(161 161 161 / .5); }
  input[aria-invalid="true"] { border-color: #e7000b; }
  button { height: 2.25rem; font: inherit; font-weight: 500; color: #fafafa; background: #171717; border: 0; border-radius: .5rem; cursor: pointer; }
  button:hover { background: #262626; }
  button:focus-visible, a:focus-visible { outline: none; box-shadow: 0 0 0 3px rgb(161 161 161 / .5); }
  .err { margin: 0; min-height: 1.25rem; color: #e7000b; }
  a { position: fixed; top: 1rem; inset-inline-end: 1rem; height: 2rem; display: inline-flex; align-items: center; padding: 0 .75rem;
    color: inherit; text-decoration: none; font-weight: 500; font-size: .8125rem; background: #fff; border: 1px solid #e5e5e5; border-radius: .5rem; }
  a:hover { background: #f5f5f5; }
</style></head><body>
<a href="/login?lang=${t.other}" lang="${t.other}">${t.otherLabel}</a>
<main class="card"><div><h1>${t.title}</h1><p class="sub">${t.sub}</p></div>
<form method="post" action="/login"><label for="pw">${t.password}</label>
<input id="pw" type="password" name="password" autofocus required autocomplete="current-password"${wrong ? ' aria-invalid="true" aria-describedby="err"' : ""}>
<p class="err" id="err" role="alert">${wrong ? t.wrong : ""}</p>
<button type="submit">${t.enter}</button></form></main></body></html>`,
    { status, headers },
  );
}

const worker = {
  async fetch(req: Request, env: Env): Promise<Response> {
    if (!env.DEMO_PASSWORD) return new Response("Not configured.", { status: 503 }); // never open without a password
    const url = new URL(req.url);
    const asked = url.searchParams.get("lang");
    const lang: Lang = asked === "he" || asked === "en" ? asked : cookie(req, "lang") === "he" ? "he" : "en";
    if (url.pathname === "/login" && req.method === "POST") {
      const form = await req.formData().catch(() => null);
      if (!(await sameSecret(String(form?.get("password") ?? ""), env.DEMO_PASSWORD))) return loginPage(lang, true, 401);
      const sid = crypto.randomUUID();
      return new Response(null, {
        status: 303,
        headers: { Location: "/", "Set-Cookie": `${COOKIE}=${sid}.${await hmac(env.DEMO_PASSWORD, sid)}; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=43200` },
      });
    }
    if (!(await signedIn(req, env))) {
      // images and the desk's navigation payloads get a bare 401 (Next then reloads the page, which shows the login)
      return url.pathname.startsWith("/data/") || url.pathname.startsWith("/_next/") || url.pathname.endsWith(".txt")
        ? new Response("unauthorized", { status: 401 })
        : loginPage(lang, false, 200, !!asked);
    }
    if (url.pathname === "/login") return Response.redirect(new URL("/", url).toString(), 303);
    return env.ASSETS.fetch(req);
  },
};

export default worker;
