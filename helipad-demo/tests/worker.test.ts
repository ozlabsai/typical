import { describe, expect, it } from "vitest";
import worker, { sameSecret, type Env } from "@/deploy/src/index";

const env: Env = { DEMO_PASSWORD: "right horse battery", ASSETS: { fetch: async (r) => new Response(`asset ${new URL(r.url).pathname}`) } };
const BASE = "https://typical-helipad.example";
const get = (path: string, cookie?: string) => worker.fetch(new Request(BASE + path, { headers: cookie ? { Cookie: cookie } : {} }), env);
const login = (password: string) =>
  worker.fetch(new Request(`${BASE}/login`, { method: "POST", body: new URLSearchParams({ password }) }), env);

describe("password worker", () => {
  it("compares secrets in constant time and exactly", async () => {
    expect(await sameSecret("a", "a")).toBe(true);
    expect(await sameSecret("a", "b")).toBe(false);
    expect(await sameSecret("", "a")).toBe(false);
  });

  it("wrong password: 401 login page, no session cookie", async () => {
    const r = await login("wrong");
    expect(r.status).toBe(401);
    expect(r.headers.get("Set-Cookie")).toBeNull();
    expect(await r.text()).toContain("Wrong password.");
  });

  it("right password: an HttpOnly, Secure, SameSite=Lax session cookie, then the assets", async () => {
    const r = await login(env.DEMO_PASSWORD);
    expect(r.status).toBe(303);
    const set = r.headers.get("Set-Cookie")!;
    expect(set).toMatch(/^helipad_session=[^;]+\.[0-9a-f]{64}; /);
    for (const flag of ["HttpOnly", "Secure", "SameSite=Lax", "Path=/"]) expect(set).toContain(flag);
    const session = set.split(";")[0];
    expect(await (await get("/sites/S1", session)).text()).toBe("asset /sites/S1");
    expect(await (await get("/data/img/S1_sat.jpg", `lang=he; ${session}`)).text()).toBe("asset /data/img/S1_sat.jpg");
  });

  it("no or forged cookie: the login page, and a bare 401 for images and payloads", async () => {
    for (const c of [undefined, "helipad_session=abc.def", `helipad_session=${crypto.randomUUID()}.${"0".repeat(64)}`]) {
      const page = await get("/sites/S1", c);
      expect(page.status).toBe(200);
      expect(await page.text()).toContain('<form method="post" action="/login">');
      expect((await get("/data/img/S1_sat.jpg", c)).status).toBe(401);
      expect((await get("/sites/S1.txt", c)).status).toBe(401);
    }
  });

  it("speaks Hebrew from the desk's lang cookie or ?lang=", async () => {
    const he = await (await get("/", "lang=he")).text();
    expect(he).toContain('dir="rtl"');
    expect(he).toContain("בדיקת מנחתים");
    const r = await get("/login?lang=he");
    expect(r.headers.get("Set-Cookie")).toContain("lang=he");
    expect(await (await login("wrong")).text()).toContain('lang="en"');
  });

  it("never opens without a configured password", async () => {
    const r = await worker.fetch(new Request(BASE + "/"), { ...env, DEMO_PASSWORD: "" });
    expect(r.status).toBe(503);
  });
});
