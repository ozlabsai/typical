// Private demo. Authenticate every request, including the model, before serving assets.
const encoder = new TextEncoder()
const cookie = '__Host-signal'
const lifetime = 12 * 3600

async function sign(password, value) {
  const key = await crypto.subtle.importKey(
    'raw',
    encoder.encode(password),
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    ['sign'],
  )
  const mac = await crypto.subtle.sign('HMAC', key, encoder.encode(value))
  return btoa(String.fromCharCode(...new Uint8Array(mac)))
}

function login(he, wrong = false) {
  return new Response(
    `<!DOCTYPE html><html lang="${he ? 'he' : 'en'}" dir="${he ? 'rtl' : 'ltr'}">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Signal · Oz Labs</title>
<style>
*{box-sizing:border-box}body{display:grid;place-items:center;margin:0;padding:20px;min-height:100dvh;background:#f5f6f5;color:#242628;font:15px system-ui}
form{width:min(100%,360px);display:grid;gap:14px;padding:32px;border:1px solid #dddfe1;border-radius:16px;background:white;box-shadow:0 4px 20px #17242908}
h1{margin:0;font-size:24px;letter-spacing:-.04em}small{color:#62676b}input,button{border:1px solid #d7dadd;border-radius:9px;padding:12px;font:inherit}button{color:white;background:#242628;cursor:pointer}a{position:absolute;top:24px;inset-inline-end:24px;color:inherit}strong{color:#ad361c}svg{vertical-align:-4px;margin-inline-end:8px}
</style>
<a href="/?lang=${he ? 'en' : 'he'}">${he ? 'English' : 'עברית'}</a>
<form method="post"><h1><svg width="26" height="26" viewBox="0 0 26 26" stroke="#e05430" stroke-width="2.6" fill="none" stroke-linecap="round"><circle cx="13" cy="13" r="2" fill="#e05430"/><path d="M8 8a7 7 0 0 0 0 10M18 8a7 7 0 0 1 0 10M5 5a11 11 0 0 0 0 16M21 5a11 11 0 0 1 0 16"/></svg>Signal</h1>
<small>${he ? 'הדמיית מוקד אירועים · נתונים בדיוניים' : 'Incident desk simulation · Fictional data'}</small>
<label for="pw">${he ? 'סיסמת הדגמה' : 'Demo password'}</label>
<input id="pw" name="password" type="password" autofocus required autocomplete="current-password">
${wrong ? '<strong role="alert">' + (he ? 'סיסמה שגויה' : 'Incorrect password') + '</strong>' : ''}
<button>${he ? 'כניסה' : 'Sign in'}</button></form></html>`,
    {
      headers: {
        'Content-Type': 'text/html; charset=utf-8',
        'Cache-Control': 'no-store',
        'X-Robots-Tag': 'noindex',
      },
      status: wrong ? 401 : 200,
    },
  )
}

export default {
  async fetch(req, env) {
    const secret = env.DEMO_PASSWORD
    if (!secret) return new Response(null, { status: 503 })
    const url = new URL(req.url)
    const he = url.searchParams.get('lang') === 'he'
    const now = Math.floor(Date.now() / 1000)
    if (url.pathname === '/' && req.method === 'POST') {
      if (req.headers.get('origin') !== url.origin) return new Response(null, { status: 403 })
      const form = await req.formData().catch(() => null)
      const submitted = String(form?.get('password') ?? '')
      if ((await sign(secret, 'login:' + submitted)) !== (await sign(secret, 'login:' + secret)))
        return login(he, true)
      const expiry = String(now + lifetime)
      return new Response(null, {
        status: 303,
        headers: {
          Location: he ? '/#he' : '/',
          'Set-Cookie': `${cookie}=${expiry}.${await sign(
            secret,
            expiry,
          )}; Path=/; Secure; HttpOnly; SameSite=Lax; Max-Age=${lifetime}`,
          'Cache-Control': 'no-store',
        },
      })
    }
    const session = (req.headers.get('Cookie') ?? '').split(/;\s*/).find((x) => x.startsWith(cookie + '='))
    const [expiry, sig] = (session?.slice(cookie.length + 1) ?? '').split('.')
    if (!(Number(expiry) > now && sig === (await sign(secret, expiry))))
      return url.pathname === '/' ? login(he) : new Response(null, { status: 401 })
    const asset = await env.ASSETS.fetch(req)
    const headers = new Headers(asset.headers)
    const shard = url.pathname.startsWith('/model/') && url.searchParams.has('v')
    headers.set(
      'Cache-Control',
      asset.ok && shard ? 'private, max-age=2592000, immutable' : 'private, no-cache',
    )
    headers.set('X-Robots-Tag', 'noindex')
    return new Response(asset.body, { status: asset.status, headers })
  },
}
