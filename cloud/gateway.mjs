// TLS terminates at the provider's HTTPS proxy. Only this authenticated listener
// is exposed. The Toolkit HTTP listener and worker remain private.
import { createServer, request } from 'node:http';
import { createHash, timingSafeEqual } from 'node:crypto';
import { pathToFileURL } from 'node:url';

const DIGEST = value => createHash('sha256').update(value).digest();
const HOP = new Set(['connection', 'keep-alive', 'proxy-authenticate',
  'proxy-authorization', 'te', 'trailer', 'transfer-encoding', 'upgrade']);

function copyHeaders(input) {
  const listed = String(input.connection ?? '').toLowerCase().split(',').map(x => x.trim());
  return Object.fromEntries(Object.entries(input).filter(([key]) =>
    !HOP.has(key) && !listed.includes(key)));
}

function normalizedOrigin(value) {
  if (!value) return '';
  try { return new URL(value).origin; } catch { return ''; }
}

export function makeGateway({ password, publicOrigin = '', backendPort = 8675 }) {
  if (typeof password !== 'string' || password.length < 24 || /[\x00-\x1f\x7f]/.test(password)) {
    throw new Error('A THM UI password of at least 24 characters is required');
  }
  if (publicOrigin && (!/^https:\/\//.test(publicOrigin) ||
      normalizedOrigin(publicOrigin) !== publicOrigin)) {
    throw new Error('THM_PUBLIC_ORIGIN must be one HTTPS origin, with no trailing slash');
  }
  const expected = DIGEST('Basic ' + Buffer.from('thm:' + password, 'utf8').toString('base64'));
  const app = createServer((incoming, outgoing) => {
    const reply = (status, message, headers = {}) => {
      outgoing.writeHead(status, { 'Content-Type': 'text/plain; charset=utf-8',
        'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff', ...headers });
      outgoing.end(message + '\n');
    };
    if (incoming.url === '/healthz' && incoming.method === 'GET') {
      // Liveness only: no data, dependency state or application route.
      return reply(200, 'THM gateway alive');
    }
    const provided = String(incoming.headers.authorization ?? '');
    if (!timingSafeEqual(DIGEST(provided), expected)) {
      return reply(401, 'Sign in to THM Kohaku Toolkit',
        { 'WWW-Authenticate': 'Basic realm="THM Kohaku Toolkit", charset="UTF-8"' });
    }
    if (!incoming.url?.startsWith('/') || incoming.url.startsWith('//') || incoming.url.includes('\\')) {
      return reply(400, 'Invalid request path');
    }
    const site = incoming.headers['sec-fetch-site'];
    const origin = normalizedOrigin(incoming.headers.origin);
    const referer = normalizedOrigin(incoming.headers.referer);
    if (site === 'cross-site' ||
        (incoming.headers.origin && (!origin || (publicOrigin && origin !== publicOrigin)))) {
      return reply(403, 'Cross-origin request denied');
    }
    // Some existing UI actions use GET. Require same-origin evidence for every
    // application API request, not just POST, and never trust forwarded headers.
    let path;
    try {
      const decoded = decodeURIComponent(incoming.url.split('?')[0]);
      if (decoded.includes('\\') || decoded.startsWith('//') ||
          decoded.split('/').some(part => part === '.' || part === '..')) {
        return reply(400, 'Invalid request path');
      }
      path = new URL(decoded, 'http://internal.invalid').pathname;
    } catch { return reply(400, 'Invalid request path'); }
    if ((path.toLowerCase().startsWith('/api') || !['GET','HEAD'].includes(incoming.method)) &&
        !(site === 'same-origin' || (publicOrigin && (origin === publicOrigin || referer === publicOrigin)))) {
      return reply(403, 'Open the Toolkit in the same browser tab before using its API');
    }

    const headers = copyHeaders(incoming.headers);
    for (const key of Object.keys(headers)) {
      if (key === 'authorization' || key === 'forwarded' || key.startsWith('x-forwarded-')) {
        delete headers[key];
      }
    }
    if (publicOrigin) {
      headers.host = new URL(publicOrigin).host;
      headers['x-forwarded-proto'] = 'https';
    }
    const upstream = request({ hostname: '127.0.0.1', port: backendPort,
      path: incoming.url, method: incoming.method, headers }, response => {
      const safe = copyHeaders(response.headers);
      delete safe['access-control-allow-origin'];
      safe['cache-control'] = 'no-store';
      safe['x-content-type-options'] = 'nosniff';
      safe['x-frame-options'] = 'DENY';
      safe['referrer-policy'] = 'same-origin';
      outgoing.writeHead(response.statusCode ?? 502, safe);
      response.pipe(outgoing);
    });
    upstream.setTimeout(30 * 60 * 1000, () => upstream.destroy());
    upstream.on('error', () => {
      if (outgoing.headersSent) outgoing.destroy();
      else reply(502, 'Toolkit is starting or unavailable');
    });
    incoming.on('aborted', () => upstream.destroy());
    outgoing.on('close', () => { if (!outgoing.writableEnded) upstream.destroy(); });
    incoming.pipe(upstream);
  });
  app.headersTimeout = 30_000;
  app.requestTimeout = 30 * 60 * 1000;
  return app;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const pod = process.env.RUNPOD_POD_ID || '';
  if (pod && !/^[a-z0-9-]{1,64}$/i.test(pod)) throw new Error('Invalid Pod ID');
  const origin = process.env.THM_PUBLIC_ORIGIN ||
    (pod ? 'https://' + pod + '-8080.proxy.runpod.net' : '');
  const bind = process.env.THM_GATEWAY_BIND ?? '0.0.0.0';
  if (bind !== '127.0.0.1' && bind !== '0.0.0.0') {
    throw new Error('THM_GATEWAY_BIND must be 127.0.0.1 or 0.0.0.0');
  }
  makeGateway({ password: process.env.THM_UI_PASSWORD, publicOrigin: origin })
    .listen(8080, bind, () => console.log('THM authenticated gateway listening on 8080'));
}
