import { createServer } from 'node:http';
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { makeGateway } from './gateway.mjs';

const listen = app => new Promise(resolve => app.listen(0, '127.0.0.1', () => resolve(app.address().port)));
const close = app => new Promise(resolve => app.close(resolve));
const password = 'test-password-using-only-fixtures';
const authorization = 'Basic ' + Buffer.from('thm:' + password).toString('base64');

test('refuses absent or weak app credential', () => {
  assert.throws(() => makeGateway({}), /password/);
  assert.throws(() => makeGateway({password: 'short'}), /password/);
});

test('protects pages and every API, streams uploads, strips gateway credentials', async () => {
  const backend = createServer((req, res) => {
    const chunks = [];
    req.on('data', chunk => chunks.push(chunk));
    req.on('end', () => {
      res.setHeader('access-control-allow-origin', '*');
      res.end(JSON.stringify({ method: req.method, url: req.url,
        authorization: req.headers.authorization ?? null,
        forwarded: req.headers['x-forwarded-for'] ?? null,
        body: Buffer.concat(chunks).toString() }));
    });
  });
  const port = await listen(backend);
  const origin = 'https://example-8080.proxy.runpod.net';
  const gate = makeGateway({ password, publicOrigin: origin, backendPort: port });
  const url = 'http://127.0.0.1:' + await listen(gate);
  try {
    assert.equal((await fetch(url + '/healthz')).status, 200);
    for (const path of ['/', '/jobs/new', '/api/files/asset', '/api/img/asset']) {
      const response = await fetch(url + path);
      assert.equal(response.status, 401);
      assert.match(response.headers.get('www-authenticate'), /^Basic/);
    }
    assert.equal((await fetch(url + '/jobs/new', {headers: {authorization}})).status, 200);
    const admin = '/api/queue/0/start';
    assert.equal((await fetch(url + admin, {headers: {authorization, 'sec-fetch-site': 'cross-site'}})).status, 403);
    assert.equal((await fetch(url + admin, {headers: {authorization}})).status, 403);
    assert.equal((await fetch(url + admin, {headers: {authorization, referer: origin + '/jobs'}})).status, 200);
    assert.equal((await fetch(url + '/api/jobs', {method: 'POST', body: '{}',
      headers: {authorization, origin:'https://untrusted.example'}})).status, 403);
    const res = await fetch(url + '/api/datasets/upload', {method: 'POST', body: 'synthetic bytes',
      headers: {authorization, origin, 'x-forwarded-for': '192.0.2.1'}});
    assert.equal(res.status, 200);
    assert.equal(res.headers.get('access-control-allow-origin'), null);
    assert.equal(res.headers.get('x-frame-options'), 'DENY');
    assert.deepEqual(await res.json(), {method:'POST', url:'/api/datasets/upload',
      authorization:null,forwarded:null,body:'synthetic bytes'});
  } finally {
    await close(gate);
    await close(backend);
  }
});
