import { spawn } from 'node:child_process';
import path from 'node:path';
import { NextResponse } from 'next/server';
import { kohakuPython } from '../../../../../cron/kohakuRuntime';

export const runtime = 'nodejs';
const MAX_CAPTION_BYTES = 64 * 1024;
const MAX_BODY_BYTES = 512 * 1024;
const MAX_OUTPUT_BYTES = 512 * 1024;
const TOO_LARGE = Symbol();

function reply(body: Record<string, unknown>, status = 200) {
  return NextResponse.json(body, { status, headers: { 'Cache-Control': 'private, no-store' } });
}

async function readBody(request: Request) {
  if (Number(request.headers.get('content-length')) > MAX_BODY_BYTES) return TOO_LARGE;
  const reader = request.body?.getReader();
  if (!reader) throw new Error('missing body');
  const chunks: Uint8Array[] = [];
  let length = 0;
  try {
    for (;;) {
      const next = await reader.read();
      if (next.done) break;
      length += next.value.byteLength;
      if (length > MAX_BODY_BYTES) {
        // Cancellation is best-effort and must not delay returning 413.
        void reader.cancel().catch(() => undefined);
        return TOO_LARGE;
      }
      chunks.push(next.value);
    }
  } finally {
    reader.releaseLock();
  }
  return JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(Buffer.concat(chunks)));
}

export async function POST(request: Request) {
  let body: { caption?: unknown } | typeof TOO_LARGE | null;
  try { body = await readBody(request); }
  catch { return reply({ error: 'Invalid caption request.' }, 400); }
  if (body === TOO_LARGE) return reply({ error: 'The caption request is too large.' }, 413);
  if (!body || typeof body !== 'object' || Array.isArray(body) ||
      typeof body.caption !== 'string' || Object.keys(body).length !== 1 || !body.caption.trim()) {
    return reply({ error: 'Paste one structured Prompt Poker caption.' }, 400);
  }
  if (Buffer.byteLength(body.caption, 'utf8') > MAX_CAPTION_BYTES) {
    return reply({ error: 'The caption exceeds 64 KiB.' }, 413);
  }

  let python: string;
  try { python = kohakuPython(); }
  catch { return reply({ error: 'Configure the pinned Kohaku trainer first.' }, 503); }
  const script = path.resolve(process.cwd(), '..', 'backend', 'caption_prep.py');
  return new Promise<NextResponse>(resolve => {
    const child = spawn(python, ['-B', script], {
      windowsHide: true,
      timeout: 12_000,
      stdio: ['pipe', 'pipe', 'ignore'],
    });
    const chunks: Buffer[] = [];
    let length = 0;
    child.stdout.on('data', (chunk: Buffer) => {
      length += chunk.byteLength;
      if (length > MAX_OUTPUT_BYTES) child.kill();
      else chunks.push(chunk);
    });
    child.stdin.on('error', () => undefined);
    child.on('error', () => resolve(reply({ error: 'Could not start the pinned Kohaku trainer.' }, 503)));
    child.on('close', (code, signal) => {
      if (signal || code !== 0 || length > MAX_OUTPUT_BYTES) {
        resolve(reply({ error: 'Caption preparation did not complete.' }, 503));
        return;
      }
      try {
        const result = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        if (typeof result.error === 'string') {
          resolve(reply({ error: result.error }, result.unavailable ? 503 : 422));
        } else if (typeof result.condensed === 'string' && typeof result.tags === 'string') {
          resolve(reply({ condensed: result.condensed, tags: result.tags }));
        } else {
          resolve(reply({ error: 'Invalid caption parser response.' }, 503));
        }
      } catch { resolve(reply({ error: 'Invalid caption parser response.' }, 503)); }
    });
    child.stdin.end(JSON.stringify({ caption: body.caption }));
  });
}
