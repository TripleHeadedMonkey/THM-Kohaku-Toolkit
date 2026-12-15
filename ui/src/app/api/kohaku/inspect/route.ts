import { NextRequest, NextResponse } from 'next/server';
import { spawn } from 'child_process';
import path from 'path';
import { kohakuPython } from '../../../../../cron/kohakuRuntime';

// Inspection only: no job is started, queued or changed.
export async function POST(request: NextRequest) {
  let input: string;
  try { input = JSON.stringify(await request.json()); }
  catch { return NextResponse.json({ error: 'Invalid job JSON' }, { status: 400 }); }
  if (input.length > 1_000_000) return NextResponse.json({ error: 'Job is too large' }, { status: 413 });
  let python: string;
  try { python = kohakuPython(); }
  catch (err) { return NextResponse.json({ error: (err as Error).message }, { status: 500 }); }
  const gpu = request.nextUrl.searchParams.get('nativeGpu');
  if (gpu !== null && !/^\d{1,4}$/.test(gpu)) {
    return NextResponse.json({ error: 'Select one valid CUDA device' }, { status: 400 });
  }
  const script = path.resolve(process.cwd(), '..', 'backend', 'inspect_job.py');
  return await new Promise<NextResponse>((resolve) => {
    const child = spawn(python, gpu === null ? [script] : [script, '--native-gpu', gpu], {
      windowsHide: true, timeout: 45000,
      env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' },
    });
    let output = '', error = '';
    child.stdout.on('data', chunk => {
      if (output.length + chunk.length > 2_000_000) child.kill();
      else output += chunk.toString();
    });
    child.stderr.on('data', chunk => { if (error.length < 4096) error += chunk.toString(); });
    child.on('error', () => resolve(NextResponse.json({ error: 'Cannot start the job inspector' }, { status: 500 })));
    child.on('close', (code, signal) => {
      if (signal) return resolve(NextResponse.json({ error: 'The local settings check was interrupted or timed out.' }, { status: 504 }));
      if (code !== 0) return resolve(NextResponse.json({ error: error.slice(0,4096) || 'Inspection failed' }, { status: 500 }));
      try { resolve(NextResponse.json(JSON.parse(output))); }
      catch { resolve(NextResponse.json({ error: 'Invalid inspector response' }, { status: 500 })); }
    });
    child.stdin.on('error', () => undefined);
    child.stdin.end(input);
  });
}
