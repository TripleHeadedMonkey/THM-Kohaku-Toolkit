import { NextRequest, NextResponse } from 'next/server';
import { spawn } from 'child_process';
import path from 'path';
import { kohakuPython } from '../../../../../cron/kohakuRuntime';

export async function POST(request: NextRequest) {
  const input = JSON.stringify(await request.json());
  if (input.length > 100000) return NextResponse.json({ error: 'Settings are too large' }, { status: 400 });
  let python: string;
  try { python = kohakuPython(); }
  catch (err) { return NextResponse.json({ error: (err as Error).message }, { status: 500 }); }
  const script = path.resolve(process.cwd(), '..', 'backend', 'validate_train.py');
  return await new Promise<NextResponse>((resolve) => {
    const child = spawn(python, [script], { windowsHide: true, env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' } });
    let output = '';
    let error = '';
    child.stdout.on('data', (chunk) => { output += chunk.toString(); });
    child.stderr.on('data', (chunk) => { error += chunk.toString(); });
    child.on('error', () => resolve(NextResponse.json({ error: 'Cannot start the local settings validator' }, { status: 500 })));
    child.on('close', (code) => {
      if (code !== 0) return resolve(NextResponse.json({ error: error || 'Validation failed' }, { status: 500 }));
      try { resolve(NextResponse.json(JSON.parse(output))); }
      catch { resolve(NextResponse.json({ error: 'Invalid validator response' }, { status: 500 })); }
    });
    child.stdin.end(input);
  });
}
