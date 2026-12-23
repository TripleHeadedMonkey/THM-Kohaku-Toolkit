import { NextResponse } from 'next/server';
import { execFile } from 'child_process';
import path from 'path';
import { kohakuPython } from '../../../../../cron/kohakuRuntime';

// Read only manifest metadata. No extension implementation is imported here.
export async function GET() {
  let python: string;
  try { python = kohakuPython(); }
  catch (err) { return NextResponse.json({ components: [], errors: [(err as Error).message] }, { status: 500 }); }
  const script = path.resolve(process.cwd(), '..', 'backend', 'custom_components.py');
  return new Promise<NextResponse>(resolve => {
    execFile(python, [script], {
      windowsHide: true, timeout: 10000, maxBuffer: 1024 * 1024,
      env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' },
    }, (error, stdout) => {
      if (error) return resolve(NextResponse.json({ components: [], errors: ['Could not read local component manifests'] }, { status: 500 }));
      try { resolve(NextResponse.json(JSON.parse(stdout))); }
      catch { resolve(NextResponse.json({ components: [], errors: ['Invalid component catalog'] }, { status: 500 })); }
    });
  });
}
