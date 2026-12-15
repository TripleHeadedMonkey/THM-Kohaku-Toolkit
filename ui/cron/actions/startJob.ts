import { spawn } from 'child_process';
import path from 'path';
import { kohakuPython } from '../kohakuRuntime';
import prisma from '../prisma';

// Claim before spawning so two worker ticks cannot start the same job. The
// Python launcher refuses incomplete mappings before loading the model.
export default async function startJob(jobID: string) {
  const claimed = await prisma.job.updateMany({
    where: { id: jobID, status: 'queued' },
    data: { status: 'running', stop: false, return_to_queue: false, info: 'Checking job settings' },
  });
  if (claimed.count !== 1) return;
  const script = path.resolve(process.cwd(), '..', 'backend', 'ui_launcher.py');
  const db = path.resolve(process.cwd(), '..', 'aitk_db.db');
  try {
    const child = spawn(kohakuPython(), [script, db, jobID], {
      windowsHide: true, stdio: 'ignore', env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' },
    });
    child.on('error', async () => {
      await prisma.job.updateMany({ where: { id: jobID, status: 'running' },
        data: { status: 'error', info: 'Could not start the Kohaku worker.' } });
    });
    child.on('exit', async code => {
      if (code !== 0) await prisma.job.updateMany({ where: { id: jobID, status: 'running' },
        data: { status: 'error', info: 'The Kohaku worker exited unexpectedly.' } });
    });
  } catch {
    await prisma.job.updateMany({ where: { id: jobID, status: 'running' },
      data: { status: 'error', info: 'Could not start the Kohaku worker.' } });
  }
}
