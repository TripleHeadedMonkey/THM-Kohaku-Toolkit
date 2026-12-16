import { NextRequest, NextResponse } from 'next/server';
import { PrismaClient } from '@prisma/client';
import { spawn } from 'child_process';
import { createHash } from 'crypto';
import path from 'path';
import { kohakuPython } from '../../../../../../cron/kohakuRuntime';

const prisma = new PrismaClient();
const consentKey = 'thm_approved_model_downloads';
type AssetKnob = 'WEIGHTS' | 'TEXT_ENCODER' | 'VAE';
interface AssetPlan {
  ready: boolean;
  errors?: string[];
  missing?: {path: string; bytes: number; knob: AssetKnob}[];
  browse?: Partial<Record<AssetKnob, {path: string; label: string}[]>>;
}

function assetPlan(config: string): Promise<AssetPlan> {
  return new Promise((resolve, reject) => {
    const script = path.resolve(process.cwd(), '..', 'backend', 'inspect_job.py');
    const child = spawn(kohakuPython(), [script, '--asset-plan-only'], {
      windowsHide: true, timeout: 45000,
      env: {...process.env, PYTHONDONTWRITEBYTECODE: '1'},
    });
    let output = '';
    child.stderr.resume();
    child.stdout.on('data', chunk => {
      if (output.length + chunk.length > 1_000_000) child.kill();
      else output += chunk.toString();
    });
    child.on('error', reject);
    child.on('close', (code, signal) => {
      if (code !== 0 || signal) return reject(new Error('The local model check did not finish.'));
      try { resolve(JSON.parse(output)); }
      catch { reject(new Error('Could not read the local model check.')); }
    });
    child.stdin.on('error', () => undefined);
    child.stdin.end(config);
  });
}

async function queueJob(jobID: string, approval?: unknown, fingerprint?: unknown, selected?: unknown) {
  const job = await prisma.job.findUnique({where: {id: jobID}});
  if (!job) return NextResponse.json({error: 'Job not found'}, {status: 404});
  if (!['stopped', 'completed', 'error'].includes(job.status) || job.stop) {
    return NextResponse.json({error: 'This job cannot be started in its current state.'}, {status: 409});
  }

  let config = JSON.parse(job.job_config);
  const version = createHash('sha256').update(job.job_config).digest('hex');
  if ((approval !== undefined || selected !== undefined) && fingerprint !== version) {
    return NextResponse.json({error: 'The saved job changed. Start it again to review the new model settings.'}, {status: 409});
  }
  let plan = await assetPlan(job.job_config);
  if (!plan.ready) return NextResponse.json({error: plan.errors?.join('\n') || 'Model check failed.'}, {status: 400});

  if (selected !== undefined) {
    if (approval !== undefined || !selected || typeof selected !== 'object' || !plan.missing?.length) {
      return NextResponse.json({error: 'The saved model selection has changed. Open the job again.'}, {status: 409});
    }
    const model = config.config.process[0].model;
    const fields = { WEIGHTS: 'name_or_path', TEXT_ENCODER: 'te_name_or_path', VAE: 'vae_path' };
    for (const asset of plan.missing) {
      const chosen = (selected as Partial<Record<AssetKnob, unknown>>)[asset.knob];
      if (typeof chosen !== 'string' || !plan.browse?.[asset.knob]?.some(file => file.path === chosen)) {
        return NextResponse.json({error: 'Choose an existing server file for every missing model component.'}, {status: 400});
      }
      model[fields[asset.knob]] = chosen;
    }
    plan = await assetPlan(JSON.stringify(config));
    if (!plan.ready) return NextResponse.json({error: plan.errors?.join('\n') || 'The selected files do not fit this model profile.'}, {status: 400});
  }
  const missing = plan.missing ?? [];
  // The approved set is passed back exactly as shown to the user; if the disk
  // changes, a newly missing file is never silently appended to the approval.
  const authorized = Array.isArray(approval) && approval.every(name => typeof name === 'string') ? approval : [];
  if (missing.some(file => !authorized.includes(file.path))) {
    return NextResponse.json({modelAssets: missing, browse: plan.browse, fingerprint: version}, {status: 409});
  }

  if (config.meta && typeof config.meta === 'object') delete config.meta[consentKey];
  if (missing.length) config.meta = {...config.meta, [consentKey]: missing.map(file => file.path)};

  const highest = await prisma.job.aggregate({_max: {queue_position: true}});
  const queue = await prisma.queue.findFirst({where: {gpu_ids: job.gpu_ids}});
  if (!queue) await prisma.queue.create({data: {gpu_ids: job.gpu_ids, is_running: false}});

  const updated = await prisma.job.updateMany({
    where: {id: jobID, status: job.status, stop: false, job_config: job.job_config},
    data: {
      queue_position: (highest._max.queue_position || 0) + 1000,
      status: 'queued', stop: false, return_to_queue: false,
      info: 'Job queued', job_config: JSON.stringify(config),
    },
  });
  if (!updated.count) return NextResponse.json({error: 'The job changed. Refresh and start it again.'}, {status: 409});
  return NextResponse.json({queued: true});
}

type Context = {params: Promise<{jobID: string}>};

export async function GET(_request: NextRequest, {params}: Context) {
  try { return await queueJob((await params).jobID); }
  catch (err) { return NextResponse.json({error: (err as Error).message}, {status: 500}); }
}

export async function POST(request: NextRequest, {params}: Context) {
  try {
    const {approved, fingerprint, selected} = await request.json();
    return await queueJob((await params).jobID, approved, fingerprint, selected);
  } catch (err) {
    return NextResponse.json({error: (err as Error).message}, {status: 500});
  }
}
