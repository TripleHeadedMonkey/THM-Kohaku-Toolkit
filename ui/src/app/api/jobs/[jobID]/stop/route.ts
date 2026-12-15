import { NextRequest, NextResponse } from 'next/server';
import { PrismaClient } from '@prisma/client';

const prisma = new PrismaClient();

export async function GET(request: NextRequest, { params }: { params: Promise<{ jobID: string }> }) {
  const { jobID } = await params;

  // Claim and cancellation compete on status, so a queued cancellation cannot
  // be erased by the worker's transition to running.
  const queued = await prisma.job.updateMany({
    where: { id: jobID, status: 'queued' },
    data: { status: 'stopped', stop: false, return_to_queue: false, info: 'Removed from queue' },
  });
  if (!queued.count) {
    await prisma.job.updateMany({
      where: { id: jobID, status: 'running' },
      data: { stop: true, return_to_queue: false, info: 'Stopping job...' },
    });
  }
  const job = await prisma.job.findUnique({ where: { id: jobID } });
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });
  return NextResponse.json(job);
}
