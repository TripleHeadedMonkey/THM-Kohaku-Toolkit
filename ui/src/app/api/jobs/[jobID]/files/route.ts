import { NextRequest, NextResponse } from 'next/server';
import { PrismaClient } from '@prisma/client';
import { listJobArtifacts } from '@/server/jobArtifacts';
import { getTrainingFolder } from '@/server/settings';

const prisma = new PrismaClient();

export async function GET(request: NextRequest, { params }: { params: Promise<{ jobID: string }> }) {
  const { jobID } = await params;

  const job = await prisma.job.findUnique({
    where: { id: jobID },
  });

  if (!job) {
    return NextResponse.json({ error: 'Job not found' }, { status: 404 });
  }

  const trainingFolder = await getTrainingFolder();
  return NextResponse.json({ files: listJobArtifacts(trainingFolder, job.name) });
}
