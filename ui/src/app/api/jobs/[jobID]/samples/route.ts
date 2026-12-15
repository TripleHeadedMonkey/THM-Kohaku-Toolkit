import { NextRequest, NextResponse } from 'next/server';
import { PrismaClient } from '@prisma/client';
import path from 'path';
import { getTrainingFolder } from '@/server/settings';
import { firstSampleFiles, sampleFiles } from '@/server/sampleFiles';

const prisma = new PrismaClient();

export async function GET(request: NextRequest, { params }: { params: Promise<{ jobID: string }> }) {
  const { jobID } = await params;

  const job = await prisma.job.findUnique({
    where: { id: jobID },
  });

  if (!job) {
    return NextResponse.json({ error: 'Job not found' }, { status: 404 });
  }

  // setup the training
  const trainingFolder = await getTrainingFolder();

  const samplesFolder = path.join(trainingFolder, job.name, 'samples');
  return NextResponse.json({ samples: sampleFiles(samplesFolder), first_samples: firstSampleFiles(samplesFolder) });
}
