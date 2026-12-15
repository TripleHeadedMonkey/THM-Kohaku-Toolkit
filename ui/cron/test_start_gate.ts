// Isolated database test: no trainer process is started.
import prisma from './prisma';
import startJob from './actions/startJob';

async function test() {
  const id = `gate-test-${Date.now()}`;
  await prisma.job.create({ data: { id, name: id, gpu_ids: '0', job_config: '{}', status: 'queued' } });
  try {
    await startJob(id);
    let job = await prisma.job.findUniqueOrThrow({ where: { id } });
    for (let i = 0; i < 50 && job.status === 'running'; i++) {
      await new Promise(resolve => setTimeout(resolve, 100));
      job = await prisma.job.findUniqueOrThrow({ where: { id } });
    }
    if (job.status !== 'error' || !job.info.includes('Job mapping is incomplete')) {
      throw new Error(`Kohaku job gate failed: ${job.status} ${job.info}`);
    }
    console.log('Isolated job gate refused to launch training');
  } finally {
    await prisma.job.delete({ where: { id } });
    await prisma.$disconnect();
  }
}
test().catch(error => { console.error(error); process.exitCode = 1; });
