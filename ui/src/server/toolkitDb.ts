import { PrismaClient } from '@prisma/client';
import { toolkitDbUrl } from '../../cron/toolkitDb';

export function openToolkitDb() {
  return new PrismaClient({ datasourceUrl: toolkitDbUrl() });
}
