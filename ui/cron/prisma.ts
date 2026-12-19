import { PrismaClient } from '@prisma/client';
import { toolkitDbUrl } from './toolkitDb';
const prisma = new PrismaClient({ datasourceUrl: toolkitDbUrl() });

export default prisma;
