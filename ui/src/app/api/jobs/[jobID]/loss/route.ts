import { NextRequest, NextResponse } from 'next/server';
import { PrismaClient } from '@prisma/client';
import path from 'path';
import fs from 'fs';
import { getTrainingFolder } from '@/server/settings';
import { kohakuMetricSeries } from '@/server/kohakuMetrics';

import sqlite3 from 'sqlite3';

export const runtime = 'nodejs';

const prisma = new PrismaClient();

function openDb(filename: string) {
  const db = new sqlite3.Database(filename);
  db.configure('busyTimeout', 30_000);
  return db;
}

function all<T = any>(db: sqlite3.Database, sql: string, params: any[] = []) {
  return new Promise<T[]>((resolve, reject) => {
    db.all(sql, params, (err, rows) => {
      if (err) reject(err);
      else resolve(rows as T[]);
    });
  });
}

function closeDb(db: sqlite3.Database) {
  return new Promise<void>((resolve, reject) => {
    db.close((err) => (err ? reject(err) : resolve()));
  });
}

export async function GET(request: NextRequest, { params }: { params: Promise<{ jobID: string }> }) {
  // this must be awaited to avoid TS error
  const { jobID } = await params;

  const job = await prisma.job.findUnique({ where: { id: jobID } });
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  const trainingFolder = await getTrainingFolder();
  const jobFolder = path.join(trainingFolder, job.name);
  const logPath = path.join(jobFolder, 'loss_log.db');

  const url = new URL(request.url);
  const key = url.searchParams.get('key') ?? 'loss';
  const positiveInt = (value: string | null, fallback: number, max: number) => {
    const parsed = value === null ? fallback : Number(value);
    return Number.isInteger(parsed) && parsed > 0 ? Math.min(parsed, max) : fallback;
  };
  const limit = positiveInt(url.searchParams.get('limit'), 2000, 20000);
  const sinceStepParam = url.searchParams.get('since_step');
  const sinceValue = sinceStepParam != null ? Number(sinceStepParam) : null;
  const sinceStep = sinceValue !== null && Number.isInteger(sinceValue) && sinceValue >= 0 ? sinceValue : null;
  const stride = positiveInt(url.searchParams.get('stride'), 1, 1000000);

  const metricsPath = path.join(jobFolder, 'metrics.jsonl');
  if (fs.existsSync(metricsPath)) {
    const text = fs.readFileSync(metricsPath, 'utf-8');
    return NextResponse.json(kohakuMetricSeries(text, key, limit, sinceStep, stride));
  }
  if (!fs.existsSync(logPath)) return NextResponse.json({ keys: [], key, points: [] });

  const db = openDb(logPath);

  try {
    const keysRows = await all<{ key: string }>(db, `SELECT key FROM metric_keys ORDER BY key ASC`);
    const keys = keysRows.map((r) => r.key);

    const points = await all<{
      step: number;
      wall_time: number;
      value: number | null;
      value_text: string | null;
    }>(
      db,
      `
      SELECT
        m.step AS step,
        s.wall_time AS wall_time,
        m.value_real AS value,
        m.value_text AS value_text
      FROM metrics m
      JOIN steps s ON s.step = m.step
      WHERE m.key = ?
        AND (? IS NULL OR m.step > ?)
        AND (m.step % ?) = 0
      ORDER BY m.step ASC
      LIMIT ?
      `,
      [key, sinceStep, sinceStep, stride, limit]
    );

    return NextResponse.json({
      key,
      keys,
      points: points.map((p) => ({
        step: p.step,
        wall_time: p.wall_time,
        value: p.value ?? (p.value_text ? Number(p.value_text) : null),
      })),
    });
  } finally {
    await closeDb(db);
  }
}
