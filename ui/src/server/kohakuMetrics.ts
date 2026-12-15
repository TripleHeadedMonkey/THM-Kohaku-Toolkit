/** Parse Kohaku JSONL, including Python's non-finite numeric literals. */
export function parseKohakuMetrics(text: string): Record<string, number | null>[] {
  const rows: Record<string, number | null>[] = [];
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim()) continue;
    let clean = '', quoted = false, escaped = false;
    for (let i = 0; i < line.length; i++) {
      const char = line[i];
      if (quoted) {
        clean += char;
        if (escaped) escaped = false;
        else if (char === '\\') escaped = true;
        else if (char === '"') quoted = false;
      } else if (char === '"') {
        quoted = true; clean += char;
      } else {
        const token = line.slice(i).match(/^(?:NaN|Infinity|-Infinity)(?=\s*[,}\]])/);
        if (token && /[:\[,]\s*$/.test(clean)) { clean += 'null'; i += token[0].length - 1; }
        else clean += char;
      }
    }
    try {
      const row = JSON.parse(clean);
      if (row && typeof row === 'object' && !Array.isArray(row) && Number.isInteger(row.step) && row.step >= 0)
        rows.push(row);
    } catch { /* A writer may be in the middle of appending the final line. */ }
  }
  return rows;
}

export function kohakuMetricSeries(text: string, key: string, limit: number, since: number | null, stride: number) {
  const rows = parseKohakuMetrics(text);
  const keys = new Set<string>();
  const points = new Map<number, {step: number; wall_time: number | null; value: number}>();
  for (const row of rows) {
    for (const [name, value] of Object.entries(row))
      if (name !== 'step' && name !== 'time' && typeof value === 'number' && Number.isFinite(value)) keys.add(name);
    const step = row.step as number;
    const value = row[key];
    if ((since === null || step > since) && step % stride === 0 && typeof value === 'number' && Number.isFinite(value))
      points.set(step, {step, wall_time: typeof row.time === 'number' && Number.isFinite(row.time) ? row.time : null, value});
  }
  return {key, keys: [...keys].sort(), points: [...points.values()].sort((a,b) => a.step-b.step).slice(0,limit)};
}
