export type SampleStep = { path: string; step: number };

export function nativeSample(path: string) {
  const match = path.replace(/\\/g, '/').match(/^(.*)\/step_(\d{8,})\/(\d{3,})\.(?:png|jpe?g|webp)$/i);
  if (!match) return null;
  const step = Number(match[2]);
  const slot = Number(match[3]);
  return Number.isSafeInteger(step) && Number.isSafeInteger(slot)
    ? { parent: match[1], step, slot }
    : null;
}

/** Follow a slot by recorded path, not by stride through an incomplete grid. */
export function sampleStepTimeline(currentPath: string | null, paths: readonly string[]): SampleStep[] {
  const current = currentPath === null ? null : nativeSample(currentPath);
  if (!current) return [];
  const byStep = new Map<number, SampleStep>();
  for (const path of paths) {
    const item = nativeSample(path);
    if (!item || item.slot !== current.slot || item.parent !== current.parent) continue;
    if (!byStep.has(item.step) || path === currentPath) {
      byStep.set(item.step, { path, step: item.step });
    }
  }
  return [...byStep.values()].sort((a, b) => a.step - b.step);
}

/** Follow the nearest recorded slot in this exact row, never the next row. */
export function adjacentNativeSample(currentPath: string, paths: readonly string[], direction: -1 | 1): string | null {
  const current = nativeSample(currentPath);
  if (!current) return null;
  let nearest: { path: string; gap: number } | null = null;
  for (const path of paths) {
    const item = nativeSample(path);
    if (!item || item.parent !== current.parent || item.step !== current.step) continue;
    const gap = (item.slot - current.slot) * direction;
    if (gap > 0 && (!nearest || gap < nearest.gap)) nearest = { path, gap };
  }
  return nearest?.path ?? null;
}