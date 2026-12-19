export type ContrastRow = [number | null, number | null];
export const maxContrastRows = 64;

export function contrastScheduleError(raw: unknown, enabled: unknown, arch: string | undefined): string | undefined {
  if (raw == null || (Array.isArray(raw) && raw.length === 0)) return;
  if (!enabled) return 'Enable positive conditioning contrast or clear its schedule.';
  if (arch !== 'moss_image:base') return 'Contrast scheduling requires MOSS Base.';
  if (!Array.isArray(raw) || raw.length > maxContrastRows) return 'Use 1 to 64 contrast keyframes.';
  let previous = -1;
  for (const row of raw) {
    if (!Array.isArray(row) || row.length !== 2) return 'Each contrast keyframe needs a step and strength.';
    const [step, strength] = row;
    if (!Number.isSafeInteger(step) || step <= previous || (previous === -1 && step !== 0)) {
      return 'Start at step 0, then enter whole steps in increasing order.';
    }
    if (typeof strength !== 'number' || !Number.isFinite(strength) || strength < 0 || strength > 10) {
      return 'Enter a contrast strength from 0 to 10 for every keyframe.';
    }
    previous = step;
  }
}

export function editableContrastRows(raw: unknown): ContrastRow[] | undefined {
  if (!Array.isArray(raw) || raw.length > maxContrastRows || !raw.every(row =>
    Array.isArray(row) && row.length === 2 && row.every(value => value === null || typeof value === 'number')
  )) return;
  return raw;
}
