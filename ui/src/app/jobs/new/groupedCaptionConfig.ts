import type { JobConfig } from '@/types';

export type CaptionChoice = 'original' | 'condensed' | 'tags';
export const groupedChoices: CaptionChoice[] = ['original', 'condensed', 'tags'];
export const groupedLabels = { original: 'Original', condensed: 'Condensed', tags: 'Tags' };
export type CaptionView = { resolution: number; caption: CaptionChoice };
export type GroupedCaptionViews = { enabled: true; views: CaptionView[] };

type Process = JobConfig['config']['process'][number];

export function groupedTarget(process: Process): number {
  const sizes = new Set(process.datasets.flatMap(dataset => dataset.resolution || []));
  if (sizes.size !== 1) return 0;
  const target = [...sizes][0];
  return Number.isInteger(target) && target >= 48 && target % 16 === 0 ? target : 0;
}

export function makeViews(target: number): GroupedCaptionViews {
  const low = Math.max(16, Math.floor(target / 32) * 16);
  const middle = Math.min(target - 16, Math.max(low + 16, Math.floor(target * 0.75 / 16) * 16));
  return { enabled: true, views: [
    { resolution: low, caption: 'tags' },
    { resolution: middle, caption: 'condensed' },
    { resolution: target, caption: 'original' }
  ] };
}

export function groupedCaptionError(process: Process): string | undefined {
  const input = process.kohaku_options?.GROUPED_CAPTION_VIEWS as Partial<GroupedCaptionViews> | null | undefined;
  if (!input) return;
  const target = groupedTarget(process);
  const v = input.views;
  if (input.enabled !== true || !target || !Array.isArray(v) || v.length !== 3 ||
      v.some(row => !row || !Number.isInteger(row.resolution) || row.resolution <= 0 ||
                    row.resolution % 16 !== 0 || !groupedChoices.includes(row.caption)) ||
      v[0].resolution >= v[1].resolution || v[1].resolution >= target || v[2].resolution !== target) {
    return 'Choose one target resolution and two distinct lower resolutions (multiples of 16).';
  }
}
