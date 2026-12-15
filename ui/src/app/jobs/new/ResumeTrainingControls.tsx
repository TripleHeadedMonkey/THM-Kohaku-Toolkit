"use client";
import { JobConfig } from '@/types';
import { Checkbox, NumberInput } from '@/components/formInputs';

export default function ResumeTrainingControls({ job, update }: {
  job: JobConfig; update: (value: unknown, key: string) => void;
}) {
  const proc = job.config.process[0];
  const options = proc.kohaku_options ?? {};
  const raw = options.RESUME_CONTROL_CHANGES;
  const selected = Array.isArray(raw) ? raw : [];
  if (!options.STRICT_RESUME_RECIPE || proc.train.optimizer_params?.fused ||
    proc.train.gradient_accumulation !== 1 || proc.train.train_text_encoder ||
    proc.train.blank_prompt_preservation || proc.train.diff_output_preservation || proc.model.arch?.includes('edit')) return null;
  const set = (key: string, value: boolean) => {
    const next = { ...options };
    const remaining = selected.filter(x => x !== key);
    const changes = value ? [...remaining, key] : remaining;
    if (changes.length) next.RESUME_CONTROL_CHANGES = changes;
    else delete next.RESUME_CONTROL_CHANGES;
    update(next, 'config.process[0].kohaku_options');
  };
  return <details className="mt-2 text-sm">
    <summary>Optional changes at the next checkpoint resume</summary>
    <p className="text-xs text-gray-400">Unchecked training changes remain subject to strict resume checks.</p>
    <Checkbox label="Allow changed gradient clipping" checked={selected.includes('grad_clip')}
      onChange={value => set('grad_clip', value)} />
    {selected.includes('grad_clip') && <NumberInput label="Max gradient norm" min={0}
      value={proc.train.max_grad_norm ?? null} placeholder="Use the optimizer default"
      onChange={value => update(value ?? undefined, 'config.process[0].train.max_grad_norm')} />}
    <Checkbox label="Allow changed loss ceiling" checked={selected.includes('loss_cap')}
      onChange={value => set('loss_cap', value)} />
    {selected.includes('loss_cap') && <NumberInput label="Maximum loss" min={0}
      value={proc.train.max_loss ?? null} placeholder="No ceiling"
      onChange={value => update(value ?? undefined, 'config.process[0].train.max_loss')} />}
  </details>;
}
