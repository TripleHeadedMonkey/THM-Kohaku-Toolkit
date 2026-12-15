'use client';
import { JobConfig } from '@/types';

const OPTION = 'RESUME_LR_OVERRIDE';

export default function ResumeLearningRateField({ editing, jobConfig, setJobConfig }: {
  editing: boolean;
  jobConfig: JobConfig;
  setJobConfig: (value: unknown, key: string) => void;
}) {
  const process = jobConfig.config.process[0];
  const options = process.kohaku_options ?? {};
  const override = options[OPTION];
  if (!editing && override === undefined) return null;

  const train = process.train;
  const namedOptimizer = ['adam', 'adamw', 'adam8bit', 'adamw8bit', 'prodigy', 'adagrad', 'adafactor', 'lion', 'lion8bit', 'ademamix8bit'].includes(train.optimizer) ||
    (train.optimizer === 'automagic3' && train.optimizer_params?.fused === true);
  const constant = ['constant', 'constant_with_warmup'].includes(train.lr_scheduler ?? 'constant') &&
    (train.lr_scheduler_params?.factor ?? 1) === 1;
  const full = process.network?.type === 'full';
  const fullResolutions = process.datasets.map(d => Array.isArray(d.resolution)
    ? (d.resolution.length === 1 ? d.resolution[0] : undefined) : d.resolution);
  const fullRateReady = !full || (['moss_image', 'moss_image:base'].includes(process.model.arch)
    && train.optimizer === 'adafactor' && (train.lr_scheduler ?? 'constant') === 'constant'
    && process.datasets.length > 0
    && [768, 1024].some(size => fullResolutions.every(resolution => resolution === size)));
  if (!namedOptimizer || !constant || !fullRateReady) {
    if (override === undefined) return null;
  }
  const change = (raw: string) => {
    const next = { ...options };
    if (raw === '') delete next[OPTION];
    else next[OPTION] = Number(raw);
    setJobConfig(next, 'config.process[0].kohaku_options');
  };
  return <label className="mt-2 flex flex-col gap-1 text-sm">
    <span>Learning rate override on resume (optional)</span>
    <input className="rounded border border-gray-600 bg-gray-800 px-2 py-1" type="number"
      min={0} step="any" placeholder="Keep the checkpoint’s learning rate"
      value={typeof override === 'number' && Number.isFinite(override) ? override : ''}
      onChange={event => change(event.target.value)} />
    <span className="text-xs text-gray-400">
      {full ? 'Keep the main rate unchanged. Full-model Adafactor requires a constant schedule and a checkpoint that records the ordered weight layout. Older checkpoints can resume at their original rate.'
      : 'Leave the main rate unchanged. For fused Automagic3, this sets its current adaptive rate while retaining its history; it then continues adapting. Other supported optimizers retain their history and warmup position.'}
    </span>
  </label>;
}
