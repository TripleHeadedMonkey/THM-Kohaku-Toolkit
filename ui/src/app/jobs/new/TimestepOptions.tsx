import { Checkbox, NumberInput, SelectInput } from '@/components/formInputs';
import type { JobConfig } from '@/types';

type Props = {
  process: JobConfig['config']['process'][number];
  setJobConfig: (value: unknown, key: string) => void;
};

export default function TimestepOptions({ process: mossProcess, setJobConfig, disableSections, isMoss, officialMossEdit }: Props & {
  disableSections: string[];
  isMoss: boolean;
  officialMossEdit: boolean;
}) {
  return (
    <>
      {disableSections.includes('train.timestep_type') ? null : (
        <SelectInput
          label="Timestep Type"
          value={mossProcess.train.timestep_type}
          disabled={disableSections.includes('train.timestep_type') || false}
          onChange={value => setJobConfig(value, 'config.process[0].train.timestep_type')}
          options={[
            { value: 'sigmoid', label: 'Sigmoid' },
            { value: 'linear', label: 'Linear' },
            { value: 'shift', label: 'Shift' },
            { value: 'weighted', label: 'Weighted' },
            { value: 'lognorm_blend', label: 'Lognormal Blend' },
            { value: 'one_step', label: 'One Step' },
            { value: 'two_step', label: 'Two Steps' },
            { value: 'four_step', label: 'Four Steps' },
            { value: 'eight_step', label: 'Eight Steps' },
            { value: 'next_sample', label: 'Next Sample' },
          ]}
        />
      )}
      {isMoss && !officialMossEdit && mossProcess.network?.type !== 'full' &&
        (['linear', 'weighted'].includes(mossProcess.train.timestep_type) || !!mossProcess.train.kohaku_stock_timestep_weighting) && (
          <SelectInput label="Base timestep loss weighting"
            value={mossProcess.train.kohaku_stock_timestep_weighting ?? 'default'}
            onChange={value => setJobConfig(value === 'default' ? null : value, 'config.process[0].train.kohaku_stock_timestep_weighting')}
            options={[
              { value: 'default', label: 'Default (keep current behavior)' },
              ...(mossProcess.train.timestep_type === 'linear' ? [
                { value: 'full_bell', label: 'Full bell' },
                { value: 'half_bell', label: 'Half bell' },
              ] : []),
              { value: 'weighted', label: 'Stock Weighted table' },
            ]}
          />)}
      {mossProcess.train.timestep_type === 'next_sample' &&
        <NumberInput label="Next-sample grid levels" min={3} max={64}
          value={mossProcess.train.next_sample_timesteps ?? 8}
          onChange={value => setJobConfig(value ?? 8,'config.process[0].train.next_sample_timesteps')} />}
      {mossProcess.train.timestep_type === 'shift' && (
        <>
        <Checkbox label="Dynamic shift based on image resolution"
          checked={mossProcess.train.timestep_dynamic_shift ?? false}
          onChange={value => setJobConfig(value, 'config.process[0].train.timestep_dynamic_shift')} />
        {mossProcess.train.timestep_dynamic_shift && (
          <div className="grid grid-cols-2 gap-2">
            {([
              ['dynamic_shift_base_sequence', 'Base image tokens', 256],
              ['dynamic_shift_max_sequence', 'Maximum image tokens', 4096],
              ['dynamic_shift_base', 'Base log shift', 0.5],
              ['dynamic_shift_max', 'Maximum log shift', 1.16],
            ] as const).map(([field, label, fallback]) =>
              <NumberInput key={field} label={label}
                value={mossProcess.train[field] ?? fallback}
                onChange={value => setJobConfig(value, `config.process[0].train.${field}`)} />)}
          </div>
        )}
        {!mossProcess.train.timestep_dynamic_shift &&
        <NumberInput
          label="Timestep Shift"
          value={mossProcess.train.timestep_shift ?? 1.0}
          onChange={value => setJobConfig(value, 'config.process[0].train.timestep_shift')}
        />}
        </>
      )}
      <SelectInput
        label="Timestep Bias"
        className="pt-2"
        value={mossProcess.train.content_or_style}
        onChange={value => setJobConfig(value, 'config.process[0].train.content_or_style')}
        options={[
          { value: 'balanced', label: 'Balanced' },
          { value: 'content', label: 'High Noise' },
          { value: 'style', label: 'Low Noise' },
        ]}
      />
    </>
  );
}
