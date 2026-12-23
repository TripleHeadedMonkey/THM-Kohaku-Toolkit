import { Checkbox, NumberInput } from '@/components/formInputs';
import { ProcessConfig } from '@/types';
import tested from '../../../../../backend/signed_subject_preset.json';

type Props = { process: ProcessConfig; set: (value: unknown, key: string) => void };
const prefix = 'config.process[0].';
const presetButton = 'rounded border border-gray-500 px-3 py-1 text-sm hover:bg-gray-700';

export default function ScheduledUpdateOptions({ process, set }: Props) {
  const signed = { enabled: false, ...tested.signed_loss, ...process.kohaku_signed_loss };
  const names = { enabled: false, ...tested.name_only, ...process.kohaku_name_only };
  function setSigned(patch: Partial<typeof signed>) {
    set({ ...signed, ...patch }, prefix + 'kohaku_signed_loss');
  }
  function setNames(patch: Partial<typeof names>) {
    set({ ...names, ...patch }, prefix + 'kohaku_name_only');
  }
  return (
    <div className="mb-4 grid gap-3">
      <fieldset className="space-y-2 rounded border border-gray-600 p-3">
        <legend className="px-1 text-sm font-medium">Signed Loss</legend>
        <Checkbox label="Enable Signed Loss" checked={signed.enabled} onChange={enabled => setSigned({ enabled })} />
        <p className="text-xs text-gray-400">
          Generates frozen-base targets for selected updates. Does not require masks or Name-only.
          The first run takes longer while it prepares targets.
        </p>
        <button type="button" className={presetButton}
          onClick={() => set({ ...tested.signed_loss, enabled: true }, prefix + 'kohaku_signed_loss')}>
          Apply tested Signed Loss preset
        </button>
        {signed.enabled && <div className="grid gap-2 md:grid-cols-2">
          <NumberInput label="Negative loss coefficient" min={-1} max={-0.001} step={0.05}
            value={signed.coefficient} onChange={coefficient => coefficient != null && setSigned({ coefficient })} />
          <NumberInput label="Signed updates (%)" min={0.01} max={100} step={0.01}
            value={+(signed.update_fraction * 100).toFixed(4)}
            onChange={value => value != null && setSigned({ update_fraction: value / 100 })} />
          <NumberInput label="Target render width" min={256} max={1536} step={32}
            value={signed.target_width} onChange={target_width => target_width != null && setSigned({ target_width })} />
          <NumberInput label="Target seed" min={0} max={4294967295} step={1}
            value={signed.target_seed} onChange={target_seed => target_seed != null && setSigned({ target_seed })} />
          <NumberInput label="Target sampler steps" min={1} max={200} step={1}
            value={signed.target_steps} onChange={target_steps => target_steps != null && setSigned({ target_steps })} />
          <NumberInput label="Target CFG" min={0} max={30} step={0.1}
            value={signed.target_cfg} onChange={target_cfg => target_cfg != null && setSigned({ target_cfg })} />
          <NumberInput label="Target shift" min={0.01} max={100} step={0.05}
            value={signed.target_shift} onChange={target_shift => target_shift != null && setSigned({ target_shift })} />
          <label className="text-sm flex flex-col gap-1">
            <span>Target skip layers (comma-separated)</span>
            <input key={signed.target_skip_layers.join(',')} type="text" inputMode="numeric"
              className="rounded bg-gray-800 border border-gray-600 px-2 py-1"
              defaultValue={signed.target_skip_layers.join(', ')} onBlur={event => {
                const text = event.target.value.trim();
                if (/^(?:\d+(?:\s*,\s*\d+)*)?$/.test(text)) {
                  setSigned({ target_skip_layers: text ? text.split(',').map(Number) : [] });
                  event.target.setCustomValidity('');
                } else {
                  event.target.setCustomValidity('Use comma-separated layer numbers.');
                  event.target.reportValidity();
                }
              }} />
          </label>
        </div>}
      </fieldset>
      <fieldset className="space-y-2 rounded border border-gray-600 p-3">
        <legend className="px-1 text-sm font-medium">Name-only</legend>
        <Checkbox label="Enable Name-only updates" checked={names.enabled} onChange={enabled => setNames({ enabled })} />
        <p className="text-xs text-gray-400">
          Uses a reviewed /@name/ from a matching .name.txt sidecar instead of the full caption on selected updates.
          These updates do not add a regional loss. No rendered targets are needed when Signed Loss is off.
        </p>
        <button type="button" className={presetButton}
          onClick={() => set({ ...tested.name_only, enabled: true }, prefix + 'kohaku_name_only')}>
          Apply tested Name-only preset
        </button>
        {names.enabled && <div className="grid gap-2 md:grid-cols-2">
          <NumberInput label="Name-only updates (%)" min={0.01} max={100} step={0.01}
            value={+(names.update_fraction * 100).toFixed(4)}
            onChange={value => value != null && setNames({ update_fraction: value / 100 })} />
          {signed.enabled && <NumberInput label="Signed updates that also use Name-only (%)" min={0} max={100} step={0.01}
            value={+(names.signed_overlap_fraction * 100).toFixed(4)}
            onChange={value => value != null && setNames({ signed_overlap_fraction: value / 100 })} />}
        </div>}
      </fieldset>
    </div>
  );
}
