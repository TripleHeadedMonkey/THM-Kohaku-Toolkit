import { useEffect, useState } from 'react';
import { Checkbox, NumberInput, TextInput } from '@/components/formInputs';
import { HeldOutValidationConfig } from '@/types';

type Props = {
  config?: HeldOutValidationConfig | null;
  onCommit: (next: HeldOutValidationConfig | null) => void;
};

export default function HeldOutValidationForm({ config, onCommit }: Props) {
  const items = Array.isArray(config?.validation_items) ? config.validation_items : [];
  const originalSigmas = Array.isArray(config?.validation_sigmas)
    ? config.validation_sigmas.join(', ') : '1, 0.75, 0.5, 0.25';
  const [sigmas, setSigmas] = useState(originalSigmas);
  const [valid, setValid] = useState(true);
  useEffect(() => { setSigmas(originalSigmas); setValid(true); }, [originalSigmas]);
  const empty = { image_path: '', prompt: '' };
  const starter = { validation_items: [empty], validate_every_n_steps: 10,
    resolution: 512, validation_sigmas: [1, 0.75, 0.5, 0.25] };
  const change = (part: Partial<HeldOutValidationConfig>) => {
    if (config) onCommit({...starter, ...config, ...part});
  };
  const updateSigmas = () => {
    const pieces = sigmas.split(',').map(part => part.trim());
    const values = pieces.map(Number);
    const passes = pieces.length <= 8 && pieces.every(Boolean) &&
      values.every(x => Number.isFinite(x) && x >= 0 && x <= 1) && new Set(values).size === values.length;
    setValid(passes);
    if (passes) change({validation_sigmas:values});
  };
  return <div className="my-4 rounded border border-gray-800 p-3">
    <Checkbox label="Validate on held-out images" checked={Boolean(config)}
      onChange={checked => onCommit(checked ? starter : null)} />
    {config && <div className="mt-2 space-y-3">
      <p className="text-sm text-gray-400">
        These images measure validation loss without becoming training samples. Use ordinary BF16 MSE training.
      </p>
      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        <NumberInput label="Resolution" min={64} max={1024} value={config.resolution ?? 512}
          onChange={value => change({resolution:value ?? 512})} />
        <NumberInput label="Validate every (updates)" min={1} value={config.validate_every_n_steps ?? 10}
          onChange={value => change({validate_every_n_steps:value ?? 10})} />
        <label className="text-sm">
          Noise levels (sigmas)
          <input className="mt-1 block w-full rounded border border-gray-700 bg-gray-900 px-2 py-1"
            value={sigmas} aria-invalid={!valid} onChange={event => setSigmas(event.target.value)}
            onBlur={updateSigmas} onKeyDown={event => {
              if (event.key === 'Enter') { event.preventDefault(); event.currentTarget.blur(); }
            }} />
          {!valid && <span className="text-red-400">Enter up to eight distinct values from 0 to 1.</span>}
        </label>
      </div>
      {items.map((item, i) => <div key={i} className="grid gap-2 md:grid-cols-[1fr_1fr_auto]">
        <TextInput label="Held-out image (absolute local path)" value={item.image_path}
          onChange={image_path => change({validation_items:items.map((row,j) => j===i ? {...row,image_path} : row)})} />
        <TextInput label="Held-out prompt" value={item.prompt}
          onChange={prompt => change({validation_items:items.map((row,j) => j===i ? {...row,prompt} : row)})} />
        <button type="button" className="px-2 text-sm text-gray-400 disabled:opacity-30" disabled={items.length<=1}
          onClick={() => change({validation_items:items.filter((_,j) => j!==i)})}>Remove</button>
      </div>)}
      <button type="button" className="text-sm underline disabled:opacity-30" disabled={items.length>=16}
        onClick={() => change({validation_items:[...items,empty]})}>Add held-out image</button>
    </div>}
  </div>;
}
