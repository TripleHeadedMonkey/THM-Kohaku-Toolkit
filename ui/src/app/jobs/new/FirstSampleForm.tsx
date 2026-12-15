import { Checkbox, NumberInput, TextInput } from '@/components/formInputs';
import { SampleConfig, SampleItem } from '@/types';
import SampleSigmaField from './SampleSigmaField';

type Props = {
  regular: SampleConfig;
  preset?: SampleConfig | null;
  samplingDisabled: boolean;
  officialEdit?: boolean;
  onChange: (value: SampleConfig | null) => void;
};

function rowsOf(config: SampleConfig): SampleItem[] {
  if (config.samples?.length) return config.samples;
  return config.prompts?.map(prompt => ({ prompt })) ?? [];
}

export default function FirstSampleForm({regular, preset, samplingDisabled, officialEdit = false, onChange}: Props) {
  const rows = preset ? rowsOf(preset) : [];
  const change = (fields: Partial<SampleConfig>) => {
    if (preset) onChange({ ...preset, ...fields });
  };
  const setRows = (samples: SampleItem[]) => change({ samples, prompts: undefined });
  const enabled = (checked: boolean) => {
    if (!checked) { onChange(null); return; }
    const samples = rowsOf(regular).slice(0, 16).map(({ prompt, width, height, neg, seed,
      guidance_scale, sample_steps, network_multiplier, sigmas, ctrl_img, ctrl_img_1, ctrl_img_2, ctrl_img_3 }) => ({
      prompt, width, height, neg, seed, guidance_scale, sample_steps, network_multiplier, sigmas,
      ...(officialEdit ? {ctrl_img,ctrl_img_1,ctrl_img_2,ctrl_img_3} : {}),
    }));
    onChange({ ...regular, samples: samples.length ? samples : [{prompt:''}], prompts:undefined });
  };
  return <div className="mb-4 rounded border border-gray-800 p-3">
    <Checkbox label="Use a separate startup preview preset" checked={Boolean(preset)} onChange={enabled} />
    {preset && <div className="mt-2 space-y-3">
      <p className="text-sm text-gray-400">{samplingDisabled
        ? 'Sampling is disabled for this job. The preset is saved but will not render.'
        : 'Runs before regular previews at startup and again when resuming from update 1. It does not change periodic previews.'}</p>
      <div className="grid gap-3 md:grid-cols-3">
        <NumberInput label="Startup width" min={1} value={preset.width}
          onChange={width => { if (width != null) change({width}); }} />
        <NumberInput label="Startup height" min={1} value={preset.height}
          onChange={height => { if (height != null) change({height}); }} />
        <NumberInput label="Startup sampling steps" min={1} value={preset.sample_steps}
          onChange={sample_steps => { if (sample_steps != null) change({sample_steps}); }} />
        <NumberInput label="Startup guidance" min={0} value={preset.guidance_scale}
          onChange={guidance_scale => { if (guidance_scale != null) change({guidance_scale}); }} />
        <NumberInput label="Startup seed" min={0} value={preset.seed}
          onChange={seed => { if (seed != null) change({seed}); }} />
        <Checkbox label="Advance seed for each startup prompt" checked={preset.walk_seed}
          onChange={walk_seed => change({walk_seed})} />
      </div>
      <SampleSigmaField label="Startup sigmas" value={preset.sigmas} onChange={sigmas => change({sigmas})} />
      <TextInput label="Startup negative prompt" value={preset.neg ?? ''}
        onChange={neg => change({neg})} />
      {rows.map((row, i) => <div key={i} className="grid items-end gap-2 md:grid-cols-[1fr_auto]">
        <TextInput label={`Startup prompt ${i+1}`} value={row.prompt}
          onChange={prompt => setRows(rows.map((item,j) => j===i ? {...item,prompt} : item))} />
        {officialEdit && <div className="grid gap-2 md:grid-cols-3">
          {(['ctrl_img_1','ctrl_img_2','ctrl_img_3'] as const).map((key,k) => <TextInput
            key={key} label={'Startup reference ' + (k+1)} value={row[key] ?? (k===0 ? row.ctrl_img : '') ?? ''}
            onChange={path => setRows(rows.map((item,j) => j===i
              ? {...item,[key]:path || null,...(k===0 ? {ctrl_img:null} : {})} : item))} />)}
        </div>}
        <button type="button" disabled={rows.length<=1} className="px-2 text-sm text-gray-400 disabled:opacity-30"
          onClick={() => setRows(rows.filter((_,j) => j!==i))}>Remove</button>
      </div>)}
      <button type="button" disabled={rows.length>=16} className="text-sm underline disabled:opacity-30"
        onClick={() => setRows([...rows,{prompt:''}])}>Add startup prompt</button>
    </div>}
  </div>;
}
