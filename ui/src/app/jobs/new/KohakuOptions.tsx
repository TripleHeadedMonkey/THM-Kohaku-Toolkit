'use client';
import { JobConfig } from '@/types';
import { useEffect, useState } from 'react';
import ContrastScheduleEditor from './ContrastScheduleEditor';
import tested from '../../../../../backend/signed_subject_preset.json';
import { groupedTarget, makeViews, groupedChoices, groupedLabels, groupedCaptionError, type CaptionView, type CaptionChoice, type GroupedCaptionViews } from './groupedCaptionConfig';

type Option = { key: string; label: string; kind: 'boolean' | 'number' | 'text' | 'choice'; choices?: string[] };
const options: Record<string, Option[]> = {
  model: [
    {key:'TEACHER', label:'Frozen teacher model', kind:'text'},
    {key:'PLATO_KEY', label:'Plato projection weights', kind:'text'},
    {key:'PLATO_CONFIG', label:'Plato text encoder configuration', kind:'text'},
    {key:'TEXT_ENCODER', label:'Text encoder path', kind:'text'},
    {key:'VAE', label:'VAE path', kind:'text'},
    {key:'BASE_PRECISION', label:'Kohaku transformer precision', kind:'choice', choices:['auto','compute','int8','fp8']},
    {key:'FP16_FIX', label:'MOSS FP16 stability fix', kind:'choice', choices:['none','fp32_residual']},
    {key:'STREAM', label:'Transformer weight streaming', kind:'choice', choices:['off','ring']},
    {key:'STREAM_RESIDENT', label:'Resident transformer blocks', kind:'number'},
  ],
  training: [
    {key:'STRICT_RESUME_RECIPE', label:'Check training settings on checkpoint resume', kind:'boolean'},
    {key:'SDA_ENABLED', label:'Enable SDA', kind:'boolean'},
    {key:'SDA_ANCHOR_WEIGHT', label:'SDA anchor weight', kind:'number'},
    {key:'SDA_DIVERSITY_WEIGHT', label:'SDA diversity weight', kind:'number'},
    {key:'SDA_HUBER_DELTA', label:'SDA Huber delta', kind:'number'},
    {key:'SDA_POOL_KERNEL', label:'SDA pool size', kind:'number'},
    {key:'SDA_SKIP_THRESHOLD', label:'SDA skip threshold', kind:'number'},
    {key:'BLANK_PRESERVE_WEIGHT', label:'Blank-prompt preservation weight', kind:'number'},
    {key:'POSITIVE_CONTRAST_ENABLED', label:'Enable positive conditioning contrast', kind:'boolean'},
    {key:'POSITIVE_CONTRAST', label:'Positive contrast', kind:'number'},
    {key:'POSITIVE_CONTRAST_BLEND', label:'Contrast blend', kind:'number'},
    {key:'POSITIVE_CONTRAST_BLEND_LEFT', label:'Contrast blend left', kind:'number'},
    {key:'POSITIVE_CONTRAST_BLEND_RIGHT', label:'Contrast blend right', kind:'number'},
    {key:'QWEN_TEXT_ALGO', label:'Text encoder adapter type', kind:'text'},
    {key:'QWEN_TEXT_RANK', label:'Text encoder adapter rank', kind:'number'},
    {key:'QWEN_TEXT_ALPHA', label:'Text encoder adapter alpha', kind:'number'},
    {key:'EDIT_TRAINING', label:'Enable paired-image edit training', kind:'boolean'},
    {key:'DOP_ENABLED', label:'Enable Kohaku DOP', kind:'boolean'},
    {key:'DOP_TRIGGER', label:'DOP trigger', kind:'text'},
    {key:'DOP_CLASS', label:'DOP replacement class', kind:'text'},
    {key:'DOP_WEIGHT', label:'DOP weight', kind:'number'},
    {key:'DOP_EVERY', label:'DOP interval', kind:'number'},
    {key:'CLEAN_END_SHARE', label:'Clean-end share and slide schedule', kind:'text'},
    {key:'CLEAN_END_STEPS_PER_EPOCH', label:'Clean-end steps per epoch', kind:'number'},
  ],
  dataset: [
    {key:'NUM_WORKERS', label:'Data loader workers', kind:'number'},
    {key:'MASKED_TRAINING', label:'Enable masked training', kind:'boolean'},
    {key:'MASK_FLOOR', label:'Mask floor', kind:'number'},
    {key:'MASK_PRIOR_WEIGHT', label:'Outside-mask prior weight', kind:'number'},
    {key:'ELEMENT_BOOST', label:'Enable Element boost', kind:'boolean'},
    {key:'ELEMENT_BOOST_AREA', label:'Element boost region', kind:'text'},
    {key:'ELEMENT_BOOST_WEIGHT', label:'Element boost weight', kind:'number'},
    {key:'ELEMENT_BOOST_STEPS_PER_EPOCH', label:'Element boost steps per epoch', kind:'number'},
    {key:'ELEMENT_BOOST_DETECTOR_PYTHON', label:'Element boost detector Python', kind:'text'},
    {key:'ELEMENT_BOOST_MODEL_ROOT', label:'Face detector model root (optional)', kind:'text'},
    {key:'FIXED_IMAGE_NOISE', label:'Use fixed per-image noise', kind:'boolean'},
    {key:'STATIC_NOISE_FILE', label:'Imported ComfyUI noise file', kind:'text'},
    {key:'STATIC_NOISE_FIT', label:'Imported noise fit', kind:'text'},
    {key:'KANDINSKY_UPSCALE', label:'Upscale small images with Kandinsky', kind:'boolean'},
    {key:'KANDINSKY_MODEL', label:'Kandinsky model directory', kind:'text'},
    {key:'KANDINSKY_WEIGHTS', label:'Kandinsky weights', kind:'text'},
    {key:'KANDINSKY_PYTHON', label:'Kandinsky process Python', kind:'text'},
    {key:'KANDINSKY_REVISION', label:'Kandinsky model revision', kind:'text'},
    {key:'KANDINSKY_CREATIVITY', label:'Kandinsky creativity', kind:'number'},
  ],
};

function StructuredOption({label, value, onChange, hint}: {label: string; value: unknown; onChange: (value: unknown) => void; hint?: string}) {
  const [draft, setDraft] = useState(value === undefined ? '' : JSON.stringify(value));
  const [invalid, setInvalid] = useState(false);
  useEffect(() => { setDraft(value === undefined ? '' : JSON.stringify(value)); setInvalid(false); }, [value]);
  return <label className="text-sm flex flex-col gap-1"><span>{label} (JSON)</span>
    <textarea className="rounded bg-gray-800 border border-gray-600 px-2 py-1" value={draft}
      onChange={event => setDraft(event.target.value)}
      onBlur={() => { if (!draft.trim()) { onChange(undefined); setInvalid(false); return; }
        try { onChange(JSON.parse(draft)); setInvalid(false); } catch { setInvalid(true); } }} />
    {hint && <span className="text-xs text-gray-400">{hint}</span>}
    {invalid && <span className="text-red-400">Invalid JSON; the previous value is retained.</span>}
  </label>;
}

export default function KohakuOptions({group, jobConfig, setJobConfig}: {
  group: 'model' | 'training' | 'dataset'; jobConfig: JobConfig;
  setJobConfig: (value: any, key: string) => void;
}) {
  const process = jobConfig.config.process[0];
  const current = process.kohaku_options || {};
  const target = groupedTarget(process);
  const grouped = current.GROUPED_CAPTION_VIEWS as GroupedCaptionViews | undefined;
  const change = (key: string, value: unknown) => {
    const next = {...current};
    if (value === '' || value === undefined) delete next[key]; else next[key] = value;
    setJobConfig(next, 'config.process[0].kohaku_options');
  };
  const updateView = (index: number, patch: Partial<CaptionView>) => {
    if (!grouped) return;
    const views = grouped.views.map((view, i) => i === index ? { ...view, ...patch } : view);
    views[2] = { ...views[2], resolution: target };
    change('GROUPED_CAPTION_VIEWS', { enabled: true, views });
  };
  useEffect(() => {
    if (target && grouped?.views?.length === 3 && grouped.views[2].resolution !== target) updateView(2, {});
  }, [target, grouped]);
  const encoderSettings = current.TEXT_ENCODE && typeof current.TEXT_ENCODE === 'object' && !Array.isArray(current.TEXT_ENCODE)
    ? current.TEXT_ENCODE as Record<string, unknown> : {};
  const changeEncoder = (key: string, value: string) => {
    const next = {...encoderSettings};
    if (value === '') delete next[key]; else next[key] = value;
    change('TEXT_ENCODE', Object.keys(next).length ? next : undefined);
  };
  return <details className="mt-4 border-t border-gray-600 pt-3">
    <summary className="cursor-pointer font-medium">Additional Kohaku options</summary>
    <p className="mt-2 text-sm text-gray-400">Optional settings. Features outside the tested training profile remain unavailable.</p>
    <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mt-3">
      {options[group].map(option => <label key={option.key} className="text-sm flex flex-col gap-1">
        {option.kind === 'boolean' ? <span><input type="checkbox" checked={current[option.key] === true}
          onChange={event => change(option.key, event.target.checked ? true : undefined)} /> {option.label}</span> : <>
          <span>{option.label}</span>{option.kind === 'choice' ? <select className="rounded bg-gray-800 border border-gray-600 px-2 py-1"
            value={String(current[option.key] ?? '')} onChange={event => change(option.key, event.target.value)}>
            <option value="">Trainer default</option>{option.choices?.map(value => <option key={value} value={value}>{value}</option>)}
          </select> : <input className="rounded bg-gray-800 border border-gray-600 px-2 py-1"
            type={option.kind === 'number' ? 'number' : 'text'} step={option.kind === 'number' ? 'any' : undefined}
            value={current[option.key] === undefined ? '' : String(current[option.key])}
            onChange={event => change(option.key, event.target.value === '' ? '' : option.kind === 'number' ? Number(event.target.value) : event.target.value)} />}
        </>}
      </label>)}
      {group === 'dataset' && <>
        <fieldset className="col-span-full flex flex-col gap-2 rounded border border-gray-600 p-3">
          <legend>Multi-resolution captions</legend>
          <label><input type="checkbox" checked={Boolean(grouped)} disabled={!target && !grouped}
            onChange={event => {
              if (event.target.checked) change('GROUPED_CAPTION_VIEWS', makeViews(target));
              else {
                const next = { ...current };
                delete next.GROUPED_CAPTION_VIEWS;
                delete next.ALLOW_GROUPED_CAPTION_REASSIGN;
                setJobConfig(next, 'config.process[0].kohaku_options');
              }
            }} /> Train three views of the same image in one update</label>
          {!target && <p className="text-xs text-gray-400">Set one shared dataset target resolution first.</p>}
          {grouped?.views?.length === 3 && <>
            {grouped.views.map((view, i) => <div className="flex flex-wrap items-center gap-2" key={i}>
              <label>{['Low resolution', 'Medium resolution', 'High (job target)'][i]}{' '}
                <input type="number" min={16} max={i === 2 ? target : target - 16} step={16}
                  className="rounded bg-gray-800"
                  readOnly={i === 2} value={i === 2 ? target : view.resolution || ''}
                  onChange={e => updateView(i, { resolution: Number(e.target.value) })} />
              </label>
              <label>{['Low caption', 'Medium caption', 'High caption'][i]}{' '}
                <select className="rounded bg-gray-800" value={view.caption}
                  onChange={e => updateView(i, { caption: e.target.value as CaptionChoice })}>
                  {groupedChoices.map(c => <option value={c} key={c}>{groupedLabels[c]}</option>)}
                </select>
              </label>
            </div>)}
            <label><input type="checkbox" checked={current.ALLOW_GROUPED_CAPTION_REASSIGN === true}
              onChange={e => change('ALLOW_GROUPED_CAPTION_REASSIGN', e.target.checked ? true : undefined)} /> Allow an intentional caption reassignment on resume (same resolution sizes)</label>
            {groupedCaptionError(process) && <p role="alert" className="text-sm text-red-300">{groupedCaptionError(process)}</p>}
          </>}
        </fieldset>
        <p className="text-xs text-gray-400">MOSS caption options can use multiple workers on supported profiles. Some combinations with resolution schedules, upscaling, regularization or text-encoder training still require 0.</p>
        <StructuredOption label="Resolution schedule" value={current.RESOLUTION_SCHEDULE} onChange={value => change('RESOLUTION_SCHEDULE', value)} />
        <StructuredOption label="Caption priority schedule" value={current.CAPTION_PRIORITY_SCHEDULE} onChange={value => change('CAPTION_PRIORITY_SCHEDULE', value)} />
        {process.model.arch === 'moss_image:base' && <button type="button"
          className="rounded border border-gray-500 px-3 py-1 text-sm hover:bg-gray-700"
          onClick={() => change('CAPTION_PRIORITY_SCHEDULE', tested.caption_priority.schedule)}>
          Apply tested Caption Priority weights (40/20/40)
        </button>}
        {process.model.arch === 'moss_image:base' && <label className="text-sm flex flex-col gap-1">
          <span>Reviewed caption cuts folder (optional)</span>
          <input className="rounded bg-gray-800 border border-gray-600 px-2 py-1"
            value={process.kohaku_caption_cuts_folder ?? ''}
            onChange={event => setJobConfig(event.target.value || undefined, 'config.process[0].kohaku_caption_cuts_folder')} />
          <span className="text-xs text-gray-400">
            Supply per-image JSON for the tested Action/Scene and Form/Mode rotation.
            Leave blank to use the built-in caption variants. No other feature is enabled.
          </span>
        </label>}
        <label className="text-sm flex flex-col gap-1"><span>Caption priority trigger</span>
          <input className="rounded bg-gray-800 border border-gray-600 px-2 py-1" value={String(current.CAPTION_PRIORITY_TRIGGER ?? '')}
            onChange={event => change('CAPTION_PRIORITY_TRIGGER', event.target.value)} /></label>
      </>}
      {group === 'training' && process.model.arch === 'moss_image:base' && <div>
        <button type="button" className="rounded border border-gray-500 px-3 py-1 text-sm hover:bg-gray-700"
          onClick={() => setJobConfig({
            ...current,
            BLANK_PRESERVE_WEIGHT: tested.blank_preservation.weight,
            TEACHER: tested.blank_preservation.teacher,
          }, 'config.process[0].kohaku_options')}>
          Apply tested Blank Preservation preset
        </button>
        <p className="text-xs text-gray-400">Uses the selected base weights as the frozen teacher. This does not change the job's base model or enable another loss.</p>
      </div>}
      {group === 'training' && process.model.arch === 'moss_image:base' && <div>
        <button type="button" className="rounded border border-gray-500 px-3 py-1 text-sm hover:bg-gray-700"
          onClick={() => setJobConfig({
            ...current,
            POSITIVE_CONTRAST_ENABLED: true,
            POSITIVE_CONTRAST: tested.positive_contrast.schedule[0][1],
            POSITIVE_CONTRAST_SCHEDULE: tested.positive_contrast.schedule,
            POSITIVE_CONTRAST_BLEND: tested.positive_contrast.blend,
            POSITIVE_CONTRAST_BLEND_LEFT: tested.positive_contrast.blend_left,
            POSITIVE_CONTRAST_BLEND_RIGHT: tested.positive_contrast.blend_right,
          }, 'config.process[0].kohaku_options')}>
          Apply tested Positive Contrast preset
        </button>
        <p className="text-xs text-gray-400">Keyframes are counted in completed updates. Unsupported optimizer or model combinations are rejected in preflight.</p>
      </div>}
      {group === 'training' && ((process.model.arch === 'moss_image:base' && current.POSITIVE_CONTRAST_ENABLED) || current.POSITIVE_CONTRAST_SCHEDULE != null) && (
        <ContrastScheduleEditor value={current.POSITIVE_CONTRAST_SCHEDULE} strength={current.POSITIVE_CONTRAST}
          enabled={current.POSITIVE_CONTRAST_ENABLED} arch={process.model.arch}
          onChange={value => change('POSITIVE_CONTRAST_SCHEDULE', value)} />
      )}
      {group === 'training' && <StructuredOption label="Edit preview reference images" value={current.EDIT_SAMPLE_IMAGES} onChange={value => change('EDIT_SAMPLE_IMAGES', value)} />}
      {group === 'model' && <>
        <p className="text-xs text-gray-400">For ConvRot text quantization, leave the text encoder path empty to use the machine default if one is configured. A path entered here takes precedence.</p>
        <label className="text-sm flex flex-col gap-1"><span>Text encoder memory</span>
          <select className="rounded bg-gray-800 border border-gray-600 px-2 py-1" value={String(encoderSettings.memory ?? '')}
            onChange={event => changeEncoder('memory', event.target.value)}>
            <option value="">Trainer default</option>{['auto','resident','offload','ring','cpu'].map(value => <option key={value} value={value}>{value}</option>)}
          </select></label>
        <label className="text-sm flex flex-col gap-1"><span>Text encoder precision</span>
          <select className="rounded bg-gray-800 border border-gray-600 px-2 py-1" value={String(encoderSettings.precision ?? '')}
            onChange={event => changeEncoder('precision', event.target.value)}>
            <option value="">Trainer default</option>{['auto','compute','int8','fp8','w4a8'].map(value => <option key={value} value={value}>{value}</option>)}
          </select></label>
        <StructuredOption label="Text encoder memory and precision" value={current.TEXT_ENCODE} onChange={value => change('TEXT_ENCODE', value)} />
        <StructuredOption label="VAE memory and precision" value={current.VAE_ENCODE} onChange={value => change('VAE_ENCODE', value)} />
      </>}
    </div>
  </details>;
}
