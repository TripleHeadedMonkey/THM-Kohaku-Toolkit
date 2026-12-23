import { defaultDatasetConfig } from './jobConfig';
import { objectCopy } from '@/utils/basic';
import Card from '@/components/Card';
import { X } from 'lucide-react';
import { FlipHorizontal2 } from 'lucide-react';
import { FlipVertical2 } from 'lucide-react';
import { TextInput } from '@/components/formInputs';
import { SelectInput } from '@/components/formInputs';
import { Checkbox } from '@/components/formInputs';
import { FormGroup } from '@/components/formInputs';
import { NumberInput } from '@/components/formInputs';
import KohakuOptions from './KohakuOptions';
import SubjectBoostOptions from './SubjectBoostOptions';
import DatasetGridOptions from './DatasetGridOptions';
import type { JobConfig } from '@/types';
import type { ModelArch } from './options';

type Props = {
  jobConfig: JobConfig;
  setJobConfig: (value: any, key: string) => void;
  datasetOptions: any;
  modelArch: ModelArch;
  officialMossEdit: boolean;
  isMoss: boolean;
};

export default function DatasetsJobCard({ jobConfig, setJobConfig, datasetOptions, modelArch, officialMossEdit, isMoss }: Props) {
  const prioritySchedule = jobConfig.config.process[0].kohaku_options?.CAPTION_PRIORITY_SCHEDULE;
  const hasCaptionPriority = Array.isArray(prioritySchedule) && prioritySchedule.length > 0;
  return (
    <Card title="Datasets">
      <KohakuOptions group="dataset" jobConfig={jobConfig} setJobConfig={setJobConfig} />
      {!officialMossEdit && jobConfig.config.process[0].kohaku_options?.EDIT_TRAINING !== true &&
       jobConfig.config.process[0].datasets.length > 1 &&
        <SelectInput label="Pool datasets" className="py-2"
          value={jobConfig.config.process[0].train.pool_datasets === undefined ? 'legacy' :
            jobConfig.config.process[0].train.pool_datasets ? 'pool' : 'separate'}
          options={[{value:'legacy',label:'Keep current behavior'},{value:'pool',label:'Pool compatible buckets'},
            {value:'separate',label:'Keep each bucketed source separate'}]}
          onChange={value => setJobConfig(value === 'legacy' ? undefined : value === 'pool',
                                           'config.process[0].train.pool_datasets')} />}

      <>
        {jobConfig.config.process[0].datasets.map((dataset, i) => (
          <div key={i} className="p-4 rounded-lg bg-gray-800 relative">
            <button
              type="button"
              onClick={() =>
                setJobConfig(
                  jobConfig.config.process[0].datasets.filter((_, index) => index !== i),
                  'config.process[0].datasets',
                )
              }
              className="absolute top-2 right-2 bg-red-800 hover:bg-red-700 rounded-full p-1 text-sm transition-colors"
            >
              <X />
            </button>
            <h2 className="text-lg font-bold mb-4">Dataset {i + 1}</h2>
            {!officialMossEdit && jobConfig.config.process[0].kohaku_options?.EDIT_TRAINING !== true &&
              <DatasetGridOptions dataset={dataset}
                update={value => setJobConfig(value, `config.process[0].datasets[${i}]`)} />}
            <div className="mb-4 grid grid-cols-1 md:grid-cols-2 gap-3">
              <TextInput label="Caption file extension" value={dataset.caption_ext || 'txt'}
                onChange={value => setJobConfig(value || '', `config.process[0].datasets[${i}].caption_ext`)} />
              <TextInput label="Dataset trigger word (optional)" value={dataset.trigger_word ?? ''}
                onChange={value => setJobConfig(value || null, `config.process[0].datasets[${i}].trigger_word`)} />
              <label className="text-sm flex flex-col gap-1"><span>Random triggers (one per line)</span>
                <textarea className="rounded border border-gray-600 bg-gray-800 px-2 py-1" value={typeof dataset.random_triggers === 'string' ? dataset.random_triggers : (dataset.random_triggers ?? []).join('\n')}
                  onChange={event => setJobConfig(typeof dataset.random_triggers === 'string' ? event.target.value : event.target.value.split('\n'), `config.process[0].datasets[${i}].random_triggers`)} />
              </label>
              <NumberInput label="Maximum random triggers" value={dataset.random_triggers_max ?? 1}
                onChange={value => setJobConfig(value ?? 1, `config.process[0].datasets[${i}].random_triggers_max`)} />
              {dataset.caption_ext?.replace(/^\./, '').toLowerCase() === 'json' &&
                <Checkbox label="Use short JSON captions when available"
                  checked={dataset.use_short_captions ?? false}
                  onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].use_short_captions`)} />}
            </div>
            {jobConfig.config.process[0].kohaku_options?.EDIT_TRAINING === true && <div className="mb-4 grid grid-cols-1 md:grid-cols-2 gap-3">
              <TextInput label="Paired dataset folder or JSONL manifest" value={dataset.folder_path}
                onChange={value => setJobConfig(value || '', `config.process[0].datasets[${i}].folder_path`)} />
              {(['source_dir', 'target_dir', 'caption_dir'] as const).map(field =>
                <TextInput key={field} label={{source_dir:'Source subfolder (default: source)', target_dir:'Target subfolder (default: target)', caption_dir:'Instruction subfolder (optional)'}[field]}
                  value={dataset.kohaku_pair?.[field] || ''}
                  onChange={value => {
                    const pair = {...dataset.kohaku_pair};
                    if (value) pair[field] = value; else delete pair[field];
                    setJobConfig(pair, `config.process[0].datasets[${i}].kohaku_pair`);
                  }} />)}
            </div>}
            {jobConfig.config.process[0].kohaku_options?.EDIT_TRAINING !== true && (
              <div className="mb-4 grid grid-cols-1 md:grid-cols-2 gap-3">
                <div>
                  <Checkbox
                    label="Use Image Alpha as Mask"
                    checked={dataset.alpha_mask ?? false}
                    onChange={value => setJobConfig(
                      { ...dataset, alpha_mask: value, mask_path: value ? null : dataset.mask_path,
                        invert_mask: value || dataset.mask_path ? dataset.invert_mask : false,
                        kohaku_aitk_mask_blur: value || dataset.mask_path ? dataset.kohaku_aitk_mask_blur : false },
                      `config.process[0].datasets[${i}]`,
                    )}
                  />
                  {!dataset.alpha_mask && <TextInput
                  label="External Mask Folder"
                  value={dataset.mask_path ?? ''}
                  docKey="datasets.external_mask"
                  onChange={value => setJobConfig(
                    { ...dataset, mask_path: value || null, invert_mask: value ? dataset.invert_mask : false,
                      kohaku_aitk_mask_blur: value ? dataset.kohaku_aitk_mask_blur : false },
                    `config.process[0].datasets[${i}]`,
                  )}
                  placeholder="Optional: folder with masks matching training-image names"
                />}
                </div>
                {(dataset.mask_path || dataset.alpha_mask) && <div>
                  <NumberInput
                    label="Mask Minimum Weight"
                    value={dataset.mask_min_value ?? 0.1}
                    min={0}
                    max={1}
                    onChange={value => setJobConfig(value ?? 0.1, `config.process[0].datasets[${i}].mask_min_value`)}
                  />
                  <Checkbox
                    label="Invert Mask"
                    checked={dataset.invert_mask ?? false}
                    onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].invert_mask`)}
                  />
                  <Checkbox
                    label="AI Toolkit Random Mask Blur"
                    checked={dataset.kohaku_aitk_mask_blur ?? false}
                    onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].kohaku_aitk_mask_blur`)}
                  />
                </div>}
              </div>
            )}
            {isMoss && !officialMossEdit && jobConfig.config.process[0].kohaku_options?.EDIT_TRAINING !== true && (
              <SubjectBoostOptions dataset={dataset} index={i} set={setJobConfig} />
            )}
            {isMoss && !officialMossEdit && jobConfig.config.process[0].kohaku_options?.EDIT_TRAINING !== true && (
              <fieldset className="mb-4 rounded border border-gray-600 p-3">
                <legend className="px-1 text-sm font-medium">AI Element Boost (experimental)</legend>
                <p className="text-xs text-gray-400">
                  <span tabIndex={0}
                    title="Experimental and subject to improvement. Automatic masks are not perfect: they can miss details or include the wrong area. The full image still trains.">
                    About experimental masks ⓘ
                  </span>
                </p>
                <p className="text-xs text-gray-400">Optional. Use a cache prepared with Qwen before training. The full caption and image are kept even when no mask passes.</p>
                <TextInput label="Prepared AI Element Boost Cache Folder"
                  value={dataset.kohaku_qwen_mask_cache ?? ''}
                  placeholder="Optional: folder created by prepare_ai_element_boost.py"
                  onChange={value => setJobConfig(value || undefined, `config.process[0].datasets[${i}].kohaku_qwen_mask_cache`)} />
                {dataset.kohaku_qwen_mask_cache && <NumberInput label="Weight Outside the Boosted Area"
                  value={dataset.kohaku_qwen_mask_floor ?? 0.75}
                  min={0.01} max={1}
                  onChange={value => setJobConfig(value ?? 0.75, `config.process[0].datasets[${i}].kohaku_qwen_mask_floor`)} />}
              </fieldset>
            )}
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
              <div>
                <SelectInput
                  label="Target Dataset"
                  value={dataset.folder_path}
                  onChange={value => setJobConfig({ ...dataset, folder_path: value, dataset_path: undefined }, `config.process[0].datasets[${i}]`)}
                  options={datasetOptions}
                />
                {modelArch?.additionalSections?.includes('datasets.control_path') && (
                  <SelectInput
                    label="Control Dataset"
                    docKey="datasets.control_path"
                    value={dataset.control_path ?? ''}
                    className="pt-2"
                    onChange={value =>
                      setJobConfig(value == '' ? null : value, `config.process[0].datasets[${i}].control_path`)
                    }
                    options={[{ value: '', label: <>&nbsp;</> }, ...datasetOptions]}
                  />
                )}
                {officialMossEdit && <div className="pt-2">
                  <Checkbox label="Pick controls from the same folder"
                    checked={dataset.control_from_same_folder ?? false}
                    onChange={value => {
                      setJobConfig(value, `config.process[0].datasets[${i}].control_from_same_folder`);
                      if (value) {
                        for (const key of ['control_path', 'control_path_1', 'control_path_2', 'control_path_3']) {
                          setJobConfig(null, `config.process[0].datasets[${i}].${key}`);
                        }
                      }
                    }} />
                  {dataset.control_from_same_folder && <NumberInput label="References per target"
                    className="pt-2" min={1} max={4}
                    value={dataset.num_controls_from_same_folder ?? 1}
                    onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].num_controls_from_same_folder`)} />}
                </div>}
                {modelArch?.additionalSections?.includes('datasets.multi_control_paths') && !dataset.control_from_same_folder && (
                  <>
                    <SelectInput
                      label="Control Dataset 1"
                      docKey="datasets.multi_control_paths"
                      value={dataset.control_path_1 ?? ''}
                      className="pt-2"
                      onChange={value =>
                        setJobConfig(
                          value == '' ? null : value,
                          `config.process[0].datasets[${i}].control_path_1`,
                        )
                      }
                      options={[{ value: '', label: <>&nbsp;</> }, ...datasetOptions]}
                    />
                    <SelectInput
                      label="Control Dataset 2"
                      docKey="datasets.multi_control_paths"
                      value={dataset.control_path_2 ?? ''}
                      className="pt-2"
                      onChange={value =>
                        setJobConfig(
                          value == '' ? null : value,
                          `config.process[0].datasets[${i}].control_path_2`,
                        )
                      }
                      options={[{ value: '', label: <>&nbsp;</> }, ...datasetOptions]}
                    />
                    <SelectInput
                      label="Control Dataset 3"
                      docKey="datasets.multi_control_paths"
                      value={dataset.control_path_3 ?? ''}
                      className="pt-2"
                      onChange={value =>
                        setJobConfig(
                          value == '' ? null : value,
                          `config.process[0].datasets[${i}].control_path_3`,
                        )
                      }
                      options={[{ value: '', label: <>&nbsp;</> }, ...datasetOptions]}
                    />
                  </>
                )}
                <NumberInput
                  label="LoRA Network Weight"
                  value={dataset.network_weight ?? 1}
                  className="pt-2"
                  onChange={value => setJobConfig(value ?? 1, `config.process[0].datasets[${i}].network_weight`)}
                  placeholder="eg. 1.0"
                  docKey="datasets.network_weight"
                />
                <NumberInput
                  label="Loss Multiplier"
                  value={dataset.loss_multiplier ?? 1}
                  className="pt-2"
                  onChange={value => setJobConfig(value ?? 1, `config.process[0].datasets[${i}].loss_multiplier`)}
                  placeholder="eg. 1.0"
                  min={0}
                  docKey="datasets.loss_multiplier"
                />
                <NumberInput
                  label="Num Repeats"
                  value={dataset.num_repeats || 1}
                  className="pt-2"
                  onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].num_repeats`)}
                  placeholder="eg. 1"
                  docKey={'dataset.num_repeats'}
                />
              </div>
              <div>
                {hasCaptionPriority || dataset.default_caption?.includes('\n') ? (
                  <label className="flex flex-col gap-1 text-xs text-gray-300">
                    Default Caption
                    <textarea
                      value={dataset.default_caption ?? ''}
                      rows={5}
                      className="rounded-sm bg-gray-800 border border-gray-700 px-3 py-1 text-sm"
                      onChange={event =>
                        setJobConfig(event.target.value, `config.process[0].datasets[${i}].default_caption`)
                      }
                      placeholder={'Mode: Photography\nAdditional Tags: cat\nPrompt: A cat by a window.'}
                    />
                    {hasCaptionPriority && <span>Use structured fields for Caption Priority defaults.</span>}
                  </label>
                ) : (
                  <TextInput
                    label="Default Caption"
                    value={dataset.default_caption ?? ''}
                    onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].default_caption`)}
                    placeholder="eg. A photo of a cat"
                  />
                )}
                <NumberInput
                  label="Caption Dropout Rate"
                  className="pt-2"
                  value={dataset.caption_dropout_rate}
                  onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].caption_dropout_rate`)}
                  placeholder="eg. 0.05"
                  min={0}
                  required
                />
                <FormGroup label="Comma-separated tag operations" docKey="datasets.live_tags" className="mt-2">
                  <Checkbox
                    label="Shuffle Tags"
                    checked={dataset.shuffle_tokens ?? false}
                    onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].shuffle_tokens`)}
                  />
                  <NumberInput
                    label="Tag Dropout Rate"
                    value={dataset.token_dropout_rate ?? 0}
                    min={0}
                    max={1}
                    onChange={value => setJobConfig(value ?? 0, `config.process[0].datasets[${i}].token_dropout_rate`)}
                  />
                  {!!dataset.token_dropout_rate && <NumberInput
                    label="Keep First Tags"
                    value={dataset.keep_tokens ?? 0}
                    min={0}
                    onChange={value => setJobConfig(Math.trunc(value ?? 0), `config.process[0].datasets[${i}].keep_tokens`)}
                  />}
                </FormGroup>
                {modelArch?.additionalSections?.includes('datasets.num_frames') && (
                  <NumberInput
                    label="Num Frames"
                    className="pt-2"
                    docKey="datasets.num_frames"
                    value={dataset.num_frames}
                    onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].num_frames`)}
                    placeholder="eg. 41"
                    min={1}
                    required
                  />
                )}
              </div>
              <div>
                <FormGroup label="Settings" className="">
                  <Checkbox
                    label="Cache Latents"
                    checked={dataset.cache_latents_to_disk || false}
                    onChange={value =>
                      setJobConfig(value, `config.process[0].datasets[${i}].cache_latents_to_disk`)
                    }
                  />
                  <Checkbox
                    label="Is Regularization"
                    checked={dataset.is_reg || false}
                    onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].is_reg`)}
                  />
                  <Checkbox
                    label="Match Base Model (Prior Regularization)"
                    docKey="datasets.prior_reg"
                    checked={dataset.prior_reg ?? false}
                    onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].prior_reg`)}
                  />
                  {modelArch?.additionalSections?.includes('datasets.do_i2v') && (
                    <Checkbox
                      label="Do I2V"
                      checked={dataset.do_i2v || false}
                      onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].do_i2v`)}
                      docKey="datasets.do_i2v"
                    />
                  )}
                  {modelArch?.additionalSections?.includes('datasets.do_audio') && (
                    <Checkbox
                      label="Do Audio"
                      checked={dataset.do_audio || false}
                      onChange={value => {
                        if (!value) {
                          setJobConfig(undefined, `config.process[0].datasets[${i}].do_audio`);
                        } else {
                          setJobConfig(value, `config.process[0].datasets[${i}].do_audio`);
                        }
                      }}
                      docKey="datasets.do_audio"
                    />
                  )}
                  {modelArch?.additionalSections?.includes('datasets.audio_normalize') && (
                    <Checkbox
                      label="Audio Normalize"
                      checked={dataset.audio_normalize || false}
                      onChange={value => {
                        if (!value) {
                          setJobConfig(undefined, `config.process[0].datasets[${i}].audio_normalize`);
                        } else {
                          setJobConfig(value, `config.process[0].datasets[${i}].audio_normalize`);
                        }
                      }}
                      docKey="datasets.audio_normalize"
                    />
                  )}
                  {modelArch?.additionalSections?.includes('datasets.audio_preserve_pitch') && (
                    <Checkbox
                      label="Audio Preserve Pitch"
                      checked={dataset.audio_preserve_pitch || false}
                      onChange={value => {
                        if (!value) {
                          setJobConfig(undefined, `config.process[0].datasets[${i}].audio_preserve_pitch`);
                        } else {
                          setJobConfig(value, `config.process[0].datasets[${i}].audio_preserve_pitch`);
                        }
                      }}
                      docKey="datasets.audio_preserve_pitch"
                    />
                  )}
                </FormGroup>
                <FormGroup label="Flipping" docKey={'datasets.flip'} className="mt-2">
                  {officialMossEdit && <p className="text-xs text-gray-400">
                    MOSS Edit flips the target, not its raw references. External masks and image alpha masks can flip with the target using fixed or same-folder references. Both require zero data-loader workers, no upscaling and no auxiliary losses. Native -masklabel sidecars are supported with the advanced MASKED_TRAINING option and zero loader workers. With fixed references, you can release encoders with flipped targets and file, alpha or native masks when captions are cached and previews are off. Same-folder release supports single-dataset runs within the limits shown under Release Encoders.
                  </p>}
                  <Checkbox
                    label={
                      <>
                        Flip X <FlipHorizontal2 className="inline-block w-4 h-4 ml-1" />
                      </>
                    }
                    checked={dataset.flip_x || false}
                    onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].flip_x`)}
                  />
                  <Checkbox
                    label={
                      <>
                        Flip Y <FlipVertical2 className="inline-block w-4 h-4 ml-1" />
                      </>
                    }
                    checked={dataset.flip_y || false}
                    onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].flip_y`)}
                  />
                  {officialMossEdit && (dataset.flip_y || dataset.caption_upside_down) && <Checkbox
                    label={'Label vertical flips “upside down”'}
                    checked={dataset.caption_upside_down === true}
                    onChange={value => setJobConfig(value || undefined, `config.process[0].datasets[${i}].caption_upside_down`)}
                  />}
                  {officialMossEdit && (dataset.flip_x || dataset.flip_y || dataset.flip_captions) && <>
                    <Checkbox
                      label="Adjust directions and lettering in flipped captions"
                      checked={dataset.flip_captions === true}
                      onChange={value => setJobConfig(value || undefined, `config.process[0].datasets[${i}].flip_captions`)}
                    />
                    <p className="text-xs text-gray-400">
                      Optional: swap common English directions and describe quoted text, including speech bubbles, as backwards, vertically mirrored or upside down. Original files, raw references and preview prompts stay unchanged. Leave off if directions describe the reference.
                    </p>
                    <p className="text-xs text-amber-300">
                      Leave this off for datasets with already mirrored lettering, such as text in reflections. The trainer cannot detect whether the original text was already backwards.
                    </p>
                  </>}
                </FormGroup>
              </div>
              <div>
                <FormGroup label="Resolutions" className="pt-2">
                  <div className="grid grid-cols-2 gap-2">
                    {[
                      [256, 512, 768],
                      [1024, 1280, 1536],
                    ].map(resGroup => (
                      <div key={resGroup[0]} className="space-y-2">
                        {resGroup.map(res => (
                          <Checkbox
                            key={res}
                            label={res.toString()}
                            checked={dataset.resolution.includes(res)}
                            onChange={value => {
                              const resolutions = dataset.resolution.includes(res)
                                ? dataset.resolution.filter(r => r !== res)
                                : [...dataset.resolution, res];
                              setJobConfig(resolutions, `config.process[0].datasets[${i}].resolution`);
                            }}
                          />
                        ))}
                      </div>
                    ))}
                  </div>
                </FormGroup>
              </div>
            </div>
          </div>
        ))}
        <button
          type="button"
          onClick={() => {
            const newDataset = objectCopy(defaultDatasetConfig);
            // automaticallt add the controls for a new dataset
            const controls = modelArch?.controls ?? [];
            newDataset.controls = controls;
            setJobConfig([...jobConfig.config.process[0].datasets, newDataset], 'config.process[0].datasets');
          }}
          className="w-full px-4 py-2 bg-gray-700 hover:bg-gray-600 rounded-lg transition-colors"
        >
          Add Dataset
        </button>
      </>
    </Card>
  );
}
