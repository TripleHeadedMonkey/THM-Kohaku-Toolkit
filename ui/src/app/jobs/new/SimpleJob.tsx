'use client';
import { useMemo } from 'react';
import {
  modelArchs,
  ModelArch,
  groupedModelOptions,
  quantizationOptions,
  defaultQtype,
  jobTypeOptions,
} from './options';
import { defaultDatasetConfig } from './jobConfig';
import { GroupedSelectOption, JobConfig, SelectOption } from '@/types';
import { objectCopy } from '@/utils/basic';
import { TextInput, SelectInput, Checkbox, FormGroup, NumberInput, SliderInput } from '@/components/formInputs';
import Card from '@/components/Card';
import { X } from 'lucide-react';
import AddSingleImageModal, { openAddImageModal } from '@/components/AddSingleImageModal';
import SampleControlImage from '@/components/SampleControlImage';
import { FlipHorizontal2, FlipVertical2 } from 'lucide-react';
import { handleModelArchChange } from './utils';
import { IoFlaskSharp } from 'react-icons/io5';
import KohakuOptions from './KohakuOptions';
import ScheduledUpdateOptions from './ScheduledUpdateOptions';
import tested from '../../../../../backend/signed_subject_preset.json';
import ResumeLearningRateField from './ResumeLearningRateField';
import ResumeTrainingControls from './ResumeTrainingControls';
import TargetNameField from './TargetNameField';
import HeldOutValidationForm from './HeldOutValidationForm';
import FirstSampleForm from './FirstSampleForm';
import SampleSigmaField from './SampleSigmaField';
import DatasetGridOptions from './DatasetGridOptions';
import { enableArcEditProfile } from './arcEditProfile';

type Props = {
  jobConfig: JobConfig;
  setJobConfig: (value: any, key: string) => void;
  status: 'idle' | 'saving' | 'success' | 'error';
  handleSubmit: (event: React.FormEvent<HTMLFormElement>) => void;
  runId: string | null;
  gpuIDs: string | null;
  setGpuIDs: (value: string | null) => void;
  gpuList: any;
  datasetOptions: any;
};

const isDev = process.env.NODE_ENV === 'development';

export default function SimpleJob({
  jobConfig,
  setJobConfig,
  handleSubmit,
  status,
  runId,
  gpuIDs,
  setGpuIDs,
  gpuList,
  datasetOptions,
}: Props) {
  const lrParams = jobConfig.config.process[0].train.lr_scheduler_params;
  const optim = jobConfig.config.process[0].train.optimizer_params;
  const restartStepsField = lrParams?.total_iters == null ? 'T_0' : 'total_iters';
  const prioritySchedule = jobConfig.config.process[0].kohaku_options?.CAPTION_PRIORITY_SCHEDULE;
  const hasCaptionPriority = Array.isArray(prioritySchedule) && prioritySchedule.length > 0;
  const modelArch = useMemo(() => {
    return modelArchs.find(a => a.name === jobConfig.config.process[0].model.arch) as ModelArch;
  }, [jobConfig.config.process[0].model.arch]);

  const jobType = useMemo(() => {
    return jobTypeOptions.find(j => j.value === jobConfig.config.process[0].type);
  }, [jobConfig.config.process[0].type]);

  const disableSections = useMemo(() => {
    let sections: string[] = [];
    if (modelArch?.disableSections) {
      sections = sections.concat(modelArch.disableSections);
    }
    if (jobType?.disableSections) {
      sections = sections.concat(jobType.disableSections);
    }
    return sections;
  }, [modelArch, jobType]);

  const isVideoModel = !!(modelArch?.group === 'video');
  const officialMossEdit = ['moss_image:edit', 'moss_image:base_edit'].includes(jobConfig.config.process[0].model.arch);
  const mossProcess = jobConfig.config.process[0];
  const isMoss = officialMossEdit || ['moss_image', 'moss_image:base'].includes(mossProcess.model.arch);
  const intelProfile = gpuList.some((gpu: { memoryMiB?: number }) => typeof gpu.memoryMiB === 'number');
  const arcEdit = mossProcess.kohaku_options?.ARC_XPU_EDIT === true;
  const arcFullExperimental = mossProcess.network?.type === 'full' &&
    mossProcess.kohaku_options?.ARC_XPU_FULL === true;
  const arcFullProbe = mossProcess.network?.type === 'full' &&
    mossProcess.kohaku_options?.ARC_XPU_FULL_PROBE === true;
  const sameFolderUnload = mossProcess.datasets.some(dataset => dataset.control_from_same_folder);
  const sameFolderMasked = Boolean(mossProcess.kohaku_options?.MASKED_TRAINING)
    || mossProcess.datasets.some(dataset => dataset.alpha_mask || dataset.mask_path || dataset.kohaku_qwen_mask_cache);
  const boundedSameFolderUnload = mossProcess.datasets.length === 1 && mossProcess.train.batch_size === 1
    && (mossProcess.train.gradient_accumulation ?? 1) === 1 && mossProcess.train.steps >= 1
    && mossProcess.train.steps <= (sameFolderMasked ? 128 : 1024);
  const releaseWithPeriodicPreviews = !sameFolderMasked
    && mossProcess.train.skip_first_sample && (!sameFolderUnload || !mossProcess.first_sample)
    && (mossProcess.sample?.samples?.length ?? 0) >= 1
    && (mossProcess.sample?.samples?.length ?? 0) + (mossProcess.first_sample?.samples?.length ?? 0) <= 8;
  const officialUnloadReady = mossProcess.train.cache_text_embeddings
    && (mossProcess.train.disable_sampling || releaseWithPeriodicPreviews)
    && !mossProcess.train.train_text_encoder && (mossProcess.kohaku_options?.NUM_WORKERS ?? 0) === 0
    && mossProcess.datasets.every(dataset => !dataset.caption_dropout_rate)
    && (!sameFolderUnload || boundedSameFolderUnload);


  const numTopCards = useMemo(() => {
    let count = 4; // job settings, model config, target config, save config
    if (modelArch?.additionalSections?.includes('model.multistage')) {
      count += 1; // add multistage card
    }
    if (!disableSections.includes('model.quantize')) {
      count += 1; // add quantization card
    }
    if (!disableSections.includes('slider')) {
      count += 1; // add slider card
    }
    return count;
  }, [modelArch, disableSections]);

  let topBarClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 xl:grid-cols-4 gap-6';

  if (numTopCards == 5) {
    topBarClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5 gap-6';
  }
  if (numTopCards == 6) {
    topBarClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-3 2xl:grid-cols-6 gap-6';
  }

  const numTrainingCols = useMemo(() => {
    let count = 4;
    if (!disableSections.includes('train.diff_output_preservation')) {
      count += 1;
    }
    return count;
  }, [disableSections]);

  let trainingBarClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6';

  if (numTrainingCols == 5) {
    trainingBarClass = 'grid grid-cols-1 md:grid-cols-3 lg:grid-cols-5 gap-6';
  }

  const stockUIntX = [7, 6, 5, 4, 3, 2].map(bits => ({
    value: bits === 4 ? 'stock_uint4' : `uint${bits}`,
    label: `UIntX ${bits}-bit (convert on load)`,
  }));
  const usingStockUIntX = isMoss && !officialMossEdit && mossProcess.model.quantize
    && stockUIntX.some(option => option.value === mossProcess.model.qtype);
  const transformerQuantizationOptions: GroupedSelectOption[] | SelectOption[] = useMemo(() => {
    if (isMoss) {
      const options: SelectOption[] = [
        { value: '', label: 'None' },
        { value: 'qfloat8', label: 'FP8 (weight only)' },
        { value: 'convrot8', label: 'INT8 ConvRot' },
        { value: 'uint4', label: 'W4A8 (prepared checkpoint)' },
      ];
      if (!officialMossEdit) {
        options.push({ value: 'int8', label: 'INT8 (weight only)' });
        options.push(...[7, 6, 5, 4, 3, 2].map(bits => ({
          value: bits === 4 ? 'stock_uint4' : `uint${bits}`,
          label: `UIntX ${bits}-bit (convert on load)`,
        })));
      }
      return options;
    }
    const hasARA = modelArch?.accuracyRecoveryAdapters && Object.keys(modelArch.accuracyRecoveryAdapters).length > 0;
    if (!hasARA) {
      return quantizationOptions;
    }
    let newQuantizationOptions = [
      {
        label: 'Standard',
        options: [quantizationOptions[0], quantizationOptions[1]],
      },
    ];

    // add ARAs if they exist for the model
    let ARAs: SelectOption[] = [];
    if (modelArch.accuracyRecoveryAdapters) {
      for (const [label, value] of Object.entries(modelArch.accuracyRecoveryAdapters)) {
        ARAs.push({ value, label });
      }
    }
    if (ARAs.length > 0) {
      newQuantizationOptions.push({
        label: 'Accuracy Recovery Adapters',
        options: ARAs,
      });
    }

    let additionalQuantizationOptions: SelectOption[] = [];
    // add the quantization options if they are not already included
    for (let i = 2; i < quantizationOptions.length; i++) {
      const option = quantizationOptions[i];
      additionalQuantizationOptions.push(option);
    }
    if (additionalQuantizationOptions.length > 0) {
      newQuantizationOptions.push({
        label: 'Additional Quantization Options',
        options: additionalQuantizationOptions,
      });
    }
    return newQuantizationOptions;
  }, [modelArch, isMoss, officialMossEdit]);

  return (
    <>
      <form onSubmit={handleSubmit} className="space-y-8">
        <div className={topBarClass}>
          <Card title="Job">
            <TextInput
              label="Training Name"
              value={jobConfig.config.name}
              docKey="config.name"
              onChange={value => setJobConfig(value, 'config.name')}
              placeholder="Enter training name"
              disabled={runId !== null}
              required
            />
            <SelectInput
              label="GPU ID"
              value={`${gpuIDs}`}
              docKey="gpuids"
              onChange={value => setGpuIDs(value)}
              options={gpuList.map((gpu: any) => ({ value: `${gpu.index}`, label: `#${gpu.index} ${gpu.name}` }))}
            />
            {disableSections.includes('trigger_word') ? null : (
              <TextInput
                label="Trigger Word"
                value={jobConfig.config.process[0].trigger_word || ''}
                docKey="config.process[0].trigger_word"
                onChange={(value: string | null) => {
                  if (value?.trim() === '') {
                    value = null;
                  }
                  setJobConfig(value, 'config.process[0].trigger_word');
                }}
                placeholder=""
                required
              />
            )}
            {(jobConfig.config.process[0].trigger_word || jobConfig.config.process[0].datasets?.some(dataset => dataset.trigger_word)) && <label className="flex items-center gap-2 text-sm mt-2">
              <input type="checkbox" checked={jobConfig.config.process[0].preserve_trigger_on_caption_dropout !== false}
                onChange={event => setJobConfig(event.target.checked, 'config.process[0].preserve_trigger_on_caption_dropout')} />
              Keep trigger word when a caption is dropped
            </label>}
          </Card>

          {/* Model Configuration Section */}
          <Card title="Model">
            <KohakuOptions group="model" jobConfig={jobConfig} setJobConfig={setJobConfig} />
            {officialMossEdit && <div className="mt-2 rounded bg-gray-900 p-3">
              <p className="text-sm text-gray-400">Control folders match the target filename without its extension.
                {arcEdit ? ' Intel XPU Edit uses cached conditioning and requires both fixed control images for every target.' : ' Start with batch one, frozen 9B and both caches off.'}</p>
              {(intelProfile || arcEdit) && <div className="mt-2 space-y-1">
                <Checkbox label="Intel XPU Edit LoRA (experimental)" checked={arcEdit}
                  disabled={Boolean(runId) || !intelProfile} onChange={enabled => {
                    if (enabled) {
                      setJobConfig(enableArcEditProfile(mossProcess), 'config.process[0]');
                    } else {
                      const options = {...mossProcess.kohaku_options};
                      delete options.ARC_XPU_EDIT;
                      setJobConfig(options, 'config.process[0].kohaku_options');
                    }
                  }} />
                <p className="text-xs text-gray-400">Applies a 128px LoRA starter recipe, with two fixed control folders,
                  plain PyTorch, CPU conditioning and system-memory offloading. Choose BF16 model weights
                  and a local frozen 9B text encoder. In-training previews are disabled for this profile.</p>
              </div>}
              <Checkbox label="AI Toolkit text-only cached dropout"
                checked={jobConfig.config.process[0].model.model_kwargs?.dropout_text_only === true}
                onChange={value => setJobConfig(value,'config.process[0].model.model_kwargs.dropout_text_only')} />
              <p className="text-xs text-gray-400">A dropped cached caption uses plain text or the trigger. The latent references remain active.</p>
              <Checkbox label="Isolate edit reference attention" checked={jobConfig.config.process[0].model.model_kwargs?.kv_cache !== false}
                onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.kv_cache')} />
            </div>}
            {jobConfig.config.process[0].model.arch?.split(':')[0] === 'moss_image' && (
              <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
                <NumberInput label="Maximum encoded text tokens" min={16} max={32768} placeholder="Trainer default"
                  value={jobConfig.config.process[0].model.model_kwargs?.max_text_length}
                  onChange={value => setJobConfig(value ?? undefined, 'config.process[0].model.model_kwargs.max_text_length')} />
                <NumberInput label="Preview sigma shift" min={0.001} placeholder="Trainer default"
                  value={jobConfig.config.process[0].model.model_kwargs?.sample_shift}
                  onChange={value => setJobConfig(value ?? undefined, 'config.process[0].model.model_kwargs.sample_shift')} />
              </div>
            )}
            <SelectInput
              label="Model Architecture"
              value={jobConfig.config.process[0].model.arch}
              onChange={value => {
                handleModelArchChange(jobConfig.config.process[0].model.arch, value, jobConfig, setJobConfig);
              }}
              options={groupedModelOptions}
            />
            <TextInput
              label="Name or Path"
              value={jobConfig.config.process[0].model.name_or_path}
              docKey="config.process[0].model.name_or_path"
              onChange={(value: string | null) => {
                if (value?.trim() === '') {
                  value = null;
                }
                setJobConfig(value, 'config.process[0].model.name_or_path');
              }}
              placeholder="Local path, Hugging Face repo ID, or model page link"
              required
            />
            {modelArch?.additionalSections?.includes('model.assistant_lora_path') && (
              <TextInput
                label="Training Adapter Path"
                value={jobConfig.config.process[0].model.assistant_lora_path ?? ''}
                docKey="config.process[0].model.assistant_lora_path"
                onChange={(value: string | undefined) => {
                  if (value?.trim() === '') {
                    value = undefined;
                  }
                  setJobConfig(value, 'config.process[0].model.assistant_lora_path');
                }}
                placeholder=""
              />
            )}
            {modelArch?.additionalSections?.includes('model.low_vram') && (
              <FormGroup label="Options">
                <Checkbox
                  label="Low VRAM"
                  checked={jobConfig.config.process[0].model.low_vram}
                  onChange={value => setJobConfig(value, 'config.process[0].model.low_vram')}
                />
              </FormGroup>
            )}
            {modelArch?.additionalSections?.includes('model.qie.match_target_res') && (
              <Checkbox
                label="Match Target Res"
                docKey="model.qie.match_target_res"
                checked={jobConfig.config.process[0].model.model_kwargs.match_target_res}
                onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.match_target_res')}
              />
            )}
            {modelArch?.additionalSections?.includes('model.layer_offloading') && (
              <>
                <Checkbox
                  label={
                    <>
                      Layer Offloading <IoFlaskSharp className="inline text-yellow-500" name="Experimental" />{' '}
                    </>
                  }
                  checked={jobConfig.config.process[0].model.layer_offloading || false}
                  onChange={value => setJobConfig(value, 'config.process[0].model.layer_offloading')}
                  docKey="model.layer_offloading"
                />
                {jobConfig.config.process[0].model.layer_offloading && (
                  <div className="pt-2">
                    <SliderInput
                      label="Transformer Offload %"
                      value={Math.round(
                        (jobConfig.config.process[0].model.layer_offloading_transformer_percent ?? 1) * 100,
                      )}
                      onChange={value =>
                        setJobConfig(value * 0.01, 'config.process[0].model.layer_offloading_transformer_percent')
                      }
                      min={0}
                      max={100}
                      step={1}
                    />
                    <SliderInput
                      label="Text Encoder Offload %"
                      value={Math.round(
                        (jobConfig.config.process[0].model.layer_offloading_text_encoder_percent ?? 1) * 100,
                      )}
                      onChange={value =>
                        setJobConfig(value * 0.01, 'config.process[0].model.layer_offloading_text_encoder_percent')
                      }
                      min={0}
                      max={100}
                      step={1}
                    />
                  </div>
                )}
              </>
            )}
          </Card>
          {disableSections.includes('model.quantize') ? null : (
            <Card title="Quantization">
              <SelectInput
                label="Transformer"
                value={mossProcess.model.quantize ? (isMoss && mossProcess.model.qtype === 'float8' ? 'qfloat8' : mossProcess.model.qtype) : ''}
                onChange={value => {
                  if (value === '') {
                    setJobConfig(false, 'config.process[0].model.quantize');
                    value = defaultQtype;
                  } else {
                    setJobConfig(true, 'config.process[0].model.quantize');
                  }
                  setJobConfig(value, 'config.process[0].model.qtype');
                }}
                options={transformerQuantizationOptions}
              />
              {usingStockUIntX && <p className="text-xs text-gray-400">
                Converts the frozen transformer from dense weights on load. Use 256px Base BF16 LoRA,
                AdamW with MSE, one image per update, ring streaming and no previews, masks or extra losses.
                Keep the same bit width when resuming. This is not a prepared W4A8 checkpoint.
              </p>}
              <SelectInput
                label={isMoss ? "Text Encoder Quantization (optional)" : "Text Encoder"}
                docKey={isMoss ? "moss.text_encoder_quantization" : null}
                value={jobConfig.config.process[0].model.quantize_te ? jobConfig.config.process[0].model.qtype_te : ''}
                onChange={value => {
                  if (value === '') {
                    setJobConfig(false, 'config.process[0].model.quantize_te');
                    value = defaultQtype;
                  } else {
                    setJobConfig(true, 'config.process[0].model.quantize_te');
                  }
                  setJobConfig(value, 'config.process[0].model.qtype_te');
                }}
                options={isMoss ? quantizationOptions
                  .filter(option => ["", "qfloat8", "convrot8", "uint4"].includes(option.value)
                    || option.value === mossProcess.model.qtype_te && mossProcess.model.quantize_te)
                  .map(option => ({
                    ...option,
                    label: option.value === "" ? "None (recommended with BF16 weights)"
                      : option.value === "qfloat8" ? "Float8 (optional)"
                      : option.value === "uint4" ? "W4A8 (requires pre-quantized weights)" : option.label,
                  })) : quantizationOptions}
              />
            </Card>
          )}
          {modelArch?.additionalSections?.includes('model.multistage') && (
            <Card title="Multistage">
              <FormGroup label="Stages to Train" docKey={'model.multistage'}>
                <Checkbox
                  label="High Noise"
                  checked={jobConfig.config.process[0].model.model_kwargs?.train_high_noise || false}
                  onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.train_high_noise')}
                />
                <Checkbox
                  label="Low Noise"
                  checked={jobConfig.config.process[0].model.model_kwargs?.train_low_noise || false}
                  onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.train_low_noise')}
                />
              </FormGroup>
              <NumberInput
                label="Switch Every"
                value={jobConfig.config.process[0].train.switch_boundary_every}
                onChange={value => setJobConfig(value, 'config.process[0].train.switch_boundary_every')}
                placeholder="eg. 1"
                docKey={'train.switch_boundary_every'}
                min={1}
                required
              />
            </Card>
          )}
          <Card title="Target">
            <SelectInput
              label="Target Type"
              value={jobConfig.config.process[0].network?.type ?? 'lora'}
              onChange={value => {
                const network = jobConfig.config.process[0].network;
                const updated = value === 'lora' ? {...network, type:value}
                  : {...network, type:value, dropout:undefined, pretrained_lora_path:undefined};
                if (value === 'full' && intelProfile) {
                  const options = {...mossProcess.kohaku_options};
                  delete options.LOW_VRAM_FULL;
                  delete options.ALLOW_RESUME_ATTENTION_CHANGE;
                  setJobConfig({
                    ...mossProcess,
                    model: {...mossProcess.model, quantize:false, layer_offloading:false},
                    datasets: mossProcess.datasets,
                    network: updated,
                    kohaku_options: {...options, ARC_XPU_FULL:true, TRAIN_ATTENTION_BACKEND:'math'},
                    train: {...mossProcess.train, batch_size:1, gradient_accumulation:1,
                      dtype:'bf16', loss_type:'mse', optimizer:'adafactor', optimizer_params:{},
                      timestep_type:'linear', lr:0.0001, max_grad_norm:0, do_cfg:false,
                      train_unet:true, train_text_encoder:false, disable_sampling:true},
                    save: {...mossProcess.save, save_format:'comfy', max_step_saves_to_keep:1},
                  }, 'config.process[0]');
                  return;
                }
                if (value !== 'full' && (mossProcess.kohaku_options?.ARC_XPU_FULL === true || mossProcess.kohaku_options?.ARC_XPU_FULL_PROBE === true || mossProcess.kohaku_options?.LOW_VRAM_FULL === true || mossProcess.kohaku_options?.TRAIN_ATTENTION_BACKEND || mossProcess.kohaku_options?.ALLOW_RESUME_ATTENTION_CHANGE)) {
                  const options = {...mossProcess.kohaku_options};
                  delete options.LOW_VRAM_FULL;
                  delete options.TRAIN_ATTENTION_BACKEND;
                  delete options.ARC_XPU_FULL_PROBE;
                  delete options.ARC_XPU_FULL;
                  delete options.ALLOW_RESUME_ATTENTION_CHANGE;
                  setJobConfig({...mossProcess, network:updated, kohaku_options:options},
                    'config.process[0]');
                } else {
                  setJobConfig(updated, 'config.process[0].network');
                }
              }}
              options={[
                { value: 'lora', label: 'LoRA' },
                    { value: 'loha', label: 'LoHa' },
                { value: 'lokr', label: 'LoKr' },
                ...(intelProfile
                  ? (isMoss && !officialMossEdit && (!runId || arcFullExperimental || arcFullProbe)
                    ? [{ value: 'full', label: 'Full Model (Intel XPU, experimental)' }] : [])
                  : (isMoss && mossProcess.model.arch !== 'moss_image:edit'
                    ? [{ value: 'full', label: 'Full Model (BF16 Adafactor)' }] : [])),
              ]}
            />
            {(arcFullExperimental || arcFullProbe) && (
              <div className="space-y-2 text-xs text-gray-400">
                <p>Experimental Intel XPU Full Model: plain PyTorch with system-memory offloading.
                  MOSS Base, local BF16 weights, and a local text encoder and VAE. The A380 was the test
                  hardware, not a requirement. Resolutions, previews, saving and resume outside
                  the smoke test are unverified on Intel.</p>
                {!runId && <Checkbox label="Use the verified 128px six-step smoke test (no previews, weights, or checkpoints)"
                  checked={arcFullProbe} onChange={enabled => setJobConfig({
                    ...mossProcess,
                    datasets: enabled ? mossProcess.datasets.map(d => ({...d, resolution:[128]})) : mossProcess.datasets,
                    kohaku_options: {...mossProcess.kohaku_options, ARC_XPU_FULL:true,
                      ARC_XPU_FULL_PROBE:enabled, TRAIN_ATTENTION_BACKEND:'math'},
                    train: enabled ? {...mossProcess.train, steps:6, disable_sampling:true} : mossProcess.train,
                  }, 'config.process[0]')} />}
                {!arcFullProbe && <SelectInput label="Intel training attention"
                  value={String(mossProcess.kohaku_options?.TRAIN_ATTENTION_BACKEND ?? 'math')}
                  options={[{value:'math',label:'PyTorch Math'},{value:'auto',label:'PyTorch Auto (experimental)'}]}
                  onChange={value => setJobConfig(value, 'config.process[0].kohaku_options.TRAIN_ATTENTION_BACKEND')} />}
                <a className="underline" href="https://github.com/TripleHeadedMonkey/THM-Kohaku-Toolkit/issues"
                  target="_blank" rel="noreferrer">Report Intel Arc feedback on GitHub</a>
              </div>
            )}
            {mossProcess.network?.type === 'full' && !arcFullExperimental && !arcFullProbe && (
              <div className="space-y-2 text-xs text-gray-400">
                <p>Choose a local unquantized BF16 MOSS file. This trains and exports the backbone, not an adapter.
                  Budget about 23 GiB of free output space. This profile keeps one checkpoint and uses no gradient clipping.</p>
                <div className="space-y-1">
                  <label htmlFor="moss-train-attention" className="block text-gray-200">Training attention</label>
                  <select id="moss-train-attention" aria-describedby="moss-train-attention-help"
                    className="rounded bg-gray-800 p-2 text-gray-100"
                    value={String(mossProcess.kohaku_options?.TRAIN_ATTENTION_BACKEND ?? 'preset')}
                    onChange={e => setJobConfig(e.target.value, 'config.process[0].kohaku_options.TRAIN_ATTENTION_BACKEND')}>
                    <option value="preset">Preset default</option>
                    <option value="auto">PyTorch Auto</option>
                    <option value="math">PyTorch Math (tiled reference)</option>
                    <option value="efficient">PyTorch Efficient (CUDA)</option>
                    <option value="efficient_strict">PyTorch Efficient, strict determinism (CUDA)</option>
                    <option value="cudnn">PyTorch cuDNN (CUDA)</option>
                  </select>
                  {runId && <label className="block text-gray-200">
                    <input type="checkbox" className="mr-2"
                      checked={mossProcess.kohaku_options?.ALLOW_RESUME_ATTENTION_CHANGE === true}
                      onChange={e => setJobConfig(e.target.checked,
                        'config.process[0].kohaku_options.ALLOW_RESUME_ATTENTION_CHANGE')} />
                    Allow a different attention backend when resuming
                  </label>}
                  <p id="moss-train-attention-help" title="Lock an attention backend for repeatable testing. A lock alone does not guarantee bitwise results. Benchmarks depend on GPU, PyTorch build and input size.">
                    Preset default keeps the existing regular routing and low-VRAM Math. Auto lets PyTorch choose.
                    Lock a backend for controlled comparisons. An explicit resume switch keeps the saved optimizer but can change results. Math and strict Efficient repeated in
                    our tested setups; a lock alone is not a guarantee. Benchmark the working choices on your GPU and PyTorch
                    build for step time, peak memory and restart repeatability. CUDA-only choices are not Intel XPU claims.
                  </p>
                </div>
                <div className="flex flex-wrap gap-2">
                {[false, true].map(lowVram => (
                <button key={String(lowVram)} type="button"
                  aria-pressed={(mossProcess.kohaku_options?.LOW_VRAM_FULL === true) === lowVram}
                  className="rounded bg-gray-800 px-2 py-1 text-gray-100 hover:bg-gray-700"
                  onClick={() => setJobConfig({
                    ...mossProcess,
                    model: { ...mossProcess.model, quantize: false, layer_offloading: false },
                    datasets: mossProcess.datasets.map(d => ({ ...d, resolution: [lowVram ? 512 : 256] })),
                    kohaku_options: { ...mossProcess.kohaku_options, LOW_VRAM_FULL: lowVram },
                    train: { ...mossProcess.train, batch_size: 1, gradient_accumulation: 1, dtype: 'bf16',
                      loss_type: 'mse', do_cfg: false, diffusion_feature_extractor_path: null, target_norm_std: false, do_fft_loss: false, do_fft_velocity_equiv_weight: false, t0_loss_target: false, t0_velocity_equiv_weight: false,
                      optimizer: 'adafactor', optimizer_params: {}, lr: 0.0001, timestep_type: 'linear', max_grad_norm: 0,
                      cache_text_embeddings: !lowVram, disable_sampling: true, train_unet: true, train_text_encoder: false },
                    save: { ...mossProcess.save, save_format: 'comfy', max_step_saves_to_keep: 1 },
                  }, 'config.process[0]')}>
                  {lowVram ? 'Apply 512px Low-VRAM settings' : 'Apply tested Full Model settings'}
                </button>
                ))}
                </div>
                {mossProcess.kohaku_options?.LOW_VRAM_FULL === true &&
                  <p>Low-VRAM Full Model is opt-in. It offloads transformer blocks to system RAM,
                    uses more RAM, and disables previews. Tested on a 3090; physical 8 GB cards are not verified.</p>}
                <p>Sets 256px, batch/accumulation one, BF16 Adafactor at 0.0001, Linear, cached captions and no previews. {officialMossEdit ? 'Use one dataset with two fixed reference folders and default reference handling. You can choose 256px or 768px.' : 'For Base, 768px and 1024px both support one 1024px preview row with a constant schedule.'}</p>
              </div>
            )}
            {jobConfig.config.process[0].network?.type == 'lokr' && (
              <>
              <Checkbox label="Full-rank LoKr" checked={jobConfig.config.process[0].network?.lokr_full_rank ?? false}
                onChange={value => setJobConfig(value, 'config.process[0].network.lokr_full_rank')} />
              {!jobConfig.config.process[0].network?.lokr_full_rank && <NumberInput label="Linear Rank"
                value={jobConfig.config.process[0].network?.linear ?? 8} min={1} max={1024}
                onChange={value => {
                  setJobConfig(value, 'config.process[0].network.linear');
                  setJobConfig(value, 'config.process[0].network.linear_alpha');
                }} />}
              <SelectInput
                label="LoKr Factor"
                value={`${jobConfig.config.process[0].network?.lokr_factor ?? -1}`}
                onChange={value => setJobConfig(parseInt(value), 'config.process[0].network.lokr_factor')}
                options={[
                  { value: '-1', label: 'Auto' },
                  { value: '4', label: '4' },
                  { value: '8', label: '8' },
                  { value: '16', label: '16' },
                  { value: '32', label: '32' },
                ]}
              />
              </>
            )}
            {(jobConfig.config.process[0].network?.type == 'lora' || jobConfig.config.process[0].network?.type == 'loha') && (
              <>
                <NumberInput
                  label="Linear Rank"
                  value={jobConfig.config.process[0].network.linear}
                  onChange={value => {
                    console.log('onChange', value);
                    setJobConfig(value, 'config.process[0].network.linear');
                    setJobConfig(value, 'config.process[0].network.linear_alpha');
                  }}
                  placeholder="eg. 16"
                  min={0}
                  max={1024}
                  required
                />
                {jobConfig.config.process[0].network?.type === 'lora' && (
                  <>
                    <TextInput
                      label="Pretrained MOSS LoRA (.safetensors)"
                      value={jobConfig.config.process[0].network.pretrained_lora_path ?? ''}
                      docKey="network.pretrained_lora_path"
                      onChange={value => setJobConfig(value || undefined, 'config.process[0].network.pretrained_lora_path')}
                    />
                    <NumberInput label="LoRA activation dropout" docKey="network.dropout" min={0} max={0.999}
                      value={jobConfig.config.process[0].network.dropout ?? 0}
                      onChange={value => setJobConfig(value ?? 0, 'config.process[0].network.dropout')} />
                  </>
                )}
                {!isVideoModel && <>
                  <TargetNameField label="Only train matching adapter modules"
                    values={jobConfig.config.process[0].network.network_kwargs?.only_if_contains}
                    onCommit={parts => setJobConfig(parts.length ? parts : null, 'config.process[0].network.network_kwargs.only_if_contains')} />
                  <TargetNameField label="Exclude matching adapter modules"
                    values={jobConfig.config.process[0].network.network_kwargs?.ignore_if_contains}
                    onCommit={parts => setJobConfig(parts, 'config.process[0].network.network_kwargs.ignore_if_contains')} />
                </>}
                {disableSections.includes('network.conv') ? null : (
                  <NumberInput
                    label="Conv Rank"
                    value={jobConfig.config.process[0].network.conv}
                    onChange={value => {
                      console.log('onChange', value);
                      setJobConfig(value, 'config.process[0].network.conv');
                      setJobConfig(value, 'config.process[0].network.conv_alpha');
                    }}
                    placeholder="eg. 16"
                    min={0}
                    max={1024}
                  />
                )}
              </>
            )}
          </Card>
          {!disableSections.includes('slider') && (
            <Card title="Slider">
              <TextInput
                label="Target Class"
                className=""
                value={jobConfig.config.process[0].slider?.target_class ?? ''}
                onChange={value => setJobConfig(value, 'config.process[0].slider.target_class')}
                placeholder="eg. person"
              />
              <TextInput
                label="Positive Prompt"
                className=""
                value={jobConfig.config.process[0].slider?.positive_prompt ?? ''}
                onChange={value => setJobConfig(value, 'config.process[0].slider.positive_prompt')}
                placeholder="eg. person who is happy"
              />
              <TextInput
                label="Negative Prompt"
                className=""
                value={jobConfig.config.process[0].slider?.negative_prompt ?? ''}
                onChange={value => setJobConfig(value, 'config.process[0].slider.negative_prompt')}
                placeholder="eg. person who is sad"
              />
              <TextInput
                label="Anchor Class"
                className=""
                value={jobConfig.config.process[0].slider?.anchor_class ?? ''}
                onChange={value => setJobConfig(value, 'config.process[0].slider.anchor_class')}
                placeholder=""
              />
            </Card>
          )}
          <Card title="Save">
            <SelectInput label="Export Format" value={jobConfig.config.process[0].save.save_format}
              onChange={value => setJobConfig(value, 'config.process[0].save.save_format')}
              options={[{value:'comfy', label:'ComfyUI'}, {value:'diffusers', label:'Diffusers (not yet supported)'}]} />
            <SelectInput
              label="Data Type"
              value={jobConfig.config.process[0].save.dtype}
              onChange={value => setJobConfig(value, 'config.process[0].save.dtype')}
              options={[
                { value: 'bf16', label: 'BF16' },
                { value: 'fp16', label: 'FP16' },
                { value: 'fp32', label: 'FP32' },
              ]}
            />
            <NumberInput
              label="Save Every"
              value={jobConfig.config.process[0].save.save_every}
              onChange={value => setJobConfig(value, 'config.process[0].save.save_every')}
              placeholder="eg. 250"
              min={1}
              required
            />
            <NumberInput
              label="Max Step Saves to Keep"
              value={jobConfig.config.process[0].save.max_step_saves_to_keep}
              onChange={value => setJobConfig(value, 'config.process[0].save.max_step_saves_to_keep')}
              placeholder="eg. 4"
              min={1}
              required
            />
          </Card>
        </div>
        <div>
          <Card title="Training">
            <KohakuOptions group="training" jobConfig={jobConfig} setJobConfig={setJobConfig} />
            {isMoss && !officialMossEdit && mossProcess.kohaku_options?.EDIT_TRAINING !== true &&
              <ScheduledUpdateOptions process={mossProcess} set={setJobConfig} />}
            {mossProcess.model.arch === 'moss_image:base' && mossProcess.train.optimizer === 'automagic3' &&
              <button type="button" className="mb-3 mr-2 rounded border border-gray-500 px-3 py-1 text-sm hover:bg-gray-700"
                onClick={() => setJobConfig({ ...optim, ...tested.automagic3 }, 'config.process[0].train.optimizer_params')}>
                Apply tested non-fused Automagic3 settings
              </button>}
            {mossProcess.model.arch === 'moss_image:base' && (
              mossProcess.network?.type === 'loha' || mossProcess.network?.type === 'lora'
            ) && <button type="button" className="mb-3 rounded border border-gray-500 px-3 py-1 text-sm hover:bg-gray-700"
              onClick={() => setJobConfig(
                mossProcess.network?.type === 'loha' ? tested.adapter.loha.starting_lr : tested.adapter.lora.starting_lr,
                'config.process[0].train.lr',
              )}>
              Apply tested {mossProcess.network?.type === 'loha' ? 'LoHa' : 'LoRA'} starting learning rate
            </button>}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mb-4">
              <SelectInput label="Learning Rate Schedule" value={jobConfig.config.process[0].train.lr_scheduler ?? 'constant'}
                onChange={value => {
                  setJobConfig(value, 'config.process[0].train.lr_scheduler');
                  setJobConfig(value === 'step' ? {step_size:1} : {}, 'config.process[0].train.lr_scheduler_params');
                }} options={[{value:'constant',label:'Constant'}, {value:'constant_with_warmup',label:'Constant with warmup'}, {value:'cosine',label:'Cosine'}, {value:'cosine_with_restarts',label:'Cosine with restarts'}, {value:'linear',label:'Linear'}, {value:'step',label:'Step'}]} />
              {jobConfig.config.process[0].train.lr_scheduler === 'constant' && <>
                <NumberInput label="Initial learning rate factor" min={0.000001} max={1} value={lrParams?.factor ?? 1}
                  onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.factor')} />
                {Boolean(lrParams?.factor && lrParams.factor < 1) && <NumberInput label="Updates before full learning rate" min={1}
                  value={lrParams?.total_iters ?? jobConfig.config.process[0].train.steps}
                  onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.total_iters')} />}
              </>}
              {jobConfig.config.process[0].train.lr_scheduler === 'constant_with_warmup' && <NumberInput
                label="Warmup Steps" min={0} value={jobConfig.config.process[0].train.lr_scheduler_params?.num_warmup_steps ?? 1000}
                onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.num_warmup_steps')} />}
              {jobConfig.config.process[0].train.lr_scheduler === 'cosine_with_restarts' && <>
                <NumberInput label="First cosine cycle (updates)" min={1} value={lrParams?.[restartStepsField] ?? jobConfig.config.process[0].train.steps}
                  onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.' + restartStepsField)} />
                <NumberInput label="Cycle length multiplier" min={1} value={jobConfig.config.process[0].train.lr_scheduler_params?.T_mult ?? 1}
                  onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.T_mult')} />
                <NumberInput label="Minimum learning rate" min={0} value={jobConfig.config.process[0].train.lr_scheduler_params?.eta_min ?? 0}
                  onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.eta_min')} />
              </>}
              {jobConfig.config.process[0].train.lr_scheduler === 'linear' && <>
                <NumberInput label="Starting LR factor" min={0} value={jobConfig.config.process[0].train.lr_scheduler_params?.start_factor ?? 1/3}
                  onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.start_factor')} />
                <NumberInput label="Ending LR factor" min={0} value={jobConfig.config.process[0].train.lr_scheduler_params?.end_factor ?? 1}
                  onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.end_factor')} />
              </>}
              {jobConfig.config.process[0].train.lr_scheduler === 'step' && <>
                <NumberInput label="Steps between LR changes" min={1} value={jobConfig.config.process[0].train.lr_scheduler_params?.step_size ?? 1}
                  onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.step_size')} />
                <NumberInput label="LR multiplier" min={0} value={jobConfig.config.process[0].train.lr_scheduler_params?.gamma ?? 0.1}
                  onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler_params.gamma')} />
              </>}
            </div>
            {!isVideoModel && <HeldOutValidationForm
              config={jobConfig.config.process[0].train.validation_config}
              onCommit={value => setJobConfig(value, 'config.process[0].train.validation_config')} />}
            <div className={trainingBarClass}>
              <div>
                <NumberInput
                  label="Batch Size"
                  value={jobConfig.config.process[0].train.batch_size}
                  onChange={value => setJobConfig(value, 'config.process[0].train.batch_size')}
                  placeholder="eg. 4"
                  min={1}
                  required
                />
                <NumberInput
                  label="Gradient Accumulation"
                  className="pt-2"
                  value={jobConfig.config.process[0].train.gradient_accumulation}
                  onChange={value => setJobConfig(value, 'config.process[0].train.gradient_accumulation')}
                  placeholder="eg. 1"
                  min={1}
                  required
                />
                <NumberInput
                  label="Steps"
                  className="pt-2"
                  value={jobConfig.config.process[0].train.steps}
                  onChange={value => setJobConfig(value, 'config.process[0].train.steps')}
                  placeholder="eg. 2000"
                  min={1}
                  required
                />
              </div>
              <div>
                <SelectInput
                  label="Optimizer"
                  value={jobConfig.config.process[0].train.optimizer}
                  onChange={value => {
                    const train = jobConfig.config.process[0].train;
                    const scopedAdaptives = ['automagic', 'automagic2', 'automagicexperiment'];
                    if (value === train.optimizer && (value === 'adamconvrot' || scopedAdaptives.includes(value))) return;
                    if (scopedAdaptives.includes(value) || scopedAdaptives.includes(train.optimizer)) {
                      setJobConfig({ ...train, optimizer: value, optimizer_params: {
                        ...(optim.weight_decay !== undefined ? { weight_decay: optim.weight_decay } : {}),
                        ...(value === 'adamconvrot' ? { qtype: 'convrot8' } : {}),
                        ...(value === 'automagicexperiment' ? { fused: false, polarity_history: 4, betas: [0, 0.999] } : {}),
                      } }, 'config.process[0].train');
                      return;
                    }
                    if (value === 'adamconvrot' || train.optimizer === 'adamconvrot') {
                      const { weight_decay, eps, betas } = optim;
                      setJobConfig({ ...train, optimizer: value, optimizer_params: {
                        ...(weight_decay !== undefined ? { weight_decay } : {}),
                        ...(eps !== undefined ? { eps } : {}),
                        ...(value !== 'automagic3' && betas ? { betas } : {}),
                        ...(value === 'adamconvrot' ? { qtype: 'convrot8' } : {}),
                      } }, 'config.process[0].train');
                      return;
                    }
                    if (jobConfig.config.process[0].train.optimizer === 'prodigy' && value !== 'prodigy') {
                      setJobConfig({weight_decay:optim.weight_decay,
                        ...(optim.eps !== undefined ? {eps:optim.eps} : {}),
                        ...(value !== 'automagic3' && optim.betas ? {betas:optim.betas} : {})},
                        'config.process[0].train.optimizer_params');
                    }
                    setJobConfig(value, 'config.process[0].train.optimizer');
                  }}
                  options={[
                    { value: 'adam', label: 'Adam' },
                    { value: 'adam8bit', label: 'Adam 8-bit' },
                    { value: 'adamw8bit', label: 'AdamW8Bit' },
                    { value: 'adagrad', label: 'Adagrad' },
                    { value: 'adafactor', label: 'Adafactor (external schedule)' },
                    { value: 'lion', label: 'Lion' },
                    { value: 'lion8bit', label: 'Lion 8-bit' },
                    { value: 'ademamix8bit', label: 'AdEMAMix 8-bit' },
                    ...(isMoss && !officialMossEdit && mossProcess.network?.type !== 'full' ? [
                      { value: 'dadaptationadam', label: 'D-Adaptation Adam (Base LoRA)' },
                      { value: 'dadaptationlion', label: 'D-Adaptation Lion (Base LoRA)' },
                      { value: 'prodigy8bit', label: 'Prodigy 8-bit state (Base LoRA)' },
                      { value: 'automagic', label: 'Legacy Automagic (Base LoRA)' },
                      { value: 'automagicexperiment', label: 'Experimental Automagic (Base LoRA)' },
                      { value: 'automagic2', label: 'Automagic2 (Base LoRA, fused)' },
                      { value: 'automagic4', label: 'Automagic4 (Base LoRA, non-fused)' },
                      { value: 'adamconvrot', label: 'AdamConvRot (Base LoRA)' },
                    ] : []),
                    { value: 'adamw', label: 'AdamW' },
                    { value: 'prodigy', label: 'Prodigy' },
                    { value: 'automagic3', label: 'Automagic3' },
                  ]}
                />
                <NumberInput
                  label="Learning Rate"
                  className="pt-2"
                  value={jobConfig.config.process[0].train.lr}
                  onChange={value => setJobConfig(value, 'config.process[0].train.lr')}
                  placeholder="eg. 0.0001"
                  min={0}
                  required
                />
                {isMoss && mossProcess.train.optimizer === 'adamconvrot' && (
                  <>
                    <SelectInput label="AdamConvRot state width"
                      value={optim.qtype === 'convrotint8' ? 'convrot8' : (optim.qtype ?? 'convrot8')}
                      options={[{ value: 'convrot8', label: '8-bit (stock default)' }, ...[7, 6, 5, 4, 3, 2].map(bits => ({ value: `convrotint${bits}`, label: `${bits}-bit` }))]}
                      onChange={value => setJobConfig({ ...optim, qtype: value }, 'config.process[0].train.optimizer_params')} />
                    <Checkbox label="AdamConvRot update during backward" checked={optim.fused === true}
                      onChange={value => setJobConfig(value, 'config.process[0].train.optimizer_params.fused')} />
                    <p className="text-xs text-gray-400">Compresses optimizer moments, not model weights. Keep the original width and update mode when resuming. Verified for 256px unmasked Base LoRA, BF16, batch and accumulation one, constant learning rate and previews off. Updating during backward requires clipping and EMA off.</p>
                  </>
                )}
                {isMoss && mossProcess.train.optimizer === 'automagic' && (
                  <p className="text-xs text-gray-400">Keeps an 8-bit adaptive rate per weight. Verified for non-fused 256px unmasked Base LoRA, BF16, batch and accumulation one, constant schedule and previews off. The tested initial rate is 0.00002. Keep that setting unchanged when resuming.</p>
                )}
                {isMoss && mossProcess.train.optimizer === 'automagicexperiment' && (
                  <>
                    <Checkbox label="Experimental Automagic update during backward" checked={optim.fused === true}
                      onChange={value => setJobConfig({ ...optim, fused: value, polarity_history: value ? 8 : 4 }, 'config.process[0].train.optimizer_params')} />
                    <p className="text-xs text-gray-400">Uses 8-bit optimizer moments, not 8-bit model weights. Use 256px unmasked Base BF16 LoRA, batch and accumulation one, a constant schedule and previews off. Updates during backward use eight sign slots and require clipping off. Keep the mode unchanged when resuming.</p>
                  </>
                )}
                {isMoss && mossProcess.train.optimizer === 'automagic2' && (
                  <p className="text-xs text-gray-400">Adapts the rate separately for each tensor. Use 256px unmasked Base LoRA, BF16, batch and accumulation one, clipping and previews off, and a constant schedule. The tested starting rate is 0.00002. Keep the optimizer and initial rate unchanged when resuming.</p>
                )}
                {isMoss && mossProcess.train.optimizer === 'automagic4' && (
                  <p className="text-xs text-gray-400">Measures parameter sensitivity in the first step, then adjusts its own learning rate. Use 256px unmasked Base LoRA with BF16, batch and accumulation one, a constant external scheduler and previews off.</p>
                )}
                {isMoss && mossProcess.train.optimizer === 'prodigy8bit' && (
                  <p className="text-xs text-gray-400">Stores optimizer history in 8-bit between updates and in checkpoints. This reduces saved state, not necessarily peak memory. Use 256px Base LoRA with BF16, batch and accumulation one, constant learning rate and previews off.</p>
                )}
                {isMoss && mossProcess.train.optimizer === 'prodigy' && (
                  <p className="text-xs text-gray-400">1.0 is a starting point, not a minimum. Your explicit rate is kept.</p>
                )}
                {jobConfig.config.process[0].train.train_text_encoder &&
                  <div className="mt-2">
                    {jobConfig.config.process[0].train.train_unet &&
                      <NumberInput label="Transformer LR override" min={0}
                        value={jobConfig.config.process[0].train.unet_lr ?? null}
                        placeholder="Inherit learning rate"
                        onChange={value => setJobConfig(value ?? undefined,'config.process[0].train.unet_lr')} />}
                    <NumberInput label="Text encoder LR override" min={0}
                      value={jobConfig.config.process[0].train.text_encoder_lr ?? null}
                      placeholder="Inherit learning rate"
                      onChange={value => setJobConfig(value ?? undefined,'config.process[0].train.text_encoder_lr')} />
                  </div>}
                <ResumeLearningRateField editing={Boolean(runId)} jobConfig={jobConfig} setJobConfig={setJobConfig} />
                {runId && <ResumeTrainingControls job={jobConfig} update={setJobConfig} />}
                {jobConfig.config.process[0].datasets.some(dataset => dataset.is_reg) && (
                  <>
                  <SelectInput label="Regularization batch schedule" docKey="train.reg_batch_schedule"
                    value={jobConfig.config.process[0].train.reg_batch_schedule ?? 'mixed'}
                    options={[{value:'mixed', label:'Mixed sampling'}, {value:'alternating', label:'AI Toolkit alternating batches'}]}
                    onChange={value => setJobConfig(value, 'config.process[0].train.reg_batch_schedule')} />
                  <NumberInput
                    label="Regularization Weight"
                    className="pt-2"
                    value={jobConfig.config.process[0].train.reg_weight ?? 1}
                    min={0}
                    docKey="train.reg_weight"
                    onChange={value => setJobConfig(value ?? 1, 'config.process[0].train.reg_weight')}
                  />
                  </>
                )}
                <NumberInput
                  label="Weight Decay"
                  className="pt-2"
                  value={jobConfig.config.process[0].train.optimizer_params.weight_decay}
                  onChange={value => setJobConfig(value, 'config.process[0].train.optimizer_params.weight_decay')}
                  placeholder="eg. 0.0001"
                  min={0}
                  required
                />
                {jobConfig.config.process[0].train.optimizer === 'prodigy' && (
                  <FormGroup label="Prodigy tuning">
                    <NumberInput label="D coefficient" min={0.000001} value={optim.d_coef ?? 1}
                      onChange={value => setJobConfig(value ?? 1, 'config.process[0].train.optimizer_params.d_coef')} />
                    <NumberInput label="Initial D estimate" min={0.000000000001} value={optim.d0 ?? 0.000001}
                      onChange={value => setJobConfig(value ?? 0.000001, 'config.process[0].train.optimizer_params.d0')} />
                    <NumberInput label="Statistics stride" min={1} value={optim.slice_p ?? 1}
                      onChange={value => setJobConfig(value ?? 1, 'config.process[0].train.optimizer_params.slice_p')} />
                    <Checkbox label="Safeguard warmup" checked={optim.safeguard_warmup ?? false}
                      onChange={value => setJobConfig(value, 'config.process[0].train.optimizer_params.safeguard_warmup')} />
                    <Checkbox label="Bias correction" checked={optim.use_bias_correction ?? false}
                      onChange={value => setJobConfig(value, 'config.process[0].train.optimizer_params.use_bias_correction')} />
                  </FormGroup>
                )}
              </div>
              <div>
                {disableSections.includes('train.timestep_type') ? null : (
                  <SelectInput
                    label="Timestep Type"
                    value={jobConfig.config.process[0].train.timestep_type}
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
                {jobConfig.config.process[0].train.timestep_type === 'next_sample' &&
                  <NumberInput label="Next-sample grid levels" min={3} max={64}
                    value={jobConfig.config.process[0].train.next_sample_timesteps ?? 8}
                    onChange={value => setJobConfig(value ?? 8,'config.process[0].train.next_sample_timesteps')} />}
                {jobConfig.config.process[0].train.timestep_type === 'shift' && (
                  <>
                  <Checkbox label="Dynamic shift based on image resolution"
                    checked={jobConfig.config.process[0].train.timestep_dynamic_shift ?? false}
                    onChange={value => setJobConfig(value, 'config.process[0].train.timestep_dynamic_shift')} />
                  {jobConfig.config.process[0].train.timestep_dynamic_shift && (
                    <div className="grid grid-cols-2 gap-2">
                      {([
                        ['dynamic_shift_base_sequence', 'Base image tokens', 256],
                        ['dynamic_shift_max_sequence', 'Maximum image tokens', 4096],
                        ['dynamic_shift_base', 'Base log shift', 0.5],
                        ['dynamic_shift_max', 'Maximum log shift', 1.16],
                      ] as const).map(([field, label, fallback]) =>
                        <NumberInput key={field} label={label}
                          value={jobConfig.config.process[0].train[field] ?? fallback}
                          onChange={value => setJobConfig(value, `config.process[0].train.${field}`)} />)}
                    </div>
                  )}
                  {!jobConfig.config.process[0].train.timestep_dynamic_shift &&
                  <NumberInput
                    label="Timestep Shift"
                    value={jobConfig.config.process[0].train.timestep_shift ?? 1.0}
                    onChange={value => setJobConfig(value, 'config.process[0].train.timestep_shift')}
                  />}
                  </>
                )}
                <SelectInput
                  label="Timestep Bias"
                  className="pt-2"
                  value={jobConfig.config.process[0].train.content_or_style}
                  onChange={value => setJobConfig(value, 'config.process[0].train.content_or_style')}
                  options={[
                    { value: 'balanced', label: 'Balanced' },
                    { value: 'content', label: 'High Noise' },
                    { value: 'style', label: 'Low Noise' },
                  ]}
                />
                {modelArch?.additionalSections?.includes('train.audio_loss_multiplier') && (
                  <NumberInput
                    label="Audio Loss Multiplier"
                    className="pt-2"
                    value={jobConfig.config.process[0].train.audio_loss_multiplier as number}
                    onChange={value => setJobConfig(value, 'config.process[0].train.audio_loss_multiplier')}
                    placeholder="eg. 1.0"
                    docKey={'train.audio_loss_multiplier'}
                    min={0}
                  />
                )}
                <SelectInput
                  label="Loss Type"
                  className="pt-2"
                  value={jobConfig.config.process[0].train.loss_type}
                  onChange={value => setJobConfig(value, 'config.process[0].train.loss_type')}
                  options={[
                    { value: 'mse', label: 'Mean Squared Error' },
                    { value: 'mae', label: 'Mean Absolute Error' },
                    { value: 'pseudo_huber', label: 'Pseudo-Huber' },
                    { value: 'wavelet', label: 'Wavelet' },
                    { value: 'band', label: 'Frequency Band' },
                    { value: 'stepped', label: 'Stepped Recovery' },
                  ]}
                />
                {isMoss && !officialMossEdit && mossProcess.network?.type !== 'full' && (
                  <FormGroup label="Training guidance (CFG)" className="pt-2">
                    <Checkbox label="Use classifier-free guidance during training"
                      checked={mossProcess.train.do_cfg ?? false}
                      onChange={value => setJobConfig(value, 'config.process[0].train.do_cfg')} />
                    {mossProcess.train.do_cfg && <>
                      <NumberInput label="Training guidance scale" min={0}
                        value={mossProcess.train.cfg_scale ?? 1}
                        onChange={value => setJobConfig(value ?? 1, 'config.process[0].train.cfg_scale')} />
                      <NumberInput label="Training guidance rescale (optional)" min={0}
                        value={mossProcess.train.cfg_rescale ?? null}
                        onChange={value => setJobConfig(value ?? undefined, 'config.process[0].train.cfg_rescale')} />
                      <TextInput label="Training negative prompt or .txt path" placeholder="Literal text or a UTF-8 file path" value={mossProcess.train.negative_prompt ?? ''}
                        onChange={value => setJobConfig(value, 'config.process[0].train.negative_prompt')} />
                      <p className="text-xs text-gray-400">Use an unmasked Base adapter with the frozen encoder kept available. A negative-prompt file uses one nonblank prompt per line and requires batch and accumulation one. Fused Automagic3 is verified at 768px with batch and accumulation one, MSE and no auxiliary objectives.</p>
                    </>}
                  </FormGroup>
                )}
                {isMoss && !officialMossEdit && (
                  <FormGroup label="Timestep-zero objective" className="pt-2">
                    {mossProcess.network?.type !== 'full' && <>
                      <SelectInput label="Perceptual loss"
                        value={mossProcess.train.diffusion_feature_extractor_path === 'v5' ? 'v4' : (mossProcess.train.diffusion_feature_extractor_path ?? 'off')}
                        options={[ {value:'off',label:'Off'}, {value:'v3',label:'Fixed SigLIP2 + VGG (v3)'}, {value:'v4',label:'SigLIP2 NaFlex (v4 / stock v5)'}, {value:'v5_recovery',label:'SigLIP2 NaFlex (v5 intended recovery)'}, {value:'v6',label:'DINOv3 ViT-H+ (v6)'}, {value:'v7',label:'TIPSv2 depth, normals and segmentation (v7)'}, {value:'v8',label:'TIPSv2 partial denoise (v8)'}, {value:'v9',label:'Sapiens2 1B (v9)'}, {value:'v10',label:'VGG features (v10)'}]}
                        onChange={value => setJobConfig(value === 'off' ? null : value, 'config.process[0].train.diffusion_feature_extractor_path')} />
                      {['v3','v4','v5','v5_recovery','v6','v7','v8','v9','v10'].includes(mossProcess.train.diffusion_feature_extractor_path ?? '') && <>
                        {mossProcess.train.diffusion_feature_extractor_path === 'v3' && (
                          <TextInput label="Local fixed-512 SigLIP2 vision-only model.safetensors (with adjacent config and processor config)"
                            value={mossProcess.train.moss_siglip_fixed_features_path ?? ''}
                            onChange={value => setJobConfig(value, 'config.process[0].train.moss_siglip_fixed_features_path')} />
                        )}
                        {['v4','v5','v5_recovery'].includes(mossProcess.train.diffusion_feature_extractor_path ?? '') ? (
                          <TextInput label="Local NaFlex vision-only model.safetensors (with adjacent config and processor config)"
                            value={mossProcess.train.moss_siglip_features_path ?? ''}
                            onChange={value => setJobConfig(value, 'config.process[0].train.moss_siglip_features_path')} />
                        ) : mossProcess.train.diffusion_feature_extractor_path === 'v6' ? (
                          <TextInput label="Local Meta DINOv3 ViT-H+ model.safetensors (with adjacent config and processor config)"
                            value={mossProcess.train.moss_dinov3_features_path ?? ''}
                            onChange={value => setJobConfig(value, 'config.process[0].train.moss_dinov3_features_path')} />
                        ) : mossProcess.train.diffusion_feature_extractor_path === 'v9' ? (
                          <TextInput label="Local Meta Sapiens2 1B model.safetensors (with adjacent config and processor config)"
                            value={mossProcess.train.moss_sapiens2_features_path ?? ''}
                            onChange={value => setJobConfig(value, 'config.process[0].train.moss_sapiens2_features_path')} />
                        ) : ['v7','v8'].includes(mossProcess.train.diffusion_feature_extractor_path ?? '') ? (
                          <TextInput label="Local Google TIPSv2 B14 DPT weights (.safetensors)"
                            value={mossProcess.train.moss_tipsv2_features_path ?? ''}
                            onChange={value => setJobConfig(value, 'config.process[0].train.moss_tipsv2_features_path')} />
                        ) : (
                          <TextInput label="Local VGG16 ImageNet feature weights (.safetensors)"
                            value={mossProcess.train.moss_vgg16_features_path ?? ''}
                            onChange={value => setJobConfig(value, 'config.process[0].train.moss_vgg16_features_path')} />
                        )}
                        <NumberInput label="Perceptual loss weight" min={0.000001}
                          value={mossProcess.train.diffusion_feature_extractor_weight ?? 1}
                          onChange={value => setJobConfig(value ?? 1, 'config.process[0].train.diffusion_feature_extractor_weight')} />
                        <p className="text-xs text-gray-400">Use unmasked 256px Base LoRA with AdamW, no disk latent cache or previews, and batch and accumulation one. v3 compares fixed-512 SigLIP2 and VGG16 features; v4 and stock v5 compare fully denoised NaFlex features; intended v5 uses 50-slot recovery on the standard linear grid. v6 uses DINOv3 patch and CLS features; v7 and v8 use TIPSv2; v9 uses Sapiens2 with inverse-sigma-squared weighting; v10 uses VGG.</p>
                      </>}
                      <Checkbox label="Fourier magnitude loss"
                        checked={mossProcess.train.do_fft_loss ?? false}
                        onChange={value => {
                          setJobConfig(value, 'config.process[0].train.do_fft_loss');
                          if (!value) setJobConfig(false, 'config.process[0].train.do_fft_velocity_equiv_weight');
                        }} />
                      {mossProcess.train.do_fft_loss && <Checkbox label="Velocity-equivalent Fourier weighting"
                        checked={mossProcess.train.do_fft_velocity_equiv_weight ?? false}
                        onChange={value => setJobConfig(value, 'config.process[0].train.do_fft_velocity_equiv_weight')} />}
                      <Checkbox label="Target prediction standard deviation"
                        docKey="moss.target_prediction_std"
                        checked={mossProcess.train.target_norm_std ?? false}
                        onChange={value => setJobConfig(value, 'config.process[0].train.target_norm_std')} />
                      {mossProcess.train.target_norm_std && <NumberInput label="Target standard deviation" min={0.000001}
                        value={mossProcess.train.target_norm_std_value ?? 1}
                        onChange={value => setJobConfig(value ?? 1, 'config.process[0].train.target_norm_std_value')} />}
                    </>}
                    <Checkbox label="Train against the clean latent"
                      disabled={!mossProcess.train.t0_loss_target && (!['mse', 'mae', 'pseudo_huber'].includes(mossProcess.train.loss_type ?? 'mse') || mossProcess.train.timestep_type !== 'linear')}
                      checked={mossProcess.train.t0_loss_target ?? false}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.t0_loss_target');
                        if (!value) setJobConfig(false, 'config.process[0].train.t0_velocity_equiv_weight');
                      }} />
                    {mossProcess.train.t0_loss_target && <Checkbox label="Use velocity-equivalent weighting"
                      checked={mossProcess.train.t0_velocity_equiv_weight ?? false}
                      onChange={value => setJobConfig(value, 'config.process[0].train.t0_velocity_equiv_weight')} />}
                    <p className="text-xs text-gray-400">Use unmasked Base training with Linear and no auxiliary objectives. MAE and pseudo-Huber require batch and accumulation one, fixed shift and compilation off.</p>
                  </FormGroup>
                )}
              </div>
              <div>
                <FormGroup label="EMA (Exponential Moving Average)">
                  <Checkbox
                    label="Use EMA"
                    className="pt-1"
                    checked={jobConfig.config.process[0].train.ema_config?.use_ema || false}
                    onChange={value => setJobConfig(value, 'config.process[0].train.ema_config.use_ema')}
                  />
                </FormGroup>
                {jobConfig.config.process[0].train.ema_config?.use_ema && (
                  <NumberInput
                    label="EMA Decay"
                    className="pt-2"
                    value={jobConfig.config.process[0].train.ema_config?.ema_decay ?? 0.999}
                    onChange={value => setJobConfig(value, 'config.process[0].train.ema_config.ema_decay')}
                    placeholder="eg. 0.99"
                    min={0}
                  />
                )}

                <FormGroup label="Text Encoder Optimizations" className="pt-2">
                  {(officialMossEdit || !disableSections.includes('train.unload_text_encoder')) && (
                    <>
                      <Checkbox
                        label={officialMossEdit ? 'Release vision and text encoders after caching' : 'Unload TE'}
                        checked={mossProcess.train.unload_text_encoder || false}
                        disabled={officialMossEdit && (!officialUnloadReady
                          || (mossProcess.network?.type === 'full' && (mossProcess.model.arch !== 'moss_image:base_edit'
                            || mossProcess.datasets.length !== 1
                            || mossProcess.datasets[0]?.resolution?.length !== 1
                            || mossProcess.datasets[0]?.resolution?.[0] !== 768
                            || !mossProcess.train.disable_sampling))) && !mossProcess.train.unload_text_encoder}
                        docKey={'train.unload_text_encoder'}
                        onChange={value => {
                          setJobConfig(value, 'config.process[0].train.unload_text_encoder');
                          if (value && !isMoss) {
                            setJobConfig(false, 'config.process[0].train.cache_text_embeddings');
                          }
                        }}
                      />
                      {officialMossEdit && <p className="text-xs text-gray-400">
                        {mossProcess.network?.type === "full" && "Full Model release is verified at 768px with two fixed reference folders and previews off. "}Cache text embeddings and use fixed captions with zero loader workers. Unmasked jobs can keep up to eight preview rows with explicit references if Skip First Sample is on. For fixed-reference training, those rows can include a separate startup preset. For other jobs, disable previews. Same-folder release requires one dataset, batch and accumulation one, and no extra objectives. The limit is 1,024 planned steps without masks or 128 with masks. It stops before training if the job needs more than 128 distinct caption/reference combinations.
                      </p>}
                    </>
                  )}
                  <Checkbox
                    label="Cache Text Embeddings"
                    checked={jobConfig.config.process[0].train.cache_text_embeddings || false}
                    docKey={isMoss ? "moss.cache_text_embeddings" : "train.cache_text_embeddings"}
                    onChange={value => {
                      setJobConfig(value, 'config.process[0].train.cache_text_embeddings');
                      if (value && !isMoss) {
                        setJobConfig(false, 'config.process[0].train.unload_text_encoder');
                      }
                      if (!value && officialMossEdit && mossProcess.train.unload_text_encoder) {
                        setJobConfig(false, 'config.process[0].train.unload_text_encoder');
                      }
                    }}
                  />
                </FormGroup>
              </div>
              <div>
                {disableSections.includes('train.diff_output_preservation') ||
                disableSections.includes('train.blank_prompt_preservation') ? null : (
                  <FormGroup label="Regularization">
                    <></>
                  </FormGroup>
                )}
                {disableSections.includes('train.diff_output_preservation') ? null : (
                  <>
                    <Checkbox
                      label="Differential Output Preservation"
                      docKey={'train.diff_output_preservation'}
                      className="pt-1"
                      checked={jobConfig.config.process[0].train.diff_output_preservation || false}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.diff_output_preservation');
                        if (value && jobConfig.config.process[0].model.arch?.split(':')[0] !== 'moss_image' &&
                            jobConfig.config.process[0].train.blank_prompt_preservation) {
                          setJobConfig(false, 'config.process[0].train.blank_prompt_preservation');
                        }
                      }}
                    />
                    {jobConfig.config.process[0].train.diff_output_preservation && (
                      <>
                        {jobConfig.config.process[0].model.arch?.split(':')[0] === 'moss_image' &&
                          jobConfig.config.process[0].train.optimizer_params?.fused === true && (
                          <p className="pt-1 text-sm text-amber-300">
                            Fused Automagic3 can use differential preservation on its own with ordinary BF16 MSE training. It cannot stack it with blank preservation or other objectives.
                          </p>
                        )}
                        <NumberInput
                          label="DOP Loss Multiplier"
                          className="pt-2"
                          value={jobConfig.config.process[0].train.diff_output_preservation_multiplier as number}
                          onChange={value =>
                            setJobConfig(value, 'config.process[0].train.diff_output_preservation_multiplier')
                          }
                          placeholder="eg. 1.0"
                          min={0}
                        />
                        <TextInput
                          label="DOP Preservation Class"
                          className="pt-2 pb-4"
                          value={jobConfig.config.process[0].train.diff_output_preservation_class as string}
                          onChange={value =>
                            setJobConfig(value, 'config.process[0].train.diff_output_preservation_class')
                          }
                          placeholder="eg. woman"
                        />
                      </>
                    )}
                  </>
                )}
                {!isVideoModel && <>
                  <Checkbox label="Preserve Outside Dataset Masks" className="pt-1"
                    docKey="train.inverted_mask_prior"
                    checked={jobConfig.config.process[0].train.inverted_mask_prior ?? false}
                    onChange={value => setJobConfig(value, 'config.process[0].train.inverted_mask_prior')} />
                  {jobConfig.config.process[0].train.inverted_mask_prior && <NumberInput
                    label="Outside Mask Loss Multiplier" min={0.000001}
                    value={jobConfig.config.process[0].train.inverted_mask_prior_multiplier ?? 0.5}
                    onChange={value => setJobConfig(value, 'config.process[0].train.inverted_mask_prior_multiplier')} />}
                </>}
                {disableSections.includes('train.blank_prompt_preservation') ? null : (
                  <>
                    <Checkbox
                      label="Blank Prompt Preservation"
                      docKey={'train.blank_prompt_preservation'}
                      className="pt-1"
                      checked={jobConfig.config.process[0].train.blank_prompt_preservation || false}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.blank_prompt_preservation');
                        if (value && jobConfig.config.process[0].model.arch?.split(':')[0] !== 'moss_image' &&
                            jobConfig.config.process[0].train.diff_output_preservation) {
                          setJobConfig(false, 'config.process[0].train.diff_output_preservation');
                        }
                      }}
                    />
                    {jobConfig.config.process[0].train.blank_prompt_preservation && (
                      <>
                        {isMoss && !officialMossEdit && optim.fused && (
                          <p className="text-xs text-gray-400">Fused Automagic3 supports one 768px Base LoRA dataset with image alpha or external mask files, Linear MSE, BF16, batch and accumulation one, zero loader workers, and no other objective. The mask applies to the training loss; blank-prompt preservation still covers the whole image.</p>
                        )}
                        <NumberInput
                          label="BPP Loss Multiplier"
                          className="pt-2"
                          value={
                            (jobConfig.config.process[0].train.blank_prompt_preservation_multiplier as number) || 1.0
                          }
                          onChange={value =>
                            setJobConfig(value, 'config.process[0].train.blank_prompt_preservation_multiplier')
                          }
                          placeholder="eg. 1.0"
                          min={0}
                        />
                      </>
                    )}
                  </>
                )}
              </div>
            </div>
          </Card>
        </div>
        <div>
          <Card title="Advanced" collapsible>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
              <div>
                <Checkbox
                  label="Do Differential Guidance"
                  docKey={'train.do_differential_guidance'}
                  className="pt-1"
                  checked={jobConfig.config.process[0].train.do_differential_guidance || false}
                  onChange={value => {
                    let newValue = value == false ? undefined : value;
                    setJobConfig(newValue, 'config.process[0].train.do_differential_guidance');
                    if (!newValue) {
                      setJobConfig(undefined, 'config.process[0].train.differential_guidance_scale');
                    } else if (
                      jobConfig.config.process[0].train.differential_guidance_scale === undefined ||
                      jobConfig.config.process[0].train.differential_guidance_scale === null
                    ) {
                      // set default differential guidance scale to 3.0
                      setJobConfig(3.0, 'config.process[0].train.differential_guidance_scale');
                    }
                  }}
                />
                {jobConfig.config.process[0].train.differential_guidance_scale && (
                  <>
                    <NumberInput
                      label="Differential Guidance Scale"
                      className="pt-2"
                      value={(jobConfig.config.process[0].train.differential_guidance_scale as number) || 3.0}
                      onChange={value => setJobConfig(value, 'config.process[0].train.differential_guidance_scale')}
                      placeholder="eg. 3.0"
                      min={0}
                    />
                  </>
                )}
              </div>
            </div>
          </Card>
        </div>
        <div>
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
                    <fieldset className="mb-4 rounded border border-gray-600 p-3">
                      <legend className="px-1 text-sm font-medium">Subject Boost (preview)</legend>
                      <Checkbox label="Automatically boost named subjects"
                        checked={dataset.kohaku_subject_boost ?? false}
                        onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].kohaku_subject_boost`)} />
                      <p className="text-xs text-gray-400">
                        Finds named subjects and prepares masks with configured local models before training.
                        Unnamed or uncertain subjects skip the regional boost; the original image still trains normally.
                        This is not Face Boost or a prepared AI Element Boost cache.
                      </p>
                      <button type="button" className="rounded border border-gray-500 px-3 py-1 text-sm hover:bg-gray-700"
                        onClick={() => setJobConfig({
                          ...dataset, kohaku_subject_boost: true,
                          kohaku_subject_boost_strength: tested.subject_boost.strength,
                        }, 'config.process[0].datasets[' + i + ']')}>
                        Apply tested Subject Boost preset
                      </button>
                      {dataset.kohaku_subject_boost && <NumberInput label="Extra subject-region loss weight"
                        value={dataset.kohaku_subject_boost_strength ?? 0.25}
                        min={0.01} max={1}
                        onChange={value => setJobConfig(value ?? 0.25, `config.process[0].datasets[${i}].kohaku_subject_boost_strength`)} />}
                    </fieldset>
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
        </div>
        <div>
          <Card title="Sample">
            {jobConfig.config.process[0].model.arch?.split(':')[0] === 'moss_image' && (
              <FirstSampleForm
                officialEdit={officialMossEdit}
                regular={jobConfig.config.process[0].sample}
                preset={jobConfig.config.process[0].first_sample}
                samplingDisabled={jobConfig.config.process[0].train.disable_sampling}
                onChange={value => setJobConfig(value, 'config.process[0].first_sample')}
              />
            )}
            <div
              className={
                isVideoModel
                  ? 'grid grid-cols-1 md:grid-cols-3 lg:grid-cols-5 gap-6'
                  : 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6'
              }
            >
              <div>
                <NumberInput
                  label="Sample Every"
                  value={jobConfig.config.process[0].sample.sample_every}
                  onChange={value => setJobConfig(value, 'config.process[0].sample.sample_every')}
                  placeholder="eg. 250"
                  min={1}
                  required
                />
                <NumberInput label="Start periodic previews at update" min={0}
                  value={jobConfig.config.process[0].sample.sample_start_step ?? 0}
                  onChange={value => setJobConfig(value ?? 0, 'config.process[0].sample.sample_start_step')} />
                <SelectInput
                  label="Sampler"
                  className="pt-2"
                  value={jobConfig.config.process[0].sample.sampler}
                  onChange={value => setJobConfig(value, 'config.process[0].sample.sampler')}
                  options={[
                    { value: 'flowmatch', label: 'FlowMatch' },
                    { value: 'ddpm', label: 'DDPM' },
                  ]}
                />
                <NumberInput
                  label="Guidance Scale"
                  value={jobConfig.config.process[0].sample.guidance_scale}
                  onChange={value => setJobConfig(value, 'config.process[0].sample.guidance_scale')}
                  placeholder="eg. 1.0"
                  className="pt-2"
                  min={0}
                  required
                />
                <NumberInput
                  label="Sample Steps"
                  value={jobConfig.config.process[0].sample.sample_steps}
                  onChange={value => setJobConfig(value, 'config.process[0].sample.sample_steps')}
                  placeholder="eg. 1"
                  className="pt-2"
                  min={1}
                  required
                />
                <SampleSigmaField value={jobConfig.config.process[0].sample.sigmas}
                  onChange={value => setJobConfig(value, 'config.process[0].sample.sigmas')} />
                <SelectInput label="Preview file format" className="pt-2"
                  value={jobConfig.config.process[0].sample.format ?? 'png'}
                  options={[{value:'png',label:'PNG (sampler metadata)'},{value:'jpg',label:'JPEG'},{value:'webp',label:'WebP'}]}
                  onChange={value => setJobConfig(value, 'config.process[0].sample.format')} />
              </div>
              <div>
                <NumberInput
                  label="Width"
                  value={jobConfig.config.process[0].sample.width}
                  onChange={value => setJobConfig(value, 'config.process[0].sample.width')}
                  placeholder="eg. 1024"
                  min={0}
                  required
                />
                <NumberInput
                  label="Height"
                  value={jobConfig.config.process[0].sample.height}
                  onChange={value => setJobConfig(value, 'config.process[0].sample.height')}
                  placeholder="eg. 1024"
                  className="pt-2"
                  min={0}
                  required
                />
                {isVideoModel && (
                  <div>
                    <NumberInput
                      label="Num Frames"
                      value={jobConfig.config.process[0].sample.num_frames}
                      onChange={value => setJobConfig(value, 'config.process[0].sample.num_frames')}
                      placeholder="eg. 0"
                      className="pt-2"
                      min={0}
                      required
                    />
                    <NumberInput
                      label="FPS"
                      value={jobConfig.config.process[0].sample.fps}
                      onChange={value => setJobConfig(value, 'config.process[0].sample.fps')}
                      placeholder="eg. 0"
                      className="pt-2"
                      min={0}
                      required
                    />
                  </div>
                )}
              </div>

              <div>
                <NumberInput
                  label="Seed"
                  value={jobConfig.config.process[0].sample.seed}
                  onChange={value => setJobConfig(value, 'config.process[0].sample.seed')}
                  placeholder="eg. 0"
                  min={0}
                  required
                />
                <Checkbox
                  label="Walk Seed"
                  className="pt-4 pl-2"
                  checked={jobConfig.config.process[0].sample.walk_seed}
                  onChange={value => setJobConfig(value, 'config.process[0].sample.walk_seed')}
                />
              </div>
              <div>
                <FormGroup label="Advanced Sampling" className="pt-2">
                  <div>
                    <Checkbox
                      label="Skip First Sample"
                      className="pt-4"
                      checked={jobConfig.config.process[0].train.skip_first_sample || false}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.skip_first_sample');
                        // cannot do both, so disable the other
                        if (value) {
                          setJobConfig(false, 'config.process[0].train.force_first_sample');
                        }
                      }}
                    />
                  </div>
                  <div>
                    <Checkbox
                      label="Force First Sample"
                      className="pt-1"
                      checked={jobConfig.config.process[0].train.force_first_sample || false}
                      docKey={'train.force_first_sample'}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.force_first_sample');
                        // cannot do both, so disable the other
                        if (value) {
                          setJobConfig(false, 'config.process[0].train.skip_first_sample');
                        }
                      }}
                    />
                  </div>
                  <div>
                    <Checkbox
                      label="Disable Sampling"
                      className="pt-1"
                      checked={jobConfig.config.process[0].train.disable_sampling || false}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.disable_sampling');
                        // cannot do both, so disable the other
                        if (value) {
                          setJobConfig(false, 'config.process[0].train.force_first_sample');
                        }
                      }}
                    />
                  </div>
                </FormGroup>
              </div>
            </div>
            <FormGroup label={`Sample Prompts (${jobConfig.config.process[0].sample.samples.length})`} className="pt-2">
              <div></div>
            </FormGroup>
            {jobConfig.config.process[0].sample.samples.map((sample, i) => (
              <div key={i} className="rounded-lg pl-4 pr-1 mb-4 bg-gray-950">
                <div className="flex items-center space-x-2">
                  <div className="flex-1">
                    <div className="flex">
                      <div className="flex-1">
                        <TextInput
                          label={`Prompt`}
                          value={sample.prompt}
                          onChange={value => setJobConfig(value, `config.process[0].sample.samples[${i}].prompt`)}
                          placeholder="Enter prompt"
                          required
                        />
                        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 mt-2">
                          <TextInput
                            label={`Width`}
                            value={sample.width ? `${sample.width}` : ''}
                            onChange={value => {
                              // remove any non-numeric characters
                              value = value.replace(/\D/g, '');
                              if (value === '') {
                                // remove the key from the config if empty
                                let newConfig = objectCopy(jobConfig);
                                if (newConfig.config.process[0].sample.samples[i]) {
                                  delete newConfig.config.process[0].sample.samples[i].width;
                                  setJobConfig(
                                    newConfig.config.process[0].sample.samples,
                                    'config.process[0].sample.samples',
                                  );
                                }
                              } else {
                                const intValue = parseInt(value);
                                if (!isNaN(intValue)) {
                                  setJobConfig(intValue, `config.process[0].sample.samples[${i}].width`);
                                } else {
                                  console.warn('Invalid width value:', value);
                                }
                              }
                            }}
                            placeholder={`${jobConfig.config.process[0].sample.width} (default)`}
                          />
                          <TextInput
                            label={`Height`}
                            value={sample.height ? `${sample.height}` : ''}
                            onChange={value => {
                              // remove any non-numeric characters
                              value = value.replace(/\D/g, '');
                              if (value === '') {
                                // remove the key from the config if empty
                                let newConfig = objectCopy(jobConfig);
                                if (newConfig.config.process[0].sample.samples[i]) {
                                  delete newConfig.config.process[0].sample.samples[i].height;
                                  setJobConfig(
                                    newConfig.config.process[0].sample.samples,
                                    'config.process[0].sample.samples',
                                  );
                                }
                              } else {
                                const intValue = parseInt(value);
                                if (!isNaN(intValue)) {
                                  setJobConfig(intValue, `config.process[0].sample.samples[${i}].height`);
                                } else {
                                  console.warn('Invalid height value:', value);
                                }
                              }
                            }}
                            placeholder={`${jobConfig.config.process[0].sample.height} (default)`}
                          />
                          <TextInput
                            label={`Seed`}
                            value={sample.seed ? `${sample.seed}` : ''}
                            onChange={value => {
                              // remove any non-numeric characters
                              value = value.replace(/\D/g, '');
                              if (value === '') {
                                // remove the key from the config if empty
                                let newConfig = objectCopy(jobConfig);
                                if (newConfig.config.process[0].sample.samples[i]) {
                                  delete newConfig.config.process[0].sample.samples[i].seed;
                                  setJobConfig(
                                    newConfig.config.process[0].sample.samples,
                                    'config.process[0].sample.samples',
                                  );
                                }
                              } else {
                                const intValue = parseInt(value);
                                if (!isNaN(intValue)) {
                                  setJobConfig(intValue, `config.process[0].sample.samples[${i}].seed`);
                                } else {
                                  console.warn('Invalid seed value:', value);
                                }
                              }
                            }}
                            placeholder={`${jobConfig.config.process[0].sample.walk_seed ? jobConfig.config.process[0].sample.seed + i : jobConfig.config.process[0].sample.seed} (default)`}
                          />
                          <TextInput
                            label={`LoRA Scale`}
                            value={sample.network_multiplier != null ? `${sample.network_multiplier}` : ''}
                            onChange={value => {
                              // remove any non-numeric, - or . characters
                              value = value.replace(/[^0-9.-]/g, '');
                              if (value === '') {
                                // remove the key from the config if empty
                                let newConfig = objectCopy(jobConfig);
                                if (newConfig.config.process[0].sample.samples[i]) {
                                  delete newConfig.config.process[0].sample.samples[i].network_multiplier;
                                  setJobConfig(
                                    newConfig.config.process[0].sample.samples,
                                    'config.process[0].sample.samples',
                                  );
                                }
                              } else {
                                // set it as a string
                                setJobConfig(value, `config.process[0].sample.samples[${i}].network_multiplier`);
                                return;
                              }
                            }}
                            placeholder={`1.0 (default)`}
                          />
                        </div>
                        {!isVideoModel && <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-2">
                          <TextInput label="Negative prompt override" value={sample.neg ?? ''}
                            placeholder="Inherit job negative prompt"
                            onChange={value => setJobConfig(value, `config.process[0].sample.samples[${i}].neg`)} />
                          <NumberInput label="Guidance override" min={0} value={sample.guidance_scale ?? null}
                            placeholder={`${jobConfig.config.process[0].sample.guidance_scale} (default)`}
                            onChange={value => setJobConfig(value, `config.process[0].sample.samples[${i}].guidance_scale`)} />
                          <NumberInput label="Sampling steps override" min={1} value={sample.sample_steps ?? null}
                            placeholder={`${jobConfig.config.process[0].sample.sample_steps} (default)`}
                            onChange={value => setJobConfig(value, `config.process[0].sample.samples[${i}].sample_steps`)} />
                          <SampleSigmaField label="Sigma override" value={sample.sigmas}
                            onChange={value => setJobConfig(value, `config.process[0].sample.samples[${i}].sigmas`)} />
                        </div>}
                      </div>
                      {modelArch?.additionalSections?.includes('datasets.multi_control_paths') && (
                        <FormGroup label="Control Images" className="pt-2 ml-4">
                          <div className="grid grid-cols-1 md:grid-cols-3 gap-2 mt-2 mt-2">
                            {['ctrl_img_1', 'ctrl_img_2', 'ctrl_img_3'].map((ctrlKey, ctrl_idx) => (
                              <SampleControlImage
                                key={ctrlKey}
                                instruction={`Add Control Image ${ctrl_idx + 1}`}
                                className=""
                                src={sample[ctrlKey as keyof typeof sample] as string}
                                onNewImageSelected={imagePath => {
                                  if (!imagePath) {
                                    let newSamples = objectCopy(jobConfig.config.process[0].sample.samples);
                                    delete newSamples[i][ctrlKey as keyof typeof sample];
                                    setJobConfig(newSamples, 'config.process[0].sample.samples');
                                  } else {
                                    setJobConfig(imagePath, `config.process[0].sample.samples[${i}].${ctrlKey}`);
                                  }
                                }}
                              />
                            ))}
                          </div>
                        </FormGroup>
                      )}
                      {modelArch?.additionalSections?.includes('sample.ctrl_img') && (
                        <SampleControlImage
                          className="mt-6 ml-4"
                          src={sample.ctrl_img}
                          onNewImageSelected={imagePath => {
                            if (!imagePath) {
                              let newSamples = objectCopy(jobConfig.config.process[0].sample.samples);
                              delete newSamples[i].ctrl_img;
                              setJobConfig(newSamples, 'config.process[0].sample.samples');
                            } else {
                              setJobConfig(imagePath, `config.process[0].sample.samples[${i}].ctrl_img`);
                            }
                          }}
                        />
                      )}
                    </div>
                    <div className="pb-4"></div>
                  </div>
                  <div>
                    <button
                      type="button"
                      onClick={() =>
                        setJobConfig(
                          jobConfig.config.process[0].sample.samples.filter((_, index) => index !== i),
                          'config.process[0].sample.samples',
                        )
                      }
                      className="rounded-full p-1 text-sm"
                    >
                      <X />
                    </button>
                  </div>
                </div>
              </div>
            ))}
            <button
              type="button"
              onClick={() =>
                setJobConfig(
                  [...jobConfig.config.process[0].sample.samples, { prompt: '' }],
                  'config.process[0].sample.samples',
                )
              }
              className="w-full px-4 py-2 bg-gray-700 hover:bg-gray-600 rounded-lg transition-colors"
            >
              Add Prompt
            </button>
          </Card>
        </div>

        {status === 'success' && <p className="text-green-500 text-center">Training saved successfully!</p>}
        {status === 'error' && <p className="text-red-500 text-center">Error saving training. Please try again.</p>}
      </form>
      <AddSingleImageModal />
    </>
  );
}
