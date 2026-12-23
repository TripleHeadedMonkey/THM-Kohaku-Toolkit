import { GroupedSelectOption, SelectOption, JobConfig } from '@/types';
import { defaultSliderConfig } from './jobConfig';

type Control = 'depth' | 'line' | 'pose' | 'inpaint';

type DisableableSections =
  | 'model.quantize'
  | 'train.timestep_type'
  | 'network.conv'
  | 'trigger_word'
  | 'train.diff_output_preservation'
  | 'train.blank_prompt_preservation'
  | 'train.unload_text_encoder'
  | 'slider';

type AdditionalSections =
  | 'datasets.control_path'
  | 'datasets.multi_control_paths'
  | 'datasets.do_i2v'
  | 'datasets.do_audio'
  | 'datasets.audio_normalize'
  | 'datasets.audio_preserve_pitch'
  | 'sample.ctrl_img'
  | 'sample.multi_ctrl_imgs'
  | 'train.audio_loss_multiplier'
  | 'datasets.num_frames'
  | 'model.multistage'
  | 'model.layer_offloading'
  | 'model.low_vram'
  | 'model.qie.match_target_res'
  | 'model.assistant_lora_path';
type ModelGroup = 'image' | 'instruction' | 'video';

export interface ModelArch {
  name: string;
  label: string;
  group: ModelGroup;
  controls?: Control[];
  isVideoModel?: boolean;
  defaults?: { [key: string]: any };
  disableSections?: DisableableSections[];
  additionalSections?: AdditionalSections[];
  accuracyRecoveryAdapters?: { [key: string]: string };
}

// This fork currently has a MOSS-only backend; other inherited models are not advertised.
export const modelArchs: ModelArch[] = [{
  name: 'moss_image', label: 'MOSS-Image (Kohaku)', group: 'image',
  defaults: {
    'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
    'config.process[0].train.timestep_type': ['sigmoid', 'sigmoid'],
  },
  additionalSections: ['model.layer_offloading', 'model.low_vram'],
  disableSections: ['network.conv'],
}, {
  name: 'moss_image:base', label: 'MOSS-Image Base', group: 'image',
  defaults: {
    'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
    'config.process[0].train.timestep_type': ['sigmoid', 'sigmoid'],
  },
  additionalSections: ['model.layer_offloading', 'model.low_vram'],
  disableSections: ['network.conv'],
}, ...(['moss_image:edit', 'moss_image:base_edit'] as const).map((name): ModelArch => ({
  name,
  label: name === 'moss_image:edit' ? 'MOSS-Image Edit (AI Toolkit)' : 'MOSS-Image Base Edit (AI Toolkit)',
  group: 'image',
  defaults: {
    'config.process[0].train.noise_scheduler': ['flowmatch', 'flowmatch'],
    'config.process[0].train.batch_size': [1, 1],
    'config.process[0].train.gradient_accumulation': [1, 1],
    'config.process[0].train.cache_text_embeddings': [false, false],
    'config.process[0].model.model_kwargs.dropout_text_only': [false, false],
  },
  additionalSections: ['model.layer_offloading', 'model.low_vram', 'datasets.multi_control_paths', 'sample.ctrl_img', 'model.qie.match_target_res'],
  disableSections: ['network.conv', 'train.unload_text_encoder'],
}))];

export const groupedModelOptions: GroupedSelectOption[] = modelArchs.reduce((acc, arch) => {
  const group = acc.find(g => g.label === arch.group);
  if (group) {
    group.options.push({ value: arch.name, label: arch.label });
  } else {
    acc.push({
      label: arch.group,
      options: [{ value: arch.name, label: arch.label }],
    });
  }
  return acc;
}, [] as GroupedSelectOption[]);

export const quantizationOptions: SelectOption[] = [
  { value: '', label: '- NONE -' },
  { value: 'qfloat8', label: 'float8 (default)' },
  { value: 'convrot8', label: 'INT8 ConvRot (text encoder must be pre-quantized)' },
  { value: 'uint7', label: '7 bit' },
  { value: 'uint6', label: '6 bit' },
  { value: 'uint5', label: '5 bit' },
  { value: 'uint4', label: '4 bit' },
  { value: 'uint3', label: '3 bit' },
  { value: 'uint2', label: '2 bit' },
];

export const defaultQtype = 'qfloat8';

interface JobTypeOption extends SelectOption {
  disableSections?: DisableableSections[];
  processSections?: string[];
  onActivate?: (config: JobConfig) => JobConfig;
  onDeactivate?: (config: JobConfig) => JobConfig;
}

export const jobTypeOptions: JobTypeOption[] = [
  {
    value: 'diffusion_trainer',
    label: 'LoRA Trainer',
    disableSections: ['slider'],
  },
  {
    value: 'concept_slider',
    label: 'Concept Slider',
    disableSections: ['trigger_word', 'train.diff_output_preservation'],
    onActivate: (config: JobConfig) => {
      // add default slider config
      config.config.process[0].slider = { ...defaultSliderConfig };
      return config;
    },
    onDeactivate: (config: JobConfig) => {
      // remove slider config
      delete config.config.process[0].slider;
      return config;
    },
  },
];
