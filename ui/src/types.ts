/**
 * GPU API response
 */

export interface GpuUtilization {
  gpu: number;
  memory: number;
}

export interface GpuMemory {
  total: number;
  free: number;
  used: number;
}

export interface GpuPower {
  draw: number;
  limit: number;
}

export interface GpuClocks {
  graphics: number;
  memory: number;
}

export interface GpuFan {
  speed: number;
}

export interface GpuInfo {
  index: number;
  name: string;
  driverVersion: string;
  temperature: number;
  utilization: GpuUtilization;
  memory: GpuMemory;
  power: GpuPower;
  clocks: GpuClocks;
  fan: GpuFan;
}

export interface CpuInfo {
  name: string;
  cores: number;
  temperature: number;
  totalMemory: number;
  freeMemory: number;
  availableMemory: number;
  currentLoad: number;
}

export interface XpuDevice { index: number; name: string; memoryMiB: number; }

export interface GPUApiResponse {
  accelerator?: 'xpu';
  xpuDevices?: XpuDevice[];
  hasNvidiaSmi: boolean;
  gpus: GpuInfo[];
  error?: string;
}

/**
 * Training configuration
 */

export interface NetworkConfig {
  type: string;
  whole_hadamard_int8?: boolean;
  full_weight_component?: string | null;
  full_weight_component_params?: Record<string, unknown>;
  full_weight_targets?: string[];
  full_weight_max_elements?: number;
  adapter_component_params?: Record<string, unknown>;
  pretrained_lora_path?: string;
  dropout?: number;
  linear: number;
  linear_alpha: number;
  conv: number;
  conv_alpha: number;
  lokr_full_rank: boolean;
  lokr_factor: number;
  network_kwargs: {
    ignore_if_contains: string[];
    only_if_contains?: string[] | null;
  };
}

export interface SaveConfig {
  dtype: string;
  save_every: number;
  max_step_saves_to_keep: number;
  save_format: string;
  push_to_hub: boolean;
}

export interface DatasetConfig {
  dataset_component?: string | null;
  dataset_component_params?: Record<string, unknown>;
  caption_component?: string | null;
  caption_component_params?: Record<string, unknown>;
  mask_component?: string | null;
  mask_component_params?: Record<string, unknown>;
  kohaku_pair?: { source_dir?: string; target_dir?: string; caption_dir?: string };
  folder_path: string;
  dataset_path?: string;
  buckets?: boolean;
  bucket_tolerance?: number;
  batch_size?: number;
  random_crop?: boolean;
  random_scale?: boolean;
  scale?: number;
  cache_text_embeddings?: boolean;
  mask_path: string | null;
  kohaku_qwen_mask_cache?: string;
  kohaku_qwen_mask_floor?: number;
  kohaku_subject_boost?: boolean;
  kohaku_subject_boost_strength?: number;
  mask_min_value: number;
  invert_mask?: boolean;
  kohaku_aitk_mask_blur?: boolean;
  alpha_mask?: boolean;
  default_caption: string;
  trigger_word?: string | null;
  random_triggers?: string[] | string;
  random_triggers_max?: number;
  caption_ext: string;
  use_short_captions?: boolean;
  caption_dropout_rate: number;
  shuffle_tokens?: boolean;
  token_dropout_rate?: number;
  keep_tokens?: number;
  is_reg: boolean;
  prior_reg?: boolean;
  network_weight: number;
  loss_multiplier?: number;
  cache_latents_to_disk?: boolean;
  resolution: number[];
  controls: string[];
  control_path?: string | null;
  num_frames: number;
  shrink_video_to_frames: boolean;
  do_i2v?: boolean;
  do_audio?: boolean;
  audio_normalize?: boolean;
  audio_preserve_pitch?: boolean;
  fps?: number;
  flip_x: boolean;
  flip_captions?: boolean;
  caption_upside_down?: boolean;
  flip_y: boolean;
  num_repeats?: number;
  control_from_same_folder?: boolean;
  num_controls_from_same_folder?: number;
  full_size_control_images?: boolean;
  control_path_1?: string | null;
  control_path_2?: string | null;
  control_path_3?: string | null;
}

export interface EMAConfig {
  use_ema: boolean;
  ema_decay: number;
}

export interface HeldOutValidationConfig {
  validation_items: {image_path: string; prompt: string}[];
  resolution: number;
  validate_every_n_steps: number;
  validation_sigmas: number[];
}

export interface TrainConfig {
  validation_config?: HeldOutValidationConfig | null;
  lr_scheduler?: string;
  lr_scheduler_params?: { num_warmup_steps?: number; start_factor?: number; end_factor?: number; step_size?: number; gamma?: number; T_0?: number; factor?: number; total_iters?: number; T_mult?: number; eta_min?: number };
  batch_size: number;
  pool_datasets?: boolean;
  bypass_guidance_embedding?: boolean;
  steps: number;
  max_grad_norm?: number;
  max_loss?: number | null;
  gradient_accumulation: number;
  reg_weight?: number;
  reg_batch_schedule?: 'mixed' | 'alternating';
  train_unet: boolean;
  train_text_encoder: boolean;
  gradient_checkpointing: boolean;
  noise_scheduler: string;
  timestep_type: string;
  timestep_component_params?: Record<string, unknown>;
  conditioning_component?: string | null;
  conditioning_component_params?: Record<string, unknown>;
  update_component?: string | null;
  update_component_params?: Record<string, unknown>;
  planner_component?: string | null;
  planner_component_params?: Record<string, unknown>;
  weighting_component?: string | null;
  weighting_component_params?: Record<string, unknown>;
  kohaku_stock_timestep_weighting?: 'full_bell' | 'half_bell' | 'weighted' | null;
  next_sample_timesteps?: number;
  timestep_shift?: number;
  timestep_dynamic_shift?: boolean;
  dynamic_shift_base_sequence?: number;
  dynamic_shift_max_sequence?: number;
  dynamic_shift_base?: number;
  dynamic_shift_max?: number;
  content_or_style: string;
  optimizer: string;
  lr: number;
  unet_lr?: number;
  text_encoder_lr?: number;
  ema_config?: EMAConfig;
  dtype: string;
  unload_text_encoder: boolean;
  cache_text_embeddings: boolean;
  optimizer_params: {
    qtype?: string;
    weight_decay: number;
    eps?: number;
    fused?: boolean;
    betas?: [number, number];
    d0?: number;
    d_coef?: number;
    slice_p?: number;
    safeguard_warmup?: boolean;
    use_bias_correction?: boolean;
  };
  skip_first_sample: boolean;
  force_first_sample: boolean;
  disable_sampling: boolean;
  diff_output_preservation: boolean;
  diff_output_preservation_multiplier: number;
  diff_output_preservation_class: string;
  inverted_mask_prior?: boolean;
  inverted_mask_prior_multiplier?: number;
  blank_prompt_preservation?: boolean;
  blank_prompt_preservation_multiplier?: number;
  switch_boundary_every: number;
  loss_type: 'mse' | 'mae' | 'pseudo_huber' | 'wavelet' | 'band' | 'stepped' | `custom_${string}`;
  loss_component_params?: Record<string, unknown>;
  diffusion_feature_extractor_path?: string | null;
  diffusion_feature_extractor_weight?: number;
  moss_vgg16_features_path?: string;
  moss_tipsv2_features_path?: string;
  moss_siglip_features_path?: string;
  moss_siglip_fixed_features_path?: string;
  moss_sapiens2_features_path?: string;
  moss_dinov3_features_path?: string;
  do_fft_loss?: boolean;
  do_fft_velocity_equiv_weight?: boolean;
  do_cfg?: boolean;
  cfg_scale?: number;
  cfg_rescale?: number;
  negative_prompt?: string;
  target_norm_std?: boolean;
  target_norm_std_value?: number;
  t0_loss_target?: boolean;
  t0_velocity_equiv_weight?: boolean;
  do_differential_guidance?: boolean;
  differential_guidance_scale?: number;
  audio_loss_multiplier?: number;
  zimage_bootstrap_enabled?: boolean;
  zimage_bootstrap_steps?: number;
  zimage_bootstrap_decay?: 'linear' | 'cosine' | 'exp';
  zimage_bootstrap_lr_multiplier?: number;
  zimage_bootstrap_loss_weight?: number;
  zimage_init_lora_path?: string;
  zimage_init_lora_scale?: number;
  zimage_init_strategy?: 'copy' | 'merge' | 'interpolate';
  zimage_i2l_only?: boolean;
  zimage_i2l_model_name_or_path?: string;
  zimage_i2l_encoders_name_or_path?: string;
  zimage_i2l_base_model_name_or_path?: string;
  zimage_i2l_turbo_model_name_or_path?: string;
  zimage_i2l_dataset_path?: string;
  zimage_i2l_image_paths?: string[];
  zimage_i2l_max_images?: number;
  zimage_i2l_image_select_seed?: number;
  zimage_i2l_device?: string;
  zimage_i2l_vram_limit_gb?: number;
  zimage_i2l_offload_mode?: 'cpu' | 'disk';
  zimage_i2l_output_path?: string;
}

export interface QuantizeKwargsConfig {
  exclude: string[];
}

export interface ModelConfig {
  compile?: boolean;
  name_or_path: string;
  quantize: boolean;
  quantize_te: boolean;
  qtype: string;
  qtype_te: string;
  quantize_kwargs?: QuantizeKwargsConfig;
  arch: string;
  low_vram: boolean;
  model_kwargs: { [key: string]: any };
  layer_offloading?: boolean;
  layer_offloading_transformer_percent?: number;
  layer_offloading_text_encoder_percent?: number;
  assistant_lora_path?: string;
}

export interface SampleItem {
  prompt: string;
  width?: number;
  height?: number;
  neg?: string;
  seed?: number;
  guidance_scale?: number;
  sample_steps?: number;
  sigmas?: number[] | number;
  fps?: number;
  num_frames?: number;
  ctrl_img?: string | null;
  ctrl_idx?: number;
  network_multiplier?: number;
  ctrl_img_1?: string | null;
  ctrl_img_2?: string | null;
  ctrl_img_3?: string | null;
}

export interface SampleConfig {
  sampler: string;
  sample_every: number;
  sample_start_step?: number;
  format?: 'png' | 'jpg' | 'jpeg' | 'webp';
  width: number;
  height: number;
  prompts?: string[];
  samples: SampleItem[];
  neg: string;
  seed: number;
  walk_seed: boolean;
  guidance_scale: number;
  sample_steps: number;
  sigmas?: number[] | number;
  num_frames: number;
  fps: number;
}

export interface LoggingConfig {
  log_every: number;
  use_ui_logger: boolean;
}

export interface SliderConfig {
  guidance_strength?: number;
  anchor_strength?: number;
  positive_prompt?: string;
  negative_prompt?: string;
  target_class?: string;
  anchor_class?: string | null;
}

export interface ProcessConfig {
  kohaku_caption_cuts_folder?: string;
  kohaku_signed_loss?: { enabled: boolean; coefficient?: number; update_fraction?: number; target_width?: number; target_seed?: number;
    target_steps?: number; target_cfg?: number; target_shift?: number; target_skip_layers?: number[] };
  kohaku_name_only?: { enabled: boolean; update_fraction?: number; signed_overlap_fraction?: number };
  kohaku_options?: Record<string, unknown>;
  type: string;
  sqlite_db_path?: string;
  training_folder: string;
  performance_log_every: number;
  trigger_word: string | null;
  preserve_trigger_on_caption_dropout?: boolean;
  device: string;
  network?: NetworkConfig;
  slider?: SliderConfig;
  save: SaveConfig;
  datasets: DatasetConfig[];
  train: TrainConfig;
  logging: LoggingConfig;
  model: ModelConfig;
  sample: SampleConfig;
  first_sample?: SampleConfig | null;
}

export interface ConfigObject {
  name: string;
  process: ProcessConfig[];
}

export interface MetaConfig {
  name: string;
  version: string;
}

export interface JobConfig {
  job: string;
  config: ConfigObject;
  meta: MetaConfig;
}

export interface ConfigDoc {
  title: string | React.ReactNode;
  description: React.ReactNode;
}

export interface SelectOption {
  readonly value: string;
  readonly label: string;
}
export interface GroupedSelectOption {
  readonly label: string;
  readonly options: SelectOption[];
}

export type JobStatus = 'queued' | 'running' | 'stopping' | 'stopped' | 'completed' | 'error';
