import type { ProcessConfig } from '@/types';

export function enableArcEditProfile(process: ProcessConfig): ProcessConfig {
  const options = { ...process.kohaku_options };
  delete options.LOW_VRAM_FULL;
  delete options.ARC_XPU_FULL;
  delete options.ARC_XPU_FULL_PROBE;
  delete options.ALLOW_RESUME_ATTENTION_CHANGE;
  delete options.TRAIN_ATTENTION_BACKEND;
  delete options.SAMPLE_AT_START;
  options.ARC_XPU_EDIT = true;

  return {
    ...process,
    model: {
      ...process.model, compile: false, quantize: false, low_vram: false, layer_offloading: false,
      quantize_te: true, qtype_te: 'convrot8',
      model_kwargs: {
        ...process.model.model_kwargs, edit: true, kv_cache: true, match_target_res: true,
        control_image_max_pixels: 128 ** 2, vlm_max_pixels: 128 ** 2, dropout_text_only: false,
      },
    },
    network: {
      type: 'lora', linear: 4, linear_alpha: 4, conv: 0, conv_alpha: 0,
      lokr_full_rank: false, lokr_factor: -1, network_kwargs: { ignore_if_contains: [] },
    },
    datasets: process.datasets.map(dataset => ({
      ...dataset, resolution: [128], cache_latents_to_disk: false,
      caption_dropout_rate: 0, shuffle_tokens: false, token_dropout_rate: 0,
    })),
    train: {
      ...process.train, batch_size: 1, gradient_accumulation: 1, dtype: 'bf16',
      loss_type: 'mse', optimizer: 'adamw', optimizer_params: { weight_decay: 0, eps: 1e-8, betas: [0.9, 0.999] },
      lr: 0.0001, lr_scheduler: 'constant', max_grad_norm: 0, timestep_type: 'linear', content_or_style: 'balanced',
      gradient_checkpointing: true, train_unet: true, train_text_encoder: false,
      cache_text_embeddings: true, unload_text_encoder: true, skip_first_sample: true,
      force_first_sample: false, disable_sampling: true,
    },
    save: { ...process.save, save_format: 'comfy' },
    first_sample: null,
    kohaku_options: { ...options, NUM_WORKERS: 0 },
  };
}
