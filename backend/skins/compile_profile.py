"""Guard the GPU-verified opt-in whole-model compile profile."""
def is_base_model(model):
    if model.get("arch")=="moss_image:base":
        return True
    from pathlib import PureWindowsPath
    name=PureWindowsPath(str(model.get("name_or_path",""))).name.casefold()
    return model.get("arch")=="moss_image" and name in {"moss_image_base.safetensors", "moss_image_base_bf16.safetensors", "moss-image-base"}


def whole_model_compile_issue(model, process, draft, algo, edit_mode):
    train=process.get("train") or {}
    datasets=process.get("datasets") or []
    opts=process.get("kohaku_options") or {}
    base_arch=is_base_model(model)
    supported_options={"TEXT_ENCODER", "TEXT_ENCODE", "VAE", "STREAM", "STREAM_RESIDENT",
                       "BASE_PRECISION", "NUM_WORKERS", "DATA_SCAN_WORKERS", "TUNE",
                       "METRICS_LEVEL", "STRICT_RESUME_RECIPE"}
    unsupported_train=("do_cfg","inverted_mask_prior","blank_prompt_preservation",
                       "diff_output_preservation","target_norm_std","t0_loss_target",
                       "do_fft_loss","diffusion_feature_extractor_path","validation_config",
                       "max_loss","noise_offset","force_consistent_noise")
    if (edit_mode or not base_arch or algo!="lora"
        or model.get("quantize",False) or model.get("layer_offloading",False)
        or not 1<=len(datasets)<=2 or any(ds.get("resolution") not in (256,[256]) for ds in datasets)
        or any(ds.get(k) for ds in datasets for k in ("alpha_mask","mask_path","is_reg","caption_dropout_rate"))
        or set(opts)-supported_options or draft.get("BASE_PRECISION")!="int8"
        or draft.get("STREAM")!="off" or draft.get("CHECKPOINT")!="none"
        or draft.get("PRECISION")!="bf16" or draft.get("BATCH_SIZE")!=1 or draft.get("GRAD_ACC")!=1
        or draft.get("OPTIMIZER")!="adamw" or train.get("optimizer_params")
        or train.get("lr_scheduler","constant")!="constant"
        or draft.get("LOSS")!="mse" or train.get("timestep_type","linear")!="linear"
        or draft.get("MASKED_TRAINING") or draft.get("EMA") or draft.get("SAMPLE_EVERY")
        or draft.get("SAMPLE_AT_START") or train.get("disable_sampling") is not True
        or any(train.get(k) for k in unsupported_train)):
        return ("Whole-model compile is verified only for 256px MOSS Base BF16 AdamW LoRA, "
                "one batch and accumulation, resident INT8 weights, activation checkpointing "
                "off, and no masks, auxiliary losses or previews. Existing block compilation "
                "remains available.")
    return None
