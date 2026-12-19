from aitk_bridge import inspect_job
job = {"job":"extension","config":{"name":"fixture","process":[{
    "type":"diffusion_trainer","training_folder":"out",
    "model":{"arch":"moss_image:base_edit","name_or_path":"test-bf16.safetensors",
             "quantize":False,"quantize_te":True,"qtype_te":"convrot8",
             "model_kwargs":{"edit":True,"kv_cache":True,"match_target_res":True,"control_image_max_pixels":16384,"vlm_max_pixels":16384,"dropout_text_only":False}},
    "network":{"type":"lora","linear":4,"linear_alpha":4},
    "train":{"steps":2,"gradient_checkpointing":True,"train_unet":True,
             "optimizer":"adamw","optimizer_params":{"weight_decay":0.01,"eps":1e-8},"lr":0.0001,
             "noise_scheduler":"flowmatch","timestep_type":"linear","content_or_style":"balanced",
             "dtype":"bf16","loss_type":"mse","batch_size":1,"gradient_accumulation":1,
             "cache_text_embeddings":True,"unload_text_encoder":True,"disable_sampling":True,
             "skip_first_sample":True,"force_first_sample":False},
    "sample":{"sample_every":0},
    "save":{"save_every":1,"save_format":"comfy","dtype":"bf16","max_step_saves_to_keep":2},
    "datasets":[{"folder_path":"target","control_path_1":"ref1","control_path_2":"ref2","resolution":[128]}],
    "kohaku_options":{"ARC_XPU_EDIT":True,"TEXT_ENCODER":"test-int8.safetensors","VAE":"test-vae.safetensors","NUM_WORKERS":0}
}]}}

def main():
    from copy import deepcopy
    from engines.accelerator_location import require_supported_xpu
    from engines.arc_edit import SETTINGS

    result = inspect_job(job)
    assert result["ready"], result["errors"]
    settings, compat = result["draft"], result["compat"]
    assert compat["arc_xpu_edit"] is True
    assert compat["strict_resume_recipe"] is True
    assert compat["official_moss_edit"]["require_two_references"] is True
    assert compat["official_moss_edit"]["prefill_release"] is True
    assert compat["official_moss_edit"]["cache_text"] is True
    assert tuple(settings["DATASETS"][0]["control_paths"]) == ("ref1", "ref2")
    assert settings["TARGET_AREA"] == 128**2 and settings["DIM"] == 4
    assert settings["SAVE_EVERY"] == 1 and settings["SAMPLE_EVERY"] == 0
    assert all(settings[key] == value for key, value in SETTINGS.items())
    require_supported_xpu(settings, compat)
    try:
        require_supported_xpu({**settings, "TEXT_DEVICE": "cuda"}, compat)
    except ValueError as exc:
        assert "cannot override" in str(exc)
    else:
        raise AssertionError("accepted a changed XPU profile")

    ordinary = deepcopy(job)
    del ordinary["config"]["process"][0]["kohaku_options"]["ARC_XPU_EDIT"]
    stock = inspect_job(ordinary)
    assert stock["ready"] and not stock["compat"].get("arc_xpu_edit"), stock["errors"]
    assert "TEXT_DEVICE" not in stock["draft"] and "KERNELS" not in stock["draft"]
    assert "require_two_references" not in stock["compat"]["official_moss_edit"]

    for section, key, value, message in [
        ("datasets", "control_path_2", "ref1", "two distinct ordered"),
        ("train", "unload_text_encoder", False, "cached encoder release"),
        ("train", "optimizer", "adam", "unfused AdamW"),
        ("kohaku_options", "ARC_XPU_EDIT", "true", "must be a boolean"),
    ]:
        invalid = deepcopy(job)
        target = invalid["config"]["process"][0][section]
        if isinstance(target, list):
            target = target[0]
        target[key] = value
        check = inspect_job(invalid)
        assert not check["ready"] and any(message in e for e in check["errors"]), check["errors"]


if __name__ == "__main__":
    main()
