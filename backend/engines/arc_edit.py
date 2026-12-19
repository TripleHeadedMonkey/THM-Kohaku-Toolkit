"""The opt-in Windows Intel XPU profile for ordered two-reference Edit LoRA."""

from copy import deepcopy


SETTINGS = {
    "BASE_PRECISION": "compute",
    "TEXT_DEVICE": "cpu",
    "TEXT_ENCODE": {"memory": "resident"},
    "TEXT_CACHE": "off",  # Official Edit uses its separate reference-aware cache.
    "VAE_ENCODE": {"memory": "offload", "compile": "off"},
    "LATENT_CACHE": "off",
    "MEMORY_PROFILE": "manual",
    "STREAM": "ring",
    "STREAM_RESIDENT": 2,
    "PIN_MEMORY": False,
    "PINNED": False,
    "ACT_OFFLOAD": True,
    "FUSED_STEP": False,
    "GRAD_OFFLOAD": False,
    "CHECKPOINT": "block",
    "COMPILE": "off",
    "TUNE": "off",
    "TRAIN_ATTENTION_BACKEND": "preset",
    "MAX_TOKENS": 4096,
    "NUM_WORKERS": 0,
    "KERNELS": dict.fromkeys((
        "rms_norm", "rms_norm_mod", "qk_norm_rope", "attention_varlen", "situ_glu",
        "gated_residual", "token_mse", "linear_qk_rope", "linear_situ",
        "linear_gated_residual",
    ), "eager"),
}


def check_recipe(settings, official):
    rows = settings.get("DATASETS") or []
    if (len(rows) != 1 or rows[0].get("source") != "aitk_moss_control_folder"
            or rows[0].get("same_folder_count") or not all(
                isinstance(p, str) and p.strip() for p in rows[0].get("control_paths", ())
            ) or len(set(rows[0].get("control_paths") or ())) != 2
            or len(rows[0].get("control_paths") or ()) != 2):
        raise ValueError("Intel XPU Edit LoRA needs one dataset with two distinct ordered control folders")
    if (not settings.get("EDIT_TRAINING") or settings.get("ALGO") != "lora"
            or settings.get("PRECISION") != "bf16" or settings.get("LOSS") != "mse"
            or settings.get("OPTIMIZER") != "adamw"
            or (settings.get("OPTIMIZER_KWARGS") or {}).get("fused")
            or settings.get("BATCH_SIZE") != 1 or settings.get("GRAD_ACC") != 1
            or settings.get("TRAIN_QWEN_TEXT") or settings.get("SAMPLE_AT_START")
            or settings.get("SAMPLE_EVERY")):
        raise ValueError("Intel XPU Edit requires batch-one BF16 MSE Edit LoRA, unfused AdamW, and no previews")
    if (not official or not all(official.get(key) is True for key in (
            "kv_cache", "match_target_res", "cache_text", "prefill_release"))
            or official.get("occurrence_prefill") or official.get("reference_cache_flags")):
        raise ValueError("Intel XPU Edit needs fixed references with isolated attention, matching resolution and cached encoder release")


def apply_profile(settings, official):
    check_recipe(settings, official)
    settings.update(deepcopy(SETTINGS))
    official["require_two_references"] = True


def validate_profile(settings, compat):
    check_recipe(settings, compat.get("official_moss_edit"))
    if compat["official_moss_edit"].get("require_two_references") is not True:
        raise ValueError("Intel XPU Edit requires both fixed references on every target")
    if any(settings.get(key) != value for key, value in SETTINGS.items()):
        raise ValueError("Intel XPU Edit LoRA cannot override the CPU encoder, offload or plain PyTorch profile")
