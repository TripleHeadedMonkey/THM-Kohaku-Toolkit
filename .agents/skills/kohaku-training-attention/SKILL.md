---
name: kohaku-training-attention
description: "Select or compare supported MOSS Full Model training attention backends, including the guarded paused-job backend switch."
---

# Training Attention

1. Read [Training attention](../../../docs/TRAINING_ATTENTION.md). This changes diffusion model training attention, not preview generation or text encoding. Preserve Preset default unless the user asks to choose a backend.
2. Match backend to GPU and installed libraries. Locked Efficient/cuDNN may fail on unsupported CUDA workloads; do not substitute a fallback or claim Intel support. Strict determinism on Efficient is not a cross-machine bitwise guarantee.
3. Changing a paused Full Model job requires **Allow a different attention backend when resuming**, normal resume validation and restored checkpoint state. Do not change a running job mid-step or reset it.
4. Before launch run **Check job settings**. For comparison, hold job settings fixed and report warmed step time, peak memory if measured, and any unsupported operations. Verify the policy in the worker log. Regression: backend/test_attention_resume_policy.py.
