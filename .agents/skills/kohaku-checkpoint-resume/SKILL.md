---
name: kohaku-checkpoint-resume
description: "Resume an existing Toolkit checkpoint through validated controls while preserving weights and optimizer state. Use for an explicit resume request, not a fresh run."
---

# Checkpoint Resume

1. Identify the intended paused job and its matching trainer checkpoint. An exported LoRA or model alone is not resume state. Verify saved optimizer, step and recipe; do not substitute files from a different run.
2. Keep model, dataset, optimizer, batch configuration and cache identity fixed unless this profile explicitly supports the requested change. Use the job's resume controls and **Check job settings**; if validation refuses, report the mismatch instead of editing metadata or forcing a fresh start.
3. An allowed learning-rate change or opted-in attention switch is not general permission to alter other settings. See kohaku-training-attention for that specific switch.
4. On an authorized resume, verify the first logged step continues the saved count and the intended change is recorded; otherwise stop and report. See [resume controls](../../../ui/src/app/jobs/new/ResumeTrainingControls.tsx), backend/test_resume_recipe.py and backend/test_attention_resume_policy.py.
