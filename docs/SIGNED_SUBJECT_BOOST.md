# Signed Loss and Name-only updates

The signed-loss recipe is independent of ordinary Subject Boost. It applies an extra
loss term of -0.5 to explicitly planned updates using targets generated from the same
frozen MOSS Base. It does not replace the original positive training pass.

## From the job screen

In a MOSS Base adapter job, open **Training**. **Signed Loss** and **Name-only**
each have their own toggle, settings, and **Apply tested preset** button. Applying
one preset leaves other features and job settings intact. The verified settings
are a signed coefficient of -0.5 for 10% of updates, and Name-only for 28/300 of
updates. If both are enabled, the Name-only preset overlaps with 10% of the
signed updates (3 of 30 in a 300-update run).

Signed Loss uses a frozen-base target and requires neither named captions nor
masks. Its target sampler settings are separate from training previews. Name-only uses matching `<stem>.name.txt` files containing one reviewed
`/@name/` tag and needs no targets by itself. Images without a valid tag are
not selected for a Name-only update. Those updates use the name instead of the
caption mix and skip regional loss; other updates retain their normal caption
and any separately enabled Subject Boost. Caption Priority can use the built-in variants or a **Reviewed caption cuts
folder**. With the tested 40/20/40 weights and a reviewed bank, it rotates
Action/Pose with Scene, and Form/Texture with Mode, as in the tested combination.
The reviewed bank can also be used without Signed Loss or Name-only. Each JSON
must use the image stem, and its full caption must match the image sidecar.

Choose a flat folder with unique image stems and matching `.txt` captions.
Supported profiles use one CUDA device, MOSS Base LoRA or deferred Automagic3
LoHa, MSE, batch and accumulation one, a frozen online text encoder, and no
competing global masks or compiled/fused updates. Subject Boost can be selected
separately. To use the verified LoHa contrast combination, choose non-fused
Automagic3 and the tested Blank Preservation preset, which uses the selected
base weights as its frozen teacher. For the 24 GB CUDA LoHa profile, enable
the separate **Gradient Checkpointing** and text cache settings; the tested
combined run uses block checkpointing and encoder/model streaming. Feature
presets do not change these memory settings. Keep the job's prepared inputs
and original settings to resume the same job. Resuming does not extend a
completed schedule.

## From the terminal

Run `python backend/run_signed_subject_boost.py --help` with the compatible Kohaku
trainer installed. Supply the native config, caption bank and ordered update plan.
For signed updates supply a verified target manifest or `--prepare-targets OUTPUT_DIR`.
For Subject Boost, supply a reviewed mask manifest or `--prepare-masks OUTPUT_DIR`.
Omit both mask flags for mask-free training, and omit both target flags when the
plan contains no signed updates. Automatic preparation requires explicit `--start`;
otherwise the command only checks saved inputs.

Generate an ordered plan on CPU using the native trainer's image order. Choose the counts for name-only updates, signed updates, and updates that count toward both. This writes new JSON without starting training:

```shell
python backend/plan_signed_subject_boost.py --config native.json --caption-bank captions --output updates.json --name-only 28 --signed 30 --overlap 3 --seed 0
```

Use counts appropriate for your dataset and training schedule. These values are an example.

The update plan contains one object per step with a one-based `update`, dataset
`stem`, `name_only` and `signed_negative`. Each caption bank JSON is named by its
dataset stem and contains `master`, `action_pose`, `scene`, `form_texture`,
`mode`, and an optional verified slash-at `name`. Unnamed or rejected images keep
their ordinary image pass. The native one-device MOSS Base LoRA or deferred Automagic3 LoHa config must
already describe the intended caption priority and optimizer; this launcher
does not invent a plan or silently change settings.

The signed bank has one receipt per generated target and one digest-only row
per planned signed update. Validation matches each row to the verified source
weights, training caption, receipt and PNG before optimization. To render the
targets automatically in an isolated process, pass `--prepare-targets TARGET_DIR`
instead of `--target-manifest`. Completed render receipts are reused only if they
match the frozen model and plan. For a fresh workflow with both preparation stages:

```shell
python backend/run_signed_subject_boost.py --config native.json --caption-bank captions --plan updates.json --prepare-targets work/signed --prepare-masks work/masks --start
```

This CLI is independent of Face Boost.


## Local execution and desktop agents

A desktop agent can help prepare the caption bank or verify the plan, then use the
same local preflight and launch. The repo does not depend on a vendor-specific
desktop API or silently send images to a hosted service. Local mask model quality
and the percentage of approved masks are reported separately from whether the
workflow worked. An uncertain region skips the extra regional loss rather than
forcing a mask. Signed render targets remain tied to the configured frozen base;
a desktop agent does not replace that renderer.

On Windows/CUDA, a three-image case completed automatic preparation and training. A second check reused valid targets after a run rename; a damaged caption digest failed preflight. The short resume tests compare the next signed update with an uninterrupted run. These checks validate the control flow, not mask quality across all datasets or bitwise deterministic GPU training.

## Host storage reserves

These limits protect the output drive and are not job or preset settings.
The defaults reserve 20 GiB before scheduled training, 10 GiB before target
preparation, and 2 GiB during target rendering. To reserve more space on a
particular installation, add `storage_reserve_gib` to `kohaku_host_settings.json`.
For example: `{"storage_reserve_gib":{"scheduled_training":30}}`. The supported
keys are `scheduled_training`, `signed_target_workspace`, and
`signed_target_rendering`. An override cannot lower the default safety reserve.
These host settings do not change a job's checkpoint recipe.

## Checkpoint continuation

Use a native checkpoint directory from this signed recipe, not an inference
adapter. In a copy of the original config, set `RESUME` to the absolute path
of a saved `step_XXXXXXXX` directory and choose a new `RUN_NAME`. Keep the
original total `STEPS`, caption bank, step plan, model, data and
training settings. Pass the same verified manifests for whichever features used them, rather than
regenerating inputs. The launcher prints their paths; use those paths rather than guessing the cache folder.

```shell
python backend/run_signed_subject_boost.py --config resume.json --caption-bank captions --plan updates.json --target-manifest work/signed/manifest.json --mask-manifest path/from/launcher/subject-boost-manifest.json --start
```

The launcher rejects older checkpoints without recipe fingerprints, mismatched
inputs, and checkpoints with no updates left in the same plan. Continuation
writes a separate run and never overwrites its source checkpoint. Its routing
audit contains only the remaining updates, with their original step numbers.
The native checkpoint and ComfyUI adapter are different artifacts.
