# Signed Subject Boost (local CLI)

The signed-loss recipe is independent of ordinary Subject Boost. It applies an extra
loss term of -0.5 to explicitly planned updates using targets generated from the same
frozen MOSS Base. It does not replace the original positive training pass.

Run `python backend/run_signed_subject_boost.py --help` with the compatible Kohaku
trainer installed. Supply the native trainer config, the per-image caption bank, an
ordered update plan, the frozen-model target manifest, and either a reviewed Subject
Boost manifest or `--prepare-masks OUTPUT_DIR`. The latter uses the same automatic
mask pipeline as the ordinary Subject Boost worker and requires an explicit
`--start`. Otherwise the command only checks the inputs.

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

This CLI is not the graphical job-queue workflow or Face Boost.


## Local execution and desktop agents

A desktop agent can help prepare the caption bank or verify the plan, then use the
same local preflight and launch. The repo does not depend on a vendor-specific
desktop API or silently send images to a hosted service. Local mask model quality
and the percentage of approved masks are reported separately from whether the
workflow worked. An uncertain region skips the extra regional loss rather than
forcing a mask. Signed render targets remain tied to the configured frozen base;
a desktop agent does not replace that renderer.

On Windows/CUDA, a three-image case completed automatic preparation and training. A second check reused valid targets after a run rename; a damaged caption digest failed preflight. The short resume tests compare the next signed update with an uninterrupted run. These checks validate the control flow, not mask quality across all datasets or bitwise deterministic GPU training.

## Checkpoint continuation

Use a native checkpoint directory from this signed recipe, not an inference
adapter. In a copy of the original config, set `RESUME` to the absolute path
of a saved `step_XXXXXXXX` directory and choose a new `RUN_NAME`. Keep the
original total `STEPS`, caption bank, step plan, model, data and
training settings. Pass the same verified `--mask-manifest` and
`--target-manifest` instead of regenerating inputs. The launcher prints the exact two manifest paths; use those paths rather than guessing the cache folder.

```shell
python backend/run_signed_subject_boost.py --config resume.json --caption-bank captions --plan updates.json --target-manifest work/signed/manifest.json --mask-manifest path/from/launcher/subject-boost-manifest.json --start
```

The launcher rejects older checkpoints without recipe fingerprints, mismatched
inputs, and checkpoints with no updates left in the same plan. Continuation
writes a separate run and never overwrites its source checkpoint. Its routing
audit contains only the remaining updates, with their original step numbers.
The native checkpoint and ComfyUI adapter are different artifacts.
