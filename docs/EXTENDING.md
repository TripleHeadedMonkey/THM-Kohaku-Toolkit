# Extending THM Kohaku Toolkit

Start with [the timestep sampler walkthrough](EXTENDING_TIMESTEPS.md). It traces
a working option from the job form to the trainer, gives you a runnable CPU check,
and shows what to change when developing a sampler of your own.

For local optimizer, scheduler, timestep, weighting, loss, caption, dataset source, planner and mask-provider drop-ins, start with the [local component guide](CUSTOM_COMPONENTS.md). Other component families use explicit source extension points; only the documented contracts are discoverable. Contributors add or
extend code in the Toolkit or its pinned trainer and test it through the standard
job path. A job file supplies data and settings; it cannot register Python code.

## Develop a preview people can use

The Toolkit implements and tests image diffusion training ideas on MOSS-Image.
Keep the concept separate from the current model integration: document the
training behavior, then name the model, optimizer and profiles actually verified.

- Give each feature its own settings, validation and opt-in control. A preset
  should change only its own feature. Test combinations rather than making one
  feature a requirement for another when it is not needed.
- Publish a preview when a trainer can run a working example and understand the
  limits. Document its inputs, how to validate them, and the result to verify.
  The [repo skills](../AGENTS.md) should point to that same path, so an agent can
  help prepare or review inputs when local automation is not reliable enough.
- Keep manual controls available. Label pilots separately and avoid claiming
  compatibility with models or workflows that have not been tested.

## The compatibility contract

The contract governs how an extension connects to the Toolkit, not what method
it implements. An experimental feature can introduce a new sampler, loss,
data view, or optimizer without inheriting unrelated training choices.

| Boundary | What a compatible extension needs to do |
| --- | --- |
| Job inputs | Use named, serializable settings with clear units, defaults and allowed values. Keep the feature off unless a job explicitly opts in. |
| Validation | State the model and runtime requirements. Reject invalid inputs and unverified combinations with an actionable reason instead of dropping settings or substituting a different algorithm. |
| Runtime | Register code explicitly in the appropriate registry or hook. Use the supplied RNG when sampling, keep worker state local, and restore temporary hooks on success, error or stop. |
| Composition | Touch only the feature’s own settings and outputs. Verify it alone, then test the combinations you intend to support. |
| Checkpoints | Preserve the state needed to continue the method. Reject incompatible recipe changes; verify an actual next update after pause and resume. |
| Evidence | Provide a small runnable example and an observable result. Distinguish CPU checks, GPU checks, and training-quality evidence. |

## Follow a job through the app

1. The editor lives in `ui/src/app/jobs/new/`. `jobConfig.ts` owns the shape and defaults; `SimpleJob.tsx` and `KohakuOptions.tsx` expose user controls. Add new feature controls in a focused form component. Include a tooltip, scope, and an unambiguous default. Use separate values when formats differ (for example prepared W4A8 versus scalar UIntX).
2. The inspect API in `ui/src/app/api/kohaku/inspect/` calls `backend/inspect_job.py`. `backend/aitk_bridge.py` translates job JSON into a native settings draft and compatibility flags. Keep feature-local parsing and validation in the owning module, and put only checks that combine multiple features in the bridge. Reject unsupported combinations with a reason rather than silently discarding a setting or substituting a different one.
3. `ui/cron/` owns queueing and starts an isolated worker. `backend/ui_launcher.py` loads the claimed job, checks the draft, and selects the checkpoint. `backend/engines/kohaku.py` calls the native Kohaku runtime. Keep host executable paths out of job JSON.
4. Put small adapters in `backend/skins/` and engine-specific plumbing in `backend/engines/`. Use the explicit registries in `backend/plugins.py` or `backend/core/registry.py` where the caller uses one. These are code-level extension points, not arbitrary executable plugins loaded from YAML. Reuse native callbacks, quantization, and streaming where possible. Wrap temporary hooks in a context manager and restore them even on exceptions.
5. If a feature changes weight layout, optimizer state, data order, or effective training behavior, make sure its settings are covered by checkpoint compatibility checks in `backend/skins/resume_recipe.py` or the applicable native check. Test an incompatible checkpoint and any preview-only edits you intend to permit.

### Example: modular training switches

The [Subject Boost form](../ui/src/app/jobs/new/SubjectBoostOptions.tsx) and
[scheduled update form](../ui/src/app/jobs/new/ScheduledUpdateOptions.tsx) each
own their inputs. Their tested defaults come from the same
[preset file](../backend/signed_subject_preset.json) the
[Python defaults loader](../backend/feature_presets.py) reads. Each feature
validates its own options; [feature composition](../backend/training_feature_policies.py)
collects the selected policies and checks interactions without enabling another
feature. Host settings such as [storage reserves](SIGNED_SUBJECT_BOOST.md#host-storage-reserves)
remain outside the training recipe.

### Example: optimizer and learning-rate settings

The editor composes independent `*JobCard.tsx` components in `SimpleJob.tsx`.
Add controls to the relevant card or create a focused component. The inherited
model catalog is retained separately as reference, not advertised as supported.

The [optimizer form](../ui/src/app/jobs/new/OptimizerOptions.tsx) owns editor
controls; the [optimizer translator](../backend/skins/aitk_optimizer_config.py)
owns optimizer parameters and validation. The
[learning-rate schedule form](../ui/src/app/jobs/new/LearningRateScheduleOptions.tsx)
and [schedule translator](../backend/skins/aitk_schedule_config.py) read the
same [schedule defaults](../backend/aitk_schedule_defaults.json). Keep shared
fallbacks there and expose tunable values through job settings. Keep genuine
runtime constraints explicit, and test both valid settings and the errors for
unsupported combinations.

### Model, dataset and objective policies

The bridge orchestrates the independent policies in evaluation order. Keep
feature-specific parsing and mutations inside their owning modules. Pass
inputs explicitly and return the derived settings; do not add a dependency on
the job editor or silently enable a different feature.

| Responsibility | Source |
| --- | --- |
| Model assets and architecture options | `backend/skins/aitk_model_config.py` |
| Adapter type, rank, dropout and target filters | `backend/skins/aitk_network_config.py` |
| Dataset normalization, caption sources and input policy | `backend/skins/aitk_dataset_config.py` |
| Loss, perceptual features, guidance and EMA configuration | `backend/skins/aitk_objective_config.py`; editor: `ObjectiveOptions.tsx` |
| Noise choices and loss-cap configuration | `backend/skins/aitk_noise_config.py` |
| Optimizer-specific runtime profiles | `backend/skins/aitk_optimizer_profile.py` |
| Text and vision encoder release | `backend/skins/aitk_encoder_profile.py`; editor: `EncoderOptions.tsx` |
| Full-model and experimental hardware support | `backend/skins/aitk_full_profile.py` |
| Quantization and offloading | `backend/skins/aitk_quantization_profile.py` |
| Mask and preservation composition | `backend/skins/aitk_preservation_config.py` |
| Caption workers and trigger behavior | `backend/skins/aitk_caption_config.py` |
| Dataset loss weights and regularization | `backend/skins/aitk_regularization_config.py` |
| Official edit compatibility | `backend/skins/aitk_edit_profile.py` |
| Resume controls and held-out validation | `backend/skins/aitk_resume_config.py`, `backend/skins/aitk_validation_profile.py` |

These boundaries do not change the serialized job or checkpoint format.
A verified hardware or algorithm restriction is not a preset: preserve
unsupported-profile errors until the broader profile is implemented and tested.
When making a structural change, compare complete translated drafts,
compatibility metadata and errors for existing jobs as well as new cases.

## Pick the nearest example

| Change | Start here | What to prove |
| --- | --- | --- |
| New loss or timestep weighting | `skins/aitk_x0_loss.py`, `skins/aitk_stock_weighting.py`, `engines/compat_contexts.py` | Reference values and gradients; a nonzero contribution; resume. |
| New optimizer or update mode | `skins/aitk_extra_optimizers.py`, `skins/optimizer_resume_identity.py`, `skins/automagic_experiment_backward.py` | Exactly one update per step; preserved state; matching next update after restart. |
| New frozen weight format | `engines/stock_uintx.py`, `skins/stock_uintx_weights.py`, `skins/stock_uintx_ring.py` | Packed round-trip, gradient flow, bounded streaming, format-specific checkpoint identity. |
| Dataset, caption, or mask behaviour | `skins/dataset_resolutions.py`, `skins/caption_orientation.py`, `skins/external_masks.py`, `skins/mask_blur.py` | Same behaviour through caching and resume; do not alter raw references or preview prompts. |
| Preview or resume controls | `skins/preview_resume.py`, `skins/resume_lr.py`, `ui/src/app/jobs/new/ResumeTrainingControls.tsx` | Saved edits are used; allowed overrides preserve the optimizer. |

Backend example paths in this table are relative to `backend/`.

## Run a change safely

- Run `npx tsc --noEmit --incremental false` from `ui` before packaging. The build configuration alone is not a type check.
- Write a deterministic CPU test against the native/reference calculation. Exercise the first checkpoint that could reveal state corruption, not just the first batch.
- Use `backend/isolated_profile_acceptance.py` with a synthetic job JSON, a scratch directory, and a new label. Start with `--dry-run`; a GPU test adds `--gpu-uuid` and can add `--pause-step`. Keep assets used by the fixture under scratch as required by that harness. Never point a fixture at the live queue or a personal dataset.
- For a UI change, verify save and reopen. For a training change, verify first update, checkpoint restart, optimizer state, and a usable export. Test materially different paths directly and label shared-path coverage rather than claiming you tested every combination.
- Add the result and constraints to the release checklist or capabilities document. Keep logs and checkpoints out of source control.

## Host configuration

`KOHAKU_MOSS_HOME` selects the trainer checkout and `KOHAKU_MOSS_PYTHON` optionally selects its interpreter. Keep paths, assets, and output directories local. Start the web app on loopback unless you are responsible for securing a separate deployment. Jobs can run code through the native trainer and are not designed for untrusted multi-user operation.
