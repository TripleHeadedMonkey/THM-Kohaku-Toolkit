# Local training component extensions

Use the native Kohaku implementation first. The Toolkit already adapts Kohaku's
optimizer registry and AnySchedule integration. A local component is useful when
you need a new algorithm, a different wrapper around an existing one, or a fast
isolated experiment without editing the Toolkit.

## Inspect the built-ins

Built-in choices remain in the same job-screen dropdowns, with their existing
defaults and profile checks. Their source boundaries are open:

- [Optimizer control](../ui/src/app/jobs/new/OptimizerOptions.tsx), [optimizer input policy](../backend/skins/aitk_optimizer_config.py), [compatibility builders](../backend/skins/aitk_extra_optimizers.py), [optimizer runtime profiles](../backend/skins/aitk_optimizer_profile.py).
- [Learning-rate control](../ui/src/app/jobs/new/LearningRateScheduleOptions.tsx), [shared defaults](../backend/aitk_schedule_defaults.json), [scheduler input policy](../backend/skins/aitk_schedule_config.py), [AnySchedule adapters](../backend/skins/lr_schedules.py).
- In the trainer checkout pinned by [trainer-lock.json](../trainer-lock.json), follow `src/kohakumoss/training/optim/optimizers/factory.py` and `src/kohakumoss/training/optim/schedule.py`. The native registries are the implementation boundary, not the UI.

Built-ins keep their established compatibility checks. The new manifest format
does not replace the native registries and does not require you to copy any
built-in algorithm into a plugin.

## Fast development loop

1. Install or obtain the implementation you want to adapt. Review it and its
   dependencies; executable Python has the privileges of your account.
2. In the Toolkit checkout, copy one of the [example folders](../examples/custom_components/)
   into the corresponding folder under `custom_components/` (optimizers, schedulers, timesteps, weightings, losses, captions, datasets, planners, masks, conditioning, updates, adapters, or full_weights).
   Each component is a folder named `custom_<id>`, containing just
   `component.json` and `implementation.py`. You can set the host environment
   variable `KOHAKU_CUSTOM_COMPONENTS` to an absolute alternative root.
3. Choose a unique name beginning with `custom_` and edit its manifest and adapter.
   Run `python -B backend/custom_components.py` to see the discovered descriptors.
   Refresh the local component list (or the job editor). The selector and editable settings are generated from
   the manifest; no UI rebuild or core modifications are needed for each component.
4. Select one or several compatible components. Validate the job as usual and run a tiny
   ordinary Base adapter job. Check outputs, then pause and resume. Change
   parameters and start a fresh test; do not change a component during training.

Local installed files are ignored by Git. Discovery reads JSON and computes
fingerprints; it never imports component code. Native preflight and the isolated
training worker load the **selected** implementation from the trusted local
directory. Never use the extension folder for arbitrary unreviewed downloads.

## Manifest contract, API 1

Example optimizer descriptor:

```json
{
  "api": 1,
  "name": "custom_native_adamw",
  "kind": "optimizer",
  "label": "Native AdamW adapter",
  "description": "An existing optimizer exposed through a local component.",
  "state_bytes": 8,
  "fields": {
    "amsgrad": {"type": "boolean", "label": "AMSGrad", "default": false}
  }
}
```

The folder and name must match. Kinds are `optimizer`, `scheduler`, `timestep`, `weighting`, `loss`, `caption`, `dataset`, `planner`, `mask`, `conditioning`, `update`, `adapter`, and `full_weight`.
`state_bytes` is the optimizer-state byte estimate per trainable parameter;
schedulers omit it. A parameter has a label, type (`boolean`, `integer`,
`number`, `text` or `choice`) and default, with optional numeric `min`/`max`
or a string `choices` list. Do not redeclare the shared job settings
(`lr`, `betas`, `eps`, `weight_decay`) or native schedule control keys.
No arbitrary import paths are taken from a job or manifest.

### Adapt an optimizer

The module exports `build_optimizer(groups, device, *, lr, betas, eps, **options)`.
Return a normal `torch.optim.Optimizer` with working `step`,
`state_dict` and `load_state_dict`. Kohaku supplies parameter groups and owns
weight decay and the training loop. If native code exists, delegate to the
native builder as shown in [the AdamW example](../examples/custom_components/optimizers/custom_native_adamw/implementation.py).

A typical adapter around an installed PyTorch optimizer package looks like
this (replace the import and arguments with the documented upstream API):

```python
from your_optimizer_package import YourOptimizer
from kohakumoss.training.optim.optimizers.factory import _plain_groups

def build_optimizer(groups, device, *, lr, betas, eps, momentum):
    return YourOptimizer(_plain_groups(groups), lr=lr, momentum=momentum)
```

In this example the upstream optimizer takes `momentum`, not `betas` or
`eps`. Declare `momentum` in the manifest and leave the upstream code
unchanged. Use an agent to write the adapter and run the smoke tests if you
do not want to write it yourself.

If adapting an external torch optimizer, forward only the keyword arguments
it actually accepts. Strip Kohaku-only group metadata using the native
`_plain_groups` helper if the optimizer expects stock PyTorch parameter
groups. Do not turn on optimizer-side weight decay as well as Kohaku decay.
If an implementation requires fused updates, closures, special distributed
state or other nonstandard lifecycle hooks, it does not meet the v1 contract;
add an explicit runtime integration rather than pretending it is compatible.

### Adapt a learning-rate scheduler

The module exports a class named `Scheduler` inheriting
`anyschedule.base.BaseScheduler`. It implements `_sub_init` for custom
fields and `_get_value(step)` for the factor relative to the job's learning
rate. Use the existing [linear wrapper](../examples/custom_components/schedulers/custom_linear/implementation.py)
as an example. If adapting a scheduler expressed in absolute learning rates,
convert the formula to a factor. A stateful scheduler that relies on a
different lifecycle needs an explicit adapter and a resume test, not a blind
copy of its class.

## Adapt timestep samplers, weighting and losses

All three use the same two-file manifest contract and selected-component loading
as optimizers and learning-rate schedulers. The core passes the native Kohaku
arguments; keep the original algorithms wherever possible. In the pinned
trainer, see `src/kohakumoss/diffusion/timestep/` and
`src/kohakumoss/diffusion/objective/`.

| Kind | Python export | Native contract |
| --- | --- | --- |
| `timestep` | `build_sampler(**options)` | Return a sampler with `sample(batch, generator, step)` returning one sigma per sample. Use the supplied RNG, keep values in the valid sigma interval, and do not store hidden uncheckpointed state. |
| `weighting` | `build_weighting(**options)` | Return a callable `weighting(sigma, weight)` returning per-sample weights, preserving the input's shape/device and the data weights. |
| `loss` | `build_loss(token_mse, masked, **options)` | Return a callable `loss(pred, target, seg, weight, mask)` giving the differentiable FP32 **sum**, not an already-averaged batch loss. The trainer owns normalization. |

See the [native uniform sampler](../examples/custom_components/timesteps/custom_native_uniform/implementation.py),
[native weighting blend](../examples/custom_components/weightings/custom_sigma_blend/implementation.py),
and [native Huber adapter](../examples/custom_components/losses/custom_native_huber/implementation.py).
Use the Timestep Type, Base timestep loss weighting and Loss Type selectors.
Custom samplers declare their own bias and range settings; built-in dynamic shift
and stock weighting profiles must not be combined accidentally. The custom
weighting slot is independent of the sampler and the loss.

Optionally export `validate_options(**options)` for cross-field constraints
before construction (e.g. requiring a sampler's minimum sigma below its maximum).
Keep validation side-effect-free. A stateful sampler or objective needs a
separate explicit checkpoint integration before it can be supported.

## Adapt captions, dataset sources and crop planners

The data components use Kohaku's existing `CAPTIONS`, `SOURCES` and
`PLANNERS` registries. Find native contracts in the pinned trainer under
`src/kohakumoss_data/caption/`, `sources/` and `resolution/`.

| Kind | Python export | Native contract |
| --- | --- | --- |
| `caption` | `build_caption(**options)` | Return a template implementing `render(row,rng)` and `estimate_chars(catalog)`. Use the supplied seeded generator and a conservative character estimate. |
| `dataset` | `build_source(path,txt_as,**options)` | Return a source implementing `walk()` and `open(locator)`. Preserve deterministic ordering, accurate content stamps and original files; use native source classes where available. |
| `planner` | `build_planner(**kwargs)` (native inputs plus declared options) | Return a native-compatible planner implementing `plan(index,rank,world)`, with the full native planner state and target geometry. Prefer the native planner API for bucketing, crop and seeded augmentation. |

Copy the examples:
[natural caption prefix](../examples/custom_components/captions/custom_caption_prefix/implementation.py),
[folder scope](../examples/custom_components/datasets/custom_folder_scope/implementation.py),
and [native crop planner](../examples/custom_components/planners/custom_native_crop/implementation.py).
Use Dataset source and Caption template per dataset, and Dataset resolution
and crop planner for the job. A custom source or caption replaces the matching
native implementation, not every other feature. A custom planner replaces
the default native resolution planner, not an independently enabled specialized
grid.

The v1 data path defaults absent loader workers to zero and scan workers to
one; explicitly higher counts are rejected because locally imported Python
components are not guaranteed importable in spawned workers. Catalog identity
includes source options and file fingerprints. Caption template and planner
identity are retained in strict checkpoints. Do not change the dataset or its
annotations mid-resume. Dataset contents and external libraries are not
globally fingerprinted merely by installing a component. Mask-generation providers are a separate preparation stage.

### Adapt a mask provider

Export `build_mask_provider(**options)` returning a callable
`provider(pixels: PIL.Image.Image, caption: str)`. Return a same-size
grayscale PIL image (mode L), or None if the source has no usable mask.
The input is EXIF-oriented and the provider must not write to the source
dataset. See the [alpha provider](../examples/custom_components/masks/custom_alpha_provider/implementation.py).
Choose Automatic local mask provider in the dataset's mask controls.
It is independent of Subject Boost and other mask methods.

The worker creates a content-indexed mask cache in the job output, validates
each mask and records the receipt in the checkpoint recipe. A skipped
image uses uniform loss; if every image is skipped, preparation fails.
A resumed job reuses verified masks; changed images, captions, provider
files or mask bytes are rejected rather than silently regenerated.
The v1 provider path uses the native external-mask integration for a flat
ordinary image folder, batch-one BF16 Base MSE, without other mask sources
or extra objectives. Other profiles need separate compatibility tests.

## Validation, resume, and limits

An installed manifest supplies a content fingerprint for the code and
descriptor. The editor pins the selected version, and the resolved job stores its fingerprint
with optimizer or schedule settings; custom jobs require strict checkpoint validation.
After changing a component, use the discovered version explicitly in a fresh job. Changing
the descriptor, its Python source or training options must be treated as a
new job, rather than slipping new semantics into a resumed checkpoint.
External libraries themselves are not hashed; pin and record their versions.

API 1 is a conservative **ordinary BF16 MOSS Base adapter** path with standard
non-fused optimization. The component kinds can be tested alone
or together; additional objectives and hardware-specific profiles are not
advertised as verified. The Toolkit does not claim downloaded implementations
are safe, numerically correct or universally compatible.

Run the CPU smoke check in the pinned trainer environment:

```powershell
python -B backend/test_custom_components.py
```

It checks manifest discovery and validation, loading only the selected code,
native optimizer and scheduler steps, identical continuation after saving
optimizer/scheduler state, and changed-source rejection. A real GPU trial
is still the appropriate next check for a new component's memory and
training quality.


### Verified example pair

The example AdamW and Linear adapters were installed into an isolated host
component directory, discovered by the catalog API and rendered in the existing
optimizer and scheduler selectors. A three-update 256px MOSS Base LoRA job on an
RTX 3090 used both components through the normal queue. It paused after the first
update, resumed at the second, followed the expected linear rate
(6.667e-5, 8.333e-5, 1e-4), and produced a ComfyUI adapter. The CPU smoke test
compares a resumed update with an uninterrupted update exactly. This verifies
the v1 integration contract for these examples, not every possible component.


### Verified objective components

The three objective examples were discovered using the same manifest catalog.
The CPU proof exercises deterministic sampler RNG continuation, per-sample
weighting, a finite differentiable loss, and independent component settings.
A second three-update, 256px Base LoRA queue job on RTX 3090 selected all five
examples together, paused, resumed, and exported successfully. Built-in job
translations remained unchanged. This is a compatibility smoke test, not a
claim that a custom objective improves image quality.

### Verified data components

A third three-update 256px Base LoRA queue job on RTX 3090 combined the
five optimizer, schedule and objective components with all three data
components. The normal editor/catalog discovered all eight, and the job
paused, resumed and exported. CPU tests exercised the native dataset catalog,
caption and crop planning and deterministic reconstruction. New augmentation
or balancing algorithms can be investigated through the native data planner
contract; there is not yet a separate universal augmentation hook.

### Verified mask provider

A separate three-update, 256px Base LoRA queue job on RTX 3090 used
the example alpha mask provider with one partial-alpha image and one
ordinary RGB image. Training used uniform loss for the unmatched image,
paused after the first checkpoint, matched the generated mask after resume,
completed all remaining updates, and exported the adapter.
The CPU test also verifies unchanged mask cache reuse and rejects a changed
source caption on resume.

## Conditioning and training-step loss extensions

Two independent controls under **Local conditioning and update hooks** are
discoverable through the same manifest and version contract. They are optional.

- Conditioning: in conditioning/custom_<id>, export
  build_conditioning(**options), returning a callable (text, completed_step) ->
  text. The native trainer supplies the positive embedding after noise preparation
  and before prediction. A copy is passed so cached caption tensors are not
  modified. Return the same shape, dtype and device. See the
  [native contrast curve example](../examples/custom_components/conditioning/custom_native_contrast/implementation.py).
  It wraps Kohaku's existing conditioning operation and ContrastSchedule.
- Update: in updates/custom_<id>, export build_update_hook(**options), returning
  a callable (loss, completed_step) -> loss. The loss is an already-normalized,
  differentiable scalar, before backward. Preserve device, dtype, shape and
  the gradient graph. See the [periodic scale example](../examples/custom_components/updates/custom_periodic_loss_scale/implementation.py).
  A coefficient below zero reverses the selected loss gradient; this is not
  the same as Signed Loss target replay.

The trainer owns step sequencing, RNG, backward, optimizer and checkpointing.
The supplied completed_step is the persisted zero-based update counter, not
a process-local counter. Components must be deterministic functions of their
arguments and manifest options; do not use random side effects, hidden state,
or modify the input in place. The runtime checks tensor compatibility and
finite values, and restores native methods on exit even after an exception.
Strict checkpoint fingerprints include the component code and its settings.
Do not change them when resuming.

API 1 tests these hooks with ordinary BF16 MOSS Base adapter training,
batch and accumulation one. Extra objectives, fused updates, grouped caption
views, built-in contrast, Signed Loss target replay and Subject Boost are
separate paths, not silently combined. Their existing user settings and
implementations remain unchanged. A future target-preparation or multi-pass
extension needs an explicit compatible lifecycle rather than a hook that
replaces the whole trainer.

### Verified conditioning/update pair

A three-update 256px Base LoRA job on RTX 3090 selected both example hooks
through the real queue, paused after update one and resumed. Logs confirmed
both hooks received completed-step indices 0, 1 and 2, and the adapter exported.
CPU checks verified the native curve, gradient scaling, independent selection,
restoration on exception and changed-code rejection. Existing job translations
matched the previous release across 3,360 configurations.

## Adapt a training adapter architecture

Use the native Kohaku adapter Kind registry and LyCORIS construction path;
do not fork the training driver. Inspect the pinned trainer's
kohakumoss/adapters/kinds/record.py, kinds/lowrank.py, build/config.py and
train/adapter_set.py. Built-in LoRA, LoHa and LoKr remain ordinary target types.

Place a manifest of kind adapter in adapters/custom_<id>. The Python
module exports build_adapter_kind(name), returning a native Kind with
name=name, algos={name:name}, a new LycorisBaseModule subclass, its
diff_weight implementation, and an explicit comfy_tensors implementation.
Reuse native Kind fields and module code when applicable. The adapter class
constructor accepts manifest options as keywords in addition to the normal
LyCORIS constructor arguments. Rank, alpha, targets, placement, optimizer,
checkpoint and export remain owned by the native trainer.
The host registers only the selected unique name and module class in the
native registries and extends the native validation allowlist for that name.
Neither built-ins nor their constructors are replaced.

The [native LoHa initialization example](../examples/custom_components/adapters/custom_native_loha_init/implementation.py)
inherits Kohaku's LoHa record and LyCORIS module and adjusts the initial
nonzero factors. Its export is ordinary LoHa, not a new unsupported Comfy
tensor format. More novel architectures must define mathematically
equivalent Comfy tensors (such as an exact dense diff where appropriate)
and demonstrate the equivalence. A valid training checkpoint alone does
not prove that an inference format understands the new representation.

Refresh local components under Target Type and select the custom adapter.
The selected code fingerprint and constructor options are in the native
ALGO_KWARGS and strict checkpoint recipe. Keep the same source and options
when resuming. A raw native checkpoint using a custom name requires the
same registered implementation to reconstruct it; use the verified Toolkit
workflow rather than expecting an unmodified native CLI to load that name.

API 1 is for deterministic rank-based MOSS Base adapters, with ordinary
BF16 non-fused batch-one training and Comfy export. Additional stateful
or rankless algorithms, full-weight fine-tuning, text adapters, and extra
objectives need a separate verified contract. A third-party implementation
may use more memory than the tested examples; begin with a small job.

### Verified adapter example

The CPU proof uses the native MossLinear, Kind, adapter set and optimizer.
It verifies a nonzero gradient, changed trainable weights, exact next-update
continuation after restore, and that the LoHa tensor formula agrees with
the native learned weight delta. Changing the component source is rejected
and native LoHa's registry entry is untouched. A three-update, 256px Base
queue job on RTX 3090 constructed 252 custom adapter modules, paused,
resumed and exported a Comfy adapter. The previous 3,360 built-in
configuration translations remained unchanged.

All 1,260 exported GPU tensors also matched the final raw checkpoint after
conversion to the export dtype.

## Selective full-weight methods

Full-weight extensions use Kohaku's FullTrainable object rather than the
LyCORIS adapter registry. They operate on selected complete dense linear
matrices of an otherwise frozen BF16 MOSS Base model. Choose Full Model
and a Local full-weight method, supply exact native module paths, and set
the maximum number of trainable elements (including any factors).

Place a reviewed full_weight manifest and Python implementation in
full_weights/custom_<id>. Export build_full_weight_method(**options),
returning a callable (name, weight) -> None or torch.nn.Module. The callable
is invoked once per selected dense matrix. None selects the actual full
weight for direct optimization. Otherwise the module parametrizes the
weight, must start exactly at the base matrix, and must expose full-size
floating-point trainable factors on the same device. Do not use extra
mutable state, hidden random side effects, low-rank matrices or in-place
writes to the base weight. The native optimizer, checkpoint, and merged
export own the training lifecycle.

Compare [direct full-matrix training](../examples/custom_components/full_weights/custom_direct_matrix/implementation.py)
with [Hadamard-gated full-matrix training](../examples/custom_components/full_weights/custom_hadamard_matrix/implementation.py).
The Hadamard example uses W = W0 + D * G, with full-size trainable D=0
and G=1 at initialization and element-wise multiplication. Both factors
receive ordinary gradients; the gate initially has zero gradient because
D is zero. It is neither a low-rank adapter nor an averaging operation.
The export materializes the effective trained weight through Kohaku's
native export-state function; the factors stay in the resumable training
checkpoint rather than in the inference model. Small selected factors
retain FP32 master precision while computation stays BF16.

The v1 path intentionally selects only dense resident matrices, with the
existing ordinary Base Adafactor profile, no previews or fused updates,
and one final merged Comfy model. It checks the explicit element budget
before and after construction, and the host must have disk space for the
base-size export and two compact training states. This is not arbitrary
whole-model Hadamard fine-tuning: two trainable full-size factors for every
weight would require substantially more memory. Do not change the target
list, code, or settings across a checkpoint resume.

The matched native-linear CPU test verifies identical initialization and
first direct/Hadamard update, nontrivial gate learning, exact next-update
continuation after checkpoint restore, and equivalence of the effective
weight to the folded product. This is a mechanism test, not evidence of
better image quality.

### Verified MOSS GPU mechanism

A three-update 256px MOSS Base job at a starting rate of 2e-5 selected
final_linear_video (128 x 3072) and trained two FP32 full-size factors,
786,432 elements total. The queue paused after update one. Re-launching in
a fresh worker restored the checkpoint, completed updates two and three,
and exported the full merged Comfy model. The first checkpoint contained
a nonzero delta and unchanged unit gate, as expected. At the final
checkpoint all 393,216 delta elements and 392,045 gate elements had
changed. The BF16 merged matrix exactly matched the original matrix plus
the learned factor product after normal dtype conversion. All 462
unselected exported tensors matched the original after normal QKV splitting
and export dtype conversion. The Windows UI type check/build
and 3,360 built-in job comparisons passed.

The direct example was tested in the matched native-linear CPU fixture;
the Hadamard example also passed the real MOSS GPU proof. No model-quality
advantage is claimed. The experiment does not establish that all
full-model matrices can simultaneously use this two-factor scheme on a
24 GiB GPU.
