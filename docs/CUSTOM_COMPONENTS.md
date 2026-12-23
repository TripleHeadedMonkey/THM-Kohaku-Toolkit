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
   into the corresponding folder under `custom_components/` (optimizers, schedulers, timesteps, weightings, or losses).
   Each component is a folder named `custom_<id>`, containing just
   `component.json` and `implementation.py`. You can set the host environment
   variable `KOHAKU_CUSTOM_COMPONENTS` to an absolute alternative root.
3. Choose a unique name beginning with `custom_` and edit its manifest and adapter.
   Run `python -B backend/custom_components.py` to see the discovered descriptors.
   Refresh the local component list (or the job editor). The selector and editable settings are generated from
   the manifest; no UI rebuild or core modifications are needed for each component.
4. Select both components or only one. Validate the job as usual and run a tiny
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

The folder and name must match. Kinds are `optimizer`, `scheduler`, `timestep`, `weighting`, and `loss`.
`state_bytes` is the optimizer-state byte estimate per trainable parameter;
schedulers omit it. A parameter has a label, type (`boolean`, `integer`,
`number` or `choice`) and default, with optional numeric `min`/`max`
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

## Validation, resume, and limits

An installed manifest supplies a content fingerprint for the code and
descriptor. The editor pins the selected version, and the resolved job stores its fingerprint
with optimizer or schedule settings; custom jobs require strict checkpoint validation.
After changing a component, use the discovered version explicitly in a fresh job. Changing
the descriptor, its Python source or training options must be treated as a
new job, rather than slipping new semantics into a resumed checkpoint.
External libraries themselves are not hashed; pin and record their versions.

API 1 is a conservative **ordinary BF16 MOSS Base adapter** path with standard
non-fused optimization. The five component kinds can be tested alone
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
