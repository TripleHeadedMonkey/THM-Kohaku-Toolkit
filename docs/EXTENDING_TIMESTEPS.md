# Walkthrough: extend timestep sampling

A timestep sampler decides how much noise the trainer adds to each training
example. This walkthrough follows the existing **Linear** setting, runs it on
CPU, and shows how to add a distinct sampler without changing existing jobs.
Use the Python environment from the [pinned trainer setup](INSTALL_WINDOWS.md).
The CPU exercise needs neither model weights nor a running Toolkit server.

## 1. Find the option in the job

Open **Training → Timestep Type → Linear**. The editor in
[SimpleJob.tsx](../ui/src/app/jobs/new/SimpleJob.tsx) saves `train.timestep_type`
as `linear`. Its `Content or Style` setting sets the sampling bias.
You can inspect the saved job JSON to see the configuration the worker receives.

For a Linear job without custom grid options, the
[timestep translator](../backend/skins/timestep_config.py), called by the job bridge, produces `TIMESTEP = "aitk_linear"` and
passes the selected bias through `TIMESTEP_KWARGS`. Linear with explicit grid
options can instead select `aitk_training_grid`; keep those branches separate.
This is a sampling choice, not a change to the weight applied to each loss.
The `WEIGHTINGS` registry handles loss weighting separately.

## 2. See what the sampler returns

[The registration](../backend/skins/timesteps.py) maps `aitk_linear` to
`BiasedUniformTimestep`. Its `sample(batch, generator, step)` returns one noise
level per sample. It draws from the supplied generator, applies the bias and
shift, and does not change model weights. The
[engine](../backend/engines/kohaku.py) imports the registry modules when it sets
up the local worker; no job input is treated as a Python module to load.

Save this example as `check_sampler.py` in a scratch directory. Run it with
the pinned trainer's Python, with this Toolkit checkout's `backend/` directory
on `PYTHONPATH`. The paths in the example are placeholders: the bridge check
below does not open them.

```python
import torch

from aitk_bridge import inspect_job
import skins.timesteps
from kohakumoss.diffusion.timestep import TIMESTEPS

process = {
    "model": {"arch": "moss_image:base", "name_or_path": "weights.safetensors"},
    "network": {"type": "lora", "linear": 8, "linear_alpha": 8},
    "training_folder": "scratch-output",
    "datasets": [{"folder_path": "scratch-images", "resolution": [256], "caption_ext": "txt"}],
    "train": {
        "steps": 5, "batch_size": 1, "gradient_accumulation": 1,
        "train_unet": True, "optimizer": "adamw", "dtype": "bf16",
        "lr": 0.0001, "noise_scheduler": "flowmatch",
        "timestep_type": "linear", "content_or_style": "balanced",
        "disable_sampling": True,
    },
    "save": {"save_every": 1, "max_step_saves_to_keep": 2, "save_format": "comfy"},
}
job = {"config": {"name": "sampler_example", "process": [process]}}
plan = inspect_job(job)
assert plan["ready"], plan["errors"]
draft = plan["draft"]
assert draft["TIMESTEP"] == "aitk_linear"
factory = TIMESTEPS.get(draft["TIMESTEP"])

def example(mode):
    sampler = factory(**(draft["TIMESTEP_KWARGS"] | {"content_or_style": mode}))
    g = torch.Generator(device="cpu").manual_seed(7)
    return sampler.sample(128, g, step=0)

balanced = example("balanced")
assert balanced.shape == (128,)
assert torch.isfinite(balanced).all()
assert (balanced >= 0.001).all() and (balanced <= 1).all()
assert torch.equal(balanced, example("balanced"))
assert example("style").mean() < balanced.mean() < example("content").mean()
print("Linear job translation, bounds, bias and seeded repeatability passed.")
```

The repeatability check is for the CPU sampler with the same seed, not a
promise of bit-for-bit GPU training. If the imports fail, check the selected
Python environment and `PYTHONPATH` before debugging the sampler.

## 3. Prototype a new sampler without changing the Toolkit

Append this to the scratch script. It limits the sampled noise levels to the
middle half of the range. This is only a demonstration of the sampler contract,
not a recommended training recipe. Registration here lasts only for the
script process; it does not add a new Toolkit option.

```python
class CenterBand:
    def sample(self, batch, generator, step):
        return 0.25 + 0.5 * torch.rand(batch, generator=generator)

TIMESTEPS.add("example_center_band", CenterBand)
sampler = TIMESTEPS.get("example_center_band")()
g = torch.Generator(device="cpu").manual_seed(7)
values = sampler.sample(128, g, step=0)
assert values.shape == (128,)
assert (values >= 0.25).all() and (values < 0.75).all()
assert torch.equal(values, sampler.sample(128, g.manual_seed(7), step=0))
print("Example sampler registration, bounds and seeded repeatability passed.")
```

## 4. Add the option in your own checkout

1. Add a Python class alongside the existing sampler with the same
   `sample(batch, generator, step)` contract. Start with a small, named
   variation: for example, bias toward middle noise levels instead of either
   endpoint. Give the new sampler a unique key in `TIMESTEPS`. Do not
   replace `aitk_linear` or reseed the generator inside `sample`.
2. In [the timestep translator](../backend/skins/timestep_config.py), add a new public
   `timestep_type` value, validate its parameters and combinations, and map it
   explicitly to your registry key and arguments. Do not allow it to fall
   through to the default Linear or grid path. Test an unknown key and an
   incompatible combination as well as the intended job.
3. Add the matching option under **Timestep Type** in
   [SimpleJob.tsx](../ui/src/app/jobs/new/SimpleJob.tsx). Limit it to the
   profiles you can verify, keep the old default, and test saving and reopening
   a job. An agent should be able to express the same job in JSON.
4. Run the CPU test with the new key and check its distribution or a reference
   calculation. Use [the isolated acceptance procedure](TESTING.md#private-gpu-validation-and-optional-replay)
   for a small GPU job once CPU checks pass. Stop at a checkpoint, resume,
   verify the intended sampler still runs, and check that changing the sampler
   cannot silently resume a checkpoint with a different training recipe. Check
   standalone behavior before testing combinations.

Use the [architecture guide](EXTENDING.md) to find the equivalent extension
points for losses, optimizers, data, and checkpoint controls.
