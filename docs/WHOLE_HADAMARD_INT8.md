# Whole Transformer Hadamard INT8 (experimental)

This is an opt-in **Full Model** method for local CUDA MOSS Base. It is neither
LoHa (a low-rank adapter) nor the selectable local Hadamard Matrix method
(which trains only selected matrices). Ordinary Full Model remains the default.

In a compatible Full Model job, enable **Whole Transformer Hadamard INT8**
under **Target**. Use local unquantized MOSS Base BF16 weights, cached text,
resident CUDA on one GPU, AdaFactor, a constant learning rate with no warmup,
and batch and accumulation of one. Leave weight decay, weight streaming,
unsupported auxiliary objectives and selective full-weight methods off. Reviewed
caption cuts with native Caption Priority are supported through the packed-only
path below. Standard native
Full Model settings and checks still apply. Start from your own local dataset
and choose the rate independently; enabling this method does not change the
learning rate, resolution, data, previews or preset of another feature.
Run **Check job settings** before queuing. This method needs the matching
KohakuMossTrainer revision with packed Hadamard support.

Each trainable two-dimensional transformer weight uses an immutable original
source matrix plus the element-wise product of a full-size delta and gate.
Delta starts at zero; gate starts at one. Other trainable tensors use the
ordinary Full Model optimizer. A block of 256 elements shares one FP32 scale
per factor, with signed INT8 codes. The gate is stored as an offset from one.
Each update decodes the factors, uses the native factored optimizer in FP32,
rounds and stores the factors again, and merges the decoded result into the
live BF16 model. INT8 is an internal storage choice, not the type of the final
ComfyUI model. Numerical results need not equal direct FFT or uncompressed
Hadamard.

Factor storage is bounded on the GPU and host. Overflow uses isolated scratch
on the chosen output drive, not a system temp directory. Keep sufficient
physical RAM and free disk for two atomic-rotation checkpoints, packed
scratch and the final export. Reported requirements are intentionally
conservative. An interrupted process may leave a .packed-hadamard-* scratch
folder; it is not a checkpoint.

A final merged BF16 export is for inference. To continue training, keep a
native checkpoint directory: that stores the original model identity,
compressed factors, FP32 moments, optimizer/scheduler and RNG. An ordinary
FFT checkpoint or the merged export cannot be used as the packed optimizer's
checkpoint; do not use a different base, rate or method on resume. CPU testing
compares the next updates bit for bit after a packed checkpoint round trip.
A three-update synthetic CUDA worker proof has exercised training, checkpoint pause,
restore and merged export. Separate GPU launches can differ numerically because
of kernel selection and execution order; do not interpret a successful resume as
a guarantee of bitwise equality between independently warmed runs. This remains
an experimental method; image quality and long-run timing depend on the recipe.

## Maintainer release check

Use the matching trainer checkout via KOHAKU_MOSS_HOME and use its src plus
Toolkit backend on PYTHONPATH. Run the packed optimizer tests and Toolkit's
backend/test_whole_hadamard.py (CPU-only). Make a small synthetic ordinary
Full Model job with two to four updates, no previews, and
network.whole_hadamard_int8 set to true; use a named local fixture drive and
never point the harness at a real run or personal dataset. After checking that
the target GPU is idle, use the exact same job and explicit NVIDIA GPU UUID:

~~~text
python -B backend/isolated_profile_acceptance.py fixture.json --scratch DEDICATED_SCRATCH --label packed-check --gpu-uuid GPU-UUID --native-preflight
python -B backend/isolated_profile_acceptance.py fixture.json --scratch DEDICATED_SCRATCH --label packed-continuous --gpu-uuid GPU-UUID
python -B backend/isolated_profile_acceptance.py fixture.json --scratch DEDICATED_SCRATCH --label packed-resumed --gpu-uuid GPU-UUID --pause-step 1
~~~

Require a successful uninterrupted path and a real saved, resumed path, full
matrix coverage, no skipped or nonfinite updates, matching next metrics and
final trainable tensors under the same deterministic settings (compare tensors,
not safetensors metadata), and a native merged BF16 export that loads.
Confirm ordinary FFT and the selective method still route as before.
Do not check fixture models, exports, checkpoints or dataset assets into Git.

## Reviewed five-caption cuts with packed Hadamard

Use a flat MOSS Base dataset with an unchanged full caption and a reviewed JSON
record for each image (`master`, `action_pose`, `scene`, `form_texture`, `mode`).
Select the reviewed caption cuts folder and native Caption Priority. A 2:1:2
full/condensed/tags schedule means 40% master, 20% action/scene (alternating),
and 40% form/mode (alternating). All active caption backward passes share the
same latent, noise, and pre-update model. Exactly one optimizer update occurs
after the final active caption. This is not random caption sampling.

Only this compatible packed full-model path selects native host gradient sums
in the parameter dtype (BF16 for BF16 matrices). This matches ordinary BF16
gradient accumulation; the packed optimizer's factor math remains FP32. The
ordinary native FP32 gradient-offload default is unchanged. The finite reviewed
text bank is encoded before allocating gradient buffers: master captions enter
the native cache, raw short-caption embeddings remain available in a bounded
per-process cache, preview prompts are prepared before release, and the frozen
text encoder is then released. Unexpected uncached auxiliary prompts fail
closed. Native latent caching remains online. No resolution schedule, dropout,
separate trigger, or trainable text encoder is implicitly enabled. Expect extra
compute for all active caption passes and substantial host memory / scratch.

For a worker smoke test, use the same synthetic fixture with reviewed cuts
and the explicit priority schedule. Run `test_packed_caption_accumulation.py`
against the pinned trainer, and `backend/test_packed_caption_prefill.py` before
the CUDA lifecycle test.

## Manual checkpoint review (local orchestration)

`backend/checkpoint_review.py` is an opt-in local-launcher context, not an
automatic deletion service. Use periodic native saves with `KEEP_LAST=0` and
`approval_guard(entry, settings, run_directory, review_marker)`. It writes a
review marker after a second complete checkpoint, pauses at that verified
boundary, and resumes only when the older checkpoint is removed externally.
After a bounded wait it raises `ReviewPause` so the caller can close cleanly
and resume later. Keep the latest complete checkpoint and verify the final
model export separately. Only the caller/user decides if an older checkpoint
may be deleted; it never deletes model data. Budget two native checkpoints,
factor scratch, the final model and headroom. This example is for agent/native
launchers; it does not change existing UI checkpoint-retention defaults.
Run `backend/test_checkpoint_review.py` for the no-deletion regression.
