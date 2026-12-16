# Runpod acceptance

Use the same public immutable Linux amd64 image and pinned trainer where possible. A passing GitHub build verifies container startup, access control, and a local mounted directory. It does not verify a provider's proxy, GPU, storage semantics, or billing.

| Provider | Storage to verify before training | Browser access and launch status |
| --- | --- | --- |
| Runpod | Explicitly select a dedicated network volume in its Secure Cloud datacenter. Record its identity. The volume size and `/workspace` in the template alone do not select a network volume; a local Pod disk can also appear there and pass a restart test. | Use the provider HTTPS proxy, verify signed-in access and denied anonymous access from outside the Pod. |

## Runpod live acceptance (2026-12-16)

- On one Secure Cloud NVIDIA L4, a local-volume ownership fix let the app start without replacing the Pod. A real external browser signed in, uploaded synthetic data, saved a job, and queued training.
- MOSS Base LoRA trained to step 2, resumed that checkpoint, and finished step 3. All 504 AdamW histories advanced. The final ComfyUI LoRA and checkpoint export had 756 identical, finite tensors.
- First-time tuning was much slower than steady-state training: step 2 took 2.4 seconds after first-run preparation. The test used manually staged public model files on container disk, not a dedicated network volume.
- The updated image passed free startup and packaged artifact checks; the private template was updated without another GPU rental. A fresh paid deployment of this updated image and network-volume portability were not tested.

## Before any chargeable test

- Confirm price, storage cost, intended account, and authorization. Use synthetic data and public or already-authorized weights only. Where practical, stage public starter weights before GPU rental; verify available disk space against model and checkpoint sizes.
- Check the host driver meets the CUDA version used in the exact digest, verify the GPU is available to PyTorch, and verify the app's database and output directories are on the selected mount.
- Generate a unique per-instance password using provider secrets. No passwords, dataset contents, or credentials in the image, template, launch link, or receipts.
- Train a short synthetic LoRA, stop at a checkpoint, and finish after restart. Check the restored queue, optimizer history, export and filesystem lock. Copy the test export and compact evidence out before destroying the test instance. For Runpod portability, stop the original Pod and reattach the same network volume to a second Pod; do not infer portability from restarting the first.
- Verify retained storage costs separately and only stop or dispose of a chargeable test instance under explicit operator authorization. Do not promise a public one-click launch until it works from a new user's perspective.

## Attribution

- Runpod Pod template creator rewards are compute credits; the cash affiliate program is separate.

Storage reference: [Runpod storage](https://docs.runpod.io/pods/storage/types).
