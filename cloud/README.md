# THM Kohaku Toolkit on a Runpod GPU Pod

A **single-user** interactive MOSS Base trainer. It runs the same Toolkit UI and the
same trainer fork revision as the Windows release. This is a Pod, not a
serverless inference endpoint. Only the private UI gateway is exposed.

**[Open the public THM template on Runpod](https://console.runpod.io/hub/template/n2jyvfv6dz?ref=89cf2uc8)** (THM referral link; [without referral tracking](https://console.runpod.io/hub/template/n2jyvfv6dz)). Configure your own pod secret and storage before deploying. Opening the template does not launch a pod.

## Build and publish the image

From the repository root, using an approved Docker builder with Linux amd64 support:

```sh
docker build --platform linux/amd64 -f cloud/Dockerfile -t thm-kohaku:runpod-candidate .
```

After tests, tag and publish to a registry owned by THM. Use the resulting **public
image digest**, not a floating tag, when registering the template. Do not embed
credentials or weights in the image. The Dockerfile pins the fork via
`trainer-lock.json` and installs CUDA 13.0 Torch wheels. Check the target's CUDA
driver floor before renting. Initial test recommendation: one compatible NVIDIA
GPU with 24 GB VRAM, ample host RAM, and a 256 px synthetic LoRA. Larger training
jobs can need more memory and persistent storage.

## Runpod template settings

| Setting | Value |
| --- | --- |
| Name | THM Kohaku Toolkit — MOSS Base |
| Container image | THM registry image by immutable digest, Linux amd64 |
| Docker/start command | Leave empty to use the image entrypoint |
| Exposed HTTP ports | `8080` only; keep 8675 internal, no public SSH or Jupyter |
| Container disk | 30 GB initial estimate; revisit after measuring image size |
| Persistent storage | Attach one dedicated network volume at `/workspace`; 80 GB is a starting estimate, not a minimum. One running Pod per volume. |
| Secret | Make a strong per-Pod password (24+ characters) and map it to `THM_UI_PASSWORD`; use an account secret reference, not a literal in a public template. |
| CUDA | Host driver must support CUDA 13.0. |

Connect through the [Runpod HTTPS proxy](https://docs.runpod.io/integrations/overview).
The gateway uses username `thm` and the password you supplied. Do not send this
password to THM or reuse it across Pods. Do not expose the gateway over plain HTTP
to other users. The UI assumes a trusted owner inside an isolated Pod; it is not
a shared, multi-tenant app. A custom proxy may require `THM_PUBLIC_ORIGIN` set to
its HTTPS origin.

## Fresh GitHub installs

For an image verified with the fresh installer, set `THM_TOOLKIT_UPDATE=fresh`
in the RunPod template. The setting applies only to a fresh **workspace**,
not every new container: a workspace with an existing database, SQLite
sidecar or checkpoints does not fetch the moving GitHub branch. With the
setting absent, new workspaces also use the image-bundled Toolkit.

On a fresh workspace, the installer resolves `TripleHeadedMonkey/THM-Kohaku-Toolkit`
main to one exact Git commit, installs that checkout and the trainer commit in
its `trainer-lock.json`, and prints both SHAs in the startup logs. Build and
CPU validation run as the service user, without Pod secrets. The install
requires GitHub and dependency access plus at least 12 GiB free on the
**container disk**. It can take substantially longer than booting the baked
image, especially when the trainer pin changes. Model weights are not downloaded
by the installer. No changes are made while a Pod is already running.

The two SHAs are recorded on the workspace only after the install builds. If
the initial fetch or build fails, startup stops without creating a queue; fix
the dependency or network issue and retry, or explicitly choose `baked` for
a fresh workspace. A restart reuses the selected release. A replacement
container with that volume rebuilds **those exact commits**, never latest
main. An existing pre-installer workspace without a record uses the image's
bundled Toolkit/trainer pair. Use the original image if its schema is
incompatible. Startup checks the SQLite schema read-only before parking
jobs; it never applies a migration or switches revisions on failure.

Only NVIDIA CUDA is configured by this RunPod image. Windows Intel XPU is
not a RunPod capability.

## Model weights, datasets, and outputs

Use a real Runpod **network volume**, not just a container directory called
`/workspace`. The image puts the SQLite queue, datasets, models, caches and
outputs under `/workspace/thm-kohaku`. Restarting parks interrupted jobs and
leaves their checkpoints in place; inspect the last checkpoint before choosing
Play. Never attach the same queue volume to two active Pods.

On the first run, upload or transfer your dataset into
`/workspace/thm-kohaku/datasets`. For **MOSS Base with INT8 ConvRot for both
transformer and text encoder**, paste
[the official public model page](https://huggingface.co/Comfy-Org/MOSS-Image)
(or `Comfy-Org/MOSS-Image`) into **Name or Path**.

Start reuses matching files in `/workspace/thm-kohaku/models` or the pinned
Hugging Face cache. If files are missing, the dialog shows each missing file
and the size before it queues a job. Select **Download missing files** to
approve only those downloads, or **Browse for existing files** to use
compatible files already on the Pod. That browser doesn't upload files from
your device. You can also enter existing Pod file paths manually. The download
uses the persistent models folder; a fresh full set takes 15.41 GB plus
working space. Other profiles keep their explicit local file setup.

If you prefer to stage the same pinned public files yourself, use the trainer
environment's `hf` command in a private Pod terminal:

```sh
/opt/kohaku/.venv/bin/hf download Comfy-Org/MOSS-Image \
  --revision 2929efe3cdd506c0a430bcfca70a9a8d805cc095 \
  diffusion_models/moss_image_base_int8_convrot.safetensors \
  text_encoders/qwen3.5_9b_int8_convrot.safetensors \
  vae/flux2-vae_small.safetensors \
  --local-dir /workspace/thm-kohaku/models
```

No model files are baked in, and gated auxiliary models aren't silently
downloaded. The template does not start training or automatically resume a job.
Use **Check job settings** before pressing Play.

## Acceptance before publishing the template

1. Build and pull the image by digest; measure pull size and cold start.
2. On an authorized test Pod, verify the actual external HTTPS URL refuses
   unauthenticated access to the page and data routes and permits the signed-in UI.
3. Upload synthetic data, create a 256 px Base LoRA, save a checkpoint, restart,
   verify the persisted queue and complete training from the checkpoint. Confirm
   export and optimizer history. Keep GPU cost and persistent storage cost separate.
4. Leave the test Pod, its network volume, and any access key alone until the
   operator expressly approves the relevant stop, deletion, or revocation. The public link is listed above. Verify its image and attribution after any future change.

See the [provider acceptance record](PROVIDER_ACCEPTANCE.md) for what has
actually been tested and what still blocks publication.

The example JSON is a field map, not a production API request. Set credentials in
the platform UI, and replace placeholders only after the image is verified.
See the [Runpod creator programme](https://docs.runpod.io/accounts-billing/referrals)
for template credits.
