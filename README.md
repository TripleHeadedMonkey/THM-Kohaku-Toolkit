# THM Kohaku Toolkit: MOSS Base

An AI Toolkit-style local interface for training MOSS-Image with KohakuMossTrainer. The agreed MOSS Base release scope passed its verification checklist. Some setting combinations are deliberately gated. Orbit, Orbit VQ, and additional low-bit text-encoder work are deferred.

### 512px low-VRAM full fine-tuning

In **Target**, select **Full Model (BF16 Adafactor)**, then **Apply 512px Low-VRAM settings**. The regular Full Model settings are unchanged. Choose local, unquantized MOSS BF16 weights. For Base Edit, use one dataset with two fixed reference folders and the default reference handling.

The preset offloads trainable transformer blocks and their AdaFactor statistics to system RAM. It uses one GPU, batch and accumulation one, and no training previews. This trades system RAM and step time for GPU headroom. Allow about 23 GiB free on the output drive for checkpoint rotation and export. The preset does not impose a GPU allocator cap.

A paused job saves model weights, optimizer state, and training random state. Use the same preset when resuming. The 512px benchmark below uses an RTX 3090; it does not establish compatibility with physical 8 GB cards, Windows driver shared-memory behavior, or long-run training quality.
On Windows with an RTX 3090, both 512px presets passed the Toolkit job lifecycle: pause and save at step 3, resume in a fresh process, complete step 6, and open the exported safetensors file. Whole-card peak VRAM during these uncapped lifecycle runs was **7.90 GiB for Base** and **8.06 GiB for Base Edit** (two references). Each run retained about **9.19 GiB** of checkpoint files including optimizer and RNG state, plus a **9.47 GiB** export. Those are retained sizes, not peak scratch usage.

This lifecycle check used the Toolkit source for this release with trainer commit `6e26d7a`. The speed benchmarks below are separate from the pause/resume and export tests.
## MOSS full fine-tuning benchmarks

On a Windows RTX 3090, THM Kohaku Toolkit peaked at **13.55 GiB** for the matched 768px Base run, compared with **21.46 GiB** for [Ostris AI Toolkit](https://github.com/ostris/ai-toolkit/tree/012d09f). An experimental Kohaku block-swapping profile completed 512px Base full fine-tuning at **7.74 GiB** with an allocator cap used only for validation.

### 768 × 768 trainer comparison

| Workload | Trainer | Transformer offload | Sampled peak VRAM | Warm step | Completed updates |
| --- | --- | --- | ---: | ---: | ---: |
| Base | THM Kohaku Toolkit | Off | 13.55 GiB | 3.37 s | 6/6 |
| Base | THM Kohaku Toolkit | Prototype: two-block swap | 8.08 GiB | 6.45 s | 6/6 |
| Base | Ostris AI Toolkit | Off | 21.46 GiB | ~4.0 s | 6/6 |
| Base | Ostris AI Toolkit | 50% of layers | 17.38 GiB | ~18–19 s | 6/6 |
| Base Edit | THM Kohaku Toolkit | Off | 15.94 GiB | 14.68 s | 6/6 |
| Base Edit | THM Kohaku Toolkit | Prototype: two-block swap | 8.52 GiB | 23.66 s | 6/6 |
| Base Edit | Ostris AI Toolkit | Off | 23.66 GiB before OOM | — | 0/6 |
| Base Edit | Ostris AI Toolkit | 50% of layers | 21.01 GiB | ~21 s | 6/6 |

### Experimental Kohaku transformer offloading

Kohaku's prototype swaps trainable transformer blocks between host RAM and the GPU, keeping two weight slots on the GPU. This is a different offloading mechanism from Ostris's layer-percentage setting.

| Workload | Resolution | PyTorch allocator cap | Sampled peak VRAM | Warm step |
| --- | --- | ---: | ---: | ---: |
| Base | 768 × 768 | None | 8.08 GiB | 6.45 s |
| Base | 768 × 768 | 7.5 GiB | 8.07 GiB | 7.57 s |
| Base | 512 × 512 | None | 7.85 GiB | 5.62 s |
| Base | 512 × 512 | 7.5 GiB | 7.74 GiB | 5.76 s |
| Base Edit | 512 × 512 | None | 8.20 GiB | 10.49 s |
| Base Edit | 512 × 512 | 7.5 GiB | 7.98 GiB | 10.86 s |

At the same 512 × 512 Edit resolution, regular Kohaku without transformer offload peaked at **14.58 GiB / 7.93 s per warm step**. The uncapped offload prototype used **8.20 GiB / 10.49 s**, with the same two references per target.

The uncapped 768 × 768 Edit offload run used one in-flight activation buffer and disabled pinned host memory to stay within system RAM. It peaked at about 31 GiB of additional system RAM. The regular and offloaded Edit runs used the same target resolution and two reference images per target.

All experimental runs in this table completed six updates, with an audit of all 252 streamed tensors. The 512px Base runs used about 29 GiB of additional system RAM above idle; the 512px Edit run used about 32 GiB. This block-swapping profile is a prototype, not a released preset. The cap was applied only to test runs, not to the profile. These are RTX 3090 measurements, **not verification on a physical 8 GB GPU**.

For each comparison, the trainers used the same BF16 MOSS-Image Base transformer, frozen INT8 text encoder, VAE, and synthetic inputs, with two references per target in Edit mode. Runs used batch size and gradient accumulation of one, fused Adafactor, a constant learning rate of `1e-4`, and no latent/text caches, previews, or checkpoint saves. Optimizer implementations and memory placement differ by trainer. VRAM figures are sampled whole-card peaks from launch to exit and may miss brief spikes. These tests measure memory and step time, not training quality or checkpoint resume.

## Windows setup

Run `Install-Toolkit.cmd` from a checkout. It installs the pinned [THM KohakuMossTrainer fork](https://github.com/TripleHeadedMonkey/KohakuMossTrainer) or reuses a compatible copy you select, then installs and builds the Toolkit. See [Windows setup and verification status](docs/INSTALL_WINDOWS.md). The original upstream repo is credited below, but it is not the installer target.

## Manual setup

Install the [THM fork](https://github.com/TripleHeadedMonkey/KohakuMossTrainer) at the pinned revision, following its platform instructions to create its Python environment. If that fork is already installed, reuse it. Set `KOHAKU_MOSS_HOME` to the absolute fork directory and, if needed, `KOHAKU_MOSS_PYTHON` to its Python executable. The trainer, model weights, and datasets are not bundled.

From the ui directory, run npm ci, npm run update_db, then npm run build. Start the web app with npx next start --hostname 127.0.0.1 --port 8675 and the worker in another terminal with node dist/cron/worker.js. The worker can launch real training. This application is intended for a trusted local machine, not a public server.

For automatic public Base model setup, choose **MOSS Base** with **INT8 ConvRot** for both transformer and text encoder and paste `https://huggingface.co/Comfy-Org/MOSS-Image` (or `Comfy-Org/MOSS-Image`) in **Name or Path**. Start reuses matching files in the configured models folder (`KOHAKU_COMFY_MODELS`), the Toolkit's default `models` folder when no other location is configured, or the pinned Hugging Face cache. If any required files are missing, the dialog lists them and their sizes. **Download missing files** explicitly approves that download; **Browse for existing files** selects files on the machine hosting the Toolkit, without uploading anything. Checking settings and opening the editor never download weights. Exact local paths still work. Other repositories and precision profiles do not gain automatic downloads through this shortcut; use compatible local files.

Use Check job settings before starting. Supported profiles include LoRA and full-model Base training, checkpoint resume, and Comfy-format exports. Verified options and deferred work are listed in RELEASE_CHECKLIST.md and POST_RELEASE_BACKLOG.md.

## Recommended workflow: agent-assisted control

For multi-step workflows, we recommend a local model or desktop assistant with access to this Toolkit checkout. Describe the result you want, such as "prepare these captions" or "preview Subject Boost for this dataset." The [repo skills and index](AGENTS.md) explain when to use each feature, which inputs it needs, what it changes, and how to verify it.

Try `python -B kohaku_workflows.py guide` for the local text menu. **Simple** recommends a balanced default and skips routine settings questions. **Advanced** walks through the settings and explains the time and quality trade-offs. The menu itself makes no changes. When you've asked the agent to carry out the plan, it checks prerequisites, previews consequential changes where supported, validates with the normal Toolkit controls, and verifies the result after starting the requested work.

Manual controls and local execution are first-class. Agent control uses the same settings and validation rather than replacing the UI. No specific model or hosted service is required for the shipped local workflows.

Desktop ChatGPT or another authorized agent can guide the workflow, explain trade-offs and run the same local commands a person would. Local models remain the default for unattended processing and a fallback without an agent. Judge release readiness by whether the workflow is repeatable, rejects bad inputs and verifies the result; report local model quality separately. An agent may help prepare reviewed captions or regions, but those inputs must pass the same checks. Nothing in this workflow automatically sends datasets to a hosted service.

[Subject Boost](.agents/skills/kohaku-subject-boost/SKILL.md) uses a name for the whole subject. [Face Boost](.agents/skills/kohaku-face-boost/SKILL.md) uses a description for the face region only. The [Subject Boost setup](docs/SUBJECT_BOOST.md) explains the local models and supported job profiles. [Signed Loss and Name-only](docs/SIGNED_SUBJECT_BOOST.md) are separate opt-in training controls with scoped presets. Their CLI also supports explicit plans and verified checkpoints. Face-description training is still a separate pilot.

## Documentation

- [Verified features and limits](docs/CAPABILITIES.md)
- [Experimental AI Element Boost masks](docs/AI_ELEMENT_BOOST.md)
- [Architecture and extension guide](docs/EXTENDING.md)
- [Release checklist](RELEASE_CHECKLIST.md) and [post-release backlog](POST_RELEASE_BACKLOG.md)

## Tests and licensing

- [Run the public Python tests](docs/TESTING.md).
- The Toolkit’s original code uses [KohakuMoss License 1.0](LICENSE). [Licensing scope and third-party notices](LICENSING.md).

## Credits and support

- Triple Headed Monkey: integration and toolkit. [Support THM Labs](https://whop.com/thm-labs/).
- [KohakuBlueLeaf](https://github.com/KohakuBlueleaf): KohakuMossTrainer and LyCORIS.
- [Ostris](https://github.com/ostris/ai-toolkit): original AI Toolkit UI and design inspiration. Its MIT license is retained in AI_TOOLKIT_LICENSE.txt.

Vendored components retain their license notices and upstream source references under `backend/skins/vendor_*/`.

## Cloud deployment

[Sign up for Runpod via THM](https://runpod.io?ref=89cf2uc8). This is a referral link: THM may receive a reward if you sign up and make qualifying purchases. The referral is optional and separate from deploying the template.

**Cloud deployment:** the [Runpod setup guide](https://github.com/TripleHeadedMonkey/THM-Kohaku-Toolkit/blob/cloud/runpod-preview/cloud/README.md) covers the [public THM Runpod template](https://console.runpod.io/hub/template/n2jyvfv6dz?ref=89cf2uc8). The template link includes THM’s referral code. [Open without referral tracking](https://console.runpod.io/hub/template/n2jyvfv6dz).


### Intel Arc on Windows

The Windows installer offers Intel XPU alongside NVIDIA CUDA. Use a separate runtime and job queue for each accelerator. See [Intel XPU setup and verification scope](docs/INTEL_XPU.md) for the tested MOSS Base LoRA workflow and limitations.
