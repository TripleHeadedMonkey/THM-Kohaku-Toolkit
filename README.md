# THM Kohaku Toolkit: MOSS Base

An AI Toolkit-style local interface for training MOSS-Image with KohakuMossTrainer. The agreed MOSS Base release scope passed its verification checklist. Some setting combinations are deliberately gated. Orbit, Orbit VQ, and additional low-bit text-encoder work are deferred.

## MOSS Base full fine-tuning benchmark

In one matched RTX 3090 test, THM Kohaku Toolkit used **7.91 GiB less peak VRAM (37% less)** than [Ostris AI Toolkit](https://github.com/ostris/ai-toolkit/tree/012d09f), with about 1.9 GiB more peak system RAM above idle. Kohaku was faster per step after warm-up, but the short runs took about the same time including setup.

| Metric | THM Kohaku Toolkit | Ostris AI Toolkit |
| --- | ---: | ---: |
| Highest sampled whole-card VRAM | 13.55 GiB | 21.46 GiB |
| Peak PyTorch reserved VRAM | 12.90 GiB | 21.01 GiB |
| Warm step time | 3.37 s | ~4.0 s |
| Peak extra system RAM above idle | ~15.5 GiB | ~13.6 GiB |
| Six-step job time, including setup | 53.6 s | 53.1 s |

Both trainers completed six full fine-tuning updates on Windows with the same BF16 MOSS-Image Base transformer, frozen INT8 ConvRot text encoder, VAE, and two synthetic test images at 768 × 768. Both used batch size 1, gradient accumulation 1, fused Adafactor, a constant learning rate of `1e-4`, and gradient checkpointing. Latent and text caches, previews, and checkpoint saves were disabled.

Whole-card VRAM was sampled from launch to exit, so brief spikes may not appear in the readings. The trainers use different optimizer implementations and memory-management paths. This test compares the two tested configurations, not image quality or a universal minimum VRAM requirement.

## Windows setup

Run `Install-Toolkit.cmd` from a checkout. It installs the pinned [THM KohakuMossTrainer fork](https://github.com/TripleHeadedMonkey/KohakuMossTrainer) or reuses a compatible copy you select, then installs and builds the Toolkit. See [Windows setup and verification status](docs/INSTALL_WINDOWS.md). The original upstream repo is credited below, but it is not the installer target.

## Manual setup

Install the [THM fork](https://github.com/TripleHeadedMonkey/KohakuMossTrainer) at the pinned revision, following its platform instructions to create its Python environment. If that fork is already installed, reuse it. Set `KOHAKU_MOSS_HOME` to the absolute fork directory and, if needed, `KOHAKU_MOSS_PYTHON` to its Python executable. The trainer, model weights, and datasets are not bundled.

From the ui directory, run npm ci, npm run update_db, then npm run build. Start the web app with npx next start --hostname 127.0.0.1 --port 8675 and the worker in another terminal with node dist/cron/worker.js. The worker can launch real training. This application is intended for a trusted local machine, not a public server.

For automatic public Base model setup, choose **MOSS Base** with **INT8 ConvRot** for both transformer and text encoder and paste `https://huggingface.co/Comfy-Org/MOSS-Image` (or `Comfy-Org/MOSS-Image`) in **Name or Path**. Start reuses matching files in the configured models folder (`KOHAKU_COMFY_MODELS`), the Toolkit's default `models` folder when no other location is configured, or the pinned Hugging Face cache. If any required files are missing, the dialog lists them and their sizes. **Download missing files** explicitly approves that download; **Browse for existing files** selects files on the machine hosting the Toolkit, without uploading anything. Checking settings and opening the editor never download weights. Exact local paths still work. Other repositories and precision profiles do not gain automatic downloads through this shortcut; use compatible local files.

Use Check job settings before starting. Supported profiles include LoRA and full-model Base training, checkpoint resume, and Comfy-format exports. Verified options and deferred work are listed in RELEASE_CHECKLIST.md and POST_RELEASE_BACKLOG.md.

## Documentation

- [Verified features and limits](docs/CAPABILITIES.md)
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
