# THM Kohaku Toolkit: MOSS Base

An AI Toolkit-style local interface for training MOSS-Image with KohakuMossTrainer. The agreed MOSS Base release scope passed its verification checklist. Some setting combinations are deliberately gated. Orbit, Orbit VQ, and additional low-bit text-encoder work are deferred.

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

**Cloud deployment:** the [Runpod setup guide](https://github.com/TripleHeadedMonkey/THM-Kohaku-Toolkit/blob/cloud/runpod-preview/cloud/README.md) covers the current private template. The [Vast.ai integration](https://github.com/TripleHeadedMonkey/THM-Kohaku-Toolkit/blob/cloud/runpod-preview/cloud/vast/TEMPLATE_DRAFT.md) is a draft and has no public launch link. The Runpod referral above is a signup link, not a template link.
