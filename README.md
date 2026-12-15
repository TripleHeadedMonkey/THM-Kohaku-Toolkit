# THM Kohaku Toolkit: MOSS Base

An AI Toolkit-style local interface for training MOSS-Image with KohakuMossTrainer. The agreed MOSS Base release scope passed its verification checklist. Some setting combinations are deliberately gated. Orbit, Orbit VQ, and additional low-bit text-encoder work are deferred.

## Installation status

This is a source release. The documented training workflows were verified with a configured KohakuMossTrainer checkout. A fresh upstream-only install and an automatic Windows installer have not been verified yet. Use a compatible existing trainer installation; the Toolkit does not download or overwrite the trainer automatically.

## Quick start

Install the native KohakuMossTrainer and its Python environment first. Set KOHAKU_MOSS_HOME to the absolute trainer directory and, if needed, KOHAKU_MOSS_PYTHON to the absolute Python executable. The trainer, model weights, and datasets are not included.

From the ui directory, run npm ci, npm run update_db, then npm run build. Start the web app with npx next start --hostname 127.0.0.1 --port 8675 and the worker in another terminal with node dist/cron/worker.js. The worker can launch real training. This application is intended for a trusted local machine, not a public server.

Use Check job settings before starting. Supported profiles include LoRA and full-model Base training, checkpoint resume, and Comfy-format exports. Verified options and deferred work are listed in RELEASE_CHECKLIST.md and POST_RELEASE_BACKLOG.md.

## Documentation

- [Verified features and limits](docs/CAPABILITIES.md)
- [Architecture and extension guide](docs/EXTENDING.md)
- [Release checklist](RELEASE_CHECKLIST.md) and [post-release backlog](POST_RELEASE_BACKLOG.md)

## Credits and support

- Triple Headed Monkey: integration and toolkit. [Support THM Labs](https://whop.com/thm-labs/).
- [KohakuBlueLeaf](https://github.com/KohakuBlueleaf): KohakuMossTrainer and LyCORIS.
- [Ostris](https://github.com/ostris/ai-toolkit): original AI Toolkit UI and design inspiration. Its MIT license is retained in AI_TOOLKIT_LICENSE.txt.

Vendored components retain their license notices and upstream source references under `backend/skins/vendor_*/`.
