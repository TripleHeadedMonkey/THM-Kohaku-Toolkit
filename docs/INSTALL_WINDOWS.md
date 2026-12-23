# Windows setup

1. Clone this Toolkit repository, or extract its source archive into a folder you can write to on a drive with room to grow.
2. Run `Install-Toolkit.cmd`. Press Enter to install the pinned [THM trainer fork](https://github.com/TripleHeadedMonkey/KohakuMossTrainer) into this Toolkit's isolated dependencies folder, or select a compatible existing checkout of that fork. Stock upstream is not accepted. Setup will not modify an external trainer checkout. It installs missing Git/Node/Python through Windows Package Manager where available, uses the fork's dependency setup, builds the Toolkit, and initializes its local queue.
3. Reuse an existing ComfyUI models folder, choose the optional official public Base starter download, or set model paths in the UI later. The download checks disk space before using the requested folder. Access-gated weights and optional feature models are separate.
4. The launcher prints the local URL. Use `Launch-Toolkit.cmd` for later runs. Keep the console open while using the Toolkit. The server binds to this computer only.

A compatible GPU driver and system prerequisites can still require an administrator or a restart. The installer does not silently change drivers, execution policy for the machine, system-wide settings, or gated model access. Windows policy may require a trusted Git checkout or approval for downloaded scripts. Use your organization's software policy where it applies.

PowerShell options: `-TrainerHome <path>`, `-ModelsHome <path>`, `-DownloadBaseModels`, `-CheckOnly`, `-NoLaunch`, and `-Port <number>`. The read-only check verifies the trainer's repository, revision ancestry and runtime hooks; it does not install packages. See `trainer-lock.json` for the exact supported fresh-install revision.

## Public MOSS Base starter

Select **MOSS Base**, choose **INT8 ConvRot** for the transformer and text encoder, and enter `Comfy-Org/MOSS-Image` in **Name or Path**. Start checks the configured models folder (`KOHAKU_COMFY_MODELS`), the default `models` folder when no other location is configured, and the pinned Hugging Face cache.

If files are missing, the dialog lists them and their sizes. Choose **Download missing files** to approve the download, or **Browse for existing files** to select local files without uploading them. Opening the editor or checking settings never downloads weights. For other models or precision profiles, provide compatible local files.

## Manual setup

Install the [THM trainer fork](https://github.com/TripleHeadedMonkey/KohakuMossTrainer) at the revision in [trainer-lock.json](../trainer-lock.json). Follow the fork’s setup instructions for its Python environment. Set `KOHAKU_MOSS_HOME` to the absolute trainer directory and, if necessary, `KOHAKU_MOSS_PYTHON` to its Python executable.

From `ui/`, run:

```sh
npm ci
npm run update_db
npm run build
npx next start --hostname 127.0.0.1 --port 8675
```

In a second terminal, run `node dist/cron/worker.js` from `ui/` to start the training worker. The Toolkit does not bundle trainer dependencies, model weights or datasets.

## What has been tested

A clean Windows checkout with the pinned fork installed and built successfully. The compatibility check rejected an unpatched upstream checkout. A 6-bit UIntX Base LoRA run saved a checkpoint, resumed and exported a Comfy-format adapter matching the final checkpoint. The checks reused local weights; downloading models and installing system prerequisites on a blank Windows machine have not been fully verified.
