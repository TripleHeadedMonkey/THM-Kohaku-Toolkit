# Windows setup

1. Clone this Toolkit repository, or extract its source archive into a folder you can write to on a drive with room to grow.
2. Run `Install-Toolkit.cmd`. Press Enter to install the pinned [THM trainer fork](https://github.com/TripleHeadedMonkey/KohakuMossTrainer) into this Toolkit's isolated dependencies folder, or select a compatible existing checkout of that fork. Stock upstream is not accepted. Setup will not modify an external trainer checkout. It installs missing Git/Node/Python through Windows Package Manager where available, uses the fork's dependency setup, builds the Toolkit, and initializes its local queue.
3. Reuse an existing ComfyUI models folder, choose the optional official public Base starter download, or set model paths in the UI later. The download checks disk space before using the requested folder. Access-gated weights and optional feature models are separate.
4. The launcher prints the local URL. Use `Launch-Toolkit.cmd` for later runs. Keep the console open while using the Toolkit. The server binds to this computer only.

A compatible GPU driver and system prerequisites can still require an administrator or a restart. The installer does not silently change drivers, execution policy for the machine, system-wide settings, or gated model access. Windows policy may require a trusted Git checkout or approval for downloaded scripts. Use your organization's software policy where it applies.

PowerShell options: `-TrainerHome <path>`, `-ModelsHome <path>`, `-DownloadBaseModels`, `-CheckOnly`, `-NoLaunch`, and `-Port <number>`. The read-only check verifies the trainer's repository, revision ancestry and runtime hooks; it does not install packages. See `trainer-lock.json` for the exact supported fresh-install revision.

## Validation

On Windows, the pinned fork was freshly cloned and installed in a private folder. The compatibility probe passed for the fork and rejected an unpatched upstream checkout. A clean Toolkit checkout installed Node dependencies, initialized its own database, passed the separate TypeScript check and production build, and started with an empty local queue. A private 6-bit UIntX Base LoRA GPU run using that fresh Windows dependency environment saved at step 1, resumed through step 2, preserved 504 optimizer histories, and exported 756 finite tensors matching the final checkpoint export. The live queue was untouched. The model download path and automatic OS prerequisite installation have not been tested from a blank Windows machine; model weights were reused during verification.

After installation, you can also paste the official Comfy-Org MOSS-Image model page into a Base job with both INT8 ConvRot modes enabled. Start first looks for local assets, then offers to download only the missing files or browse the configured model folder. This prompt does not upload files. The Windows installer uses the same pinned public model catalog.
