# Intel XPU on Windows: MOSS Base and experimental Base Edit

Use a **separate PyTorch XPU environment** on mixed NVIDIA/Intel systems. The Toolkit must not replace CUDA PyTorch or treat an NVIDIA device index as an Intel device index.

## Verified hardware

Intel Arc A380 (6 GB), Windows, Intel driver 32.0.101.8626, Python 3.12.9, PyTorch 2.14.1+xpu. The selected device was xpu:0. A BF16 matrix forward/backward test passed. The isolated Toolkit worker trained a 128 px MOSS Base rank-4 LoRA with a two-block resident ring, CPU-prepared offline captions and AdamW. It saved at step 1, restarted in a fresh worker, ran step 2, and exported a finite ComfyUI adapter. Both exports contained 756 compatible tensors, with 504 changed after resume. This was not a warmed throughput benchmark or a bitwise resume test.

These initial Base LoRA tests do not qualify other training modes, CUDA-only attention policies, additional Intel GPUs, or the NVIDIA telemetry panel. Separate Base Full Model and Base Edit evidence follows. The browser creation, start, training and export path was also verified in the isolated copy: the GPU picker identified the Arc A380, the queue ran a synthetic 128 px Base rank-4 LoRA on xpu:0 with kernel tuning off, and the final ComfyUI adapter matched the checkpoint export at the tensor level. The same browser-created job was then resumed through the Toolkit queue from step 1 to step 2 on XPU. The final adapter matched the step-two checkpoint export at the tensor level, and 504 tensors changed from step 1. This is functional resume, not a determinism claim.

## Select an existing XPU interpreter

Prepare a separate environment using the pinned trainer’s Windows installation guide; do not rerun its automatic NVIDIA-first installer to choose Arc on a mixed-GPU PC. Choose Intel XPU at Toolkit setup, or explicitly provide the already prepared interpreter:

    .\Setup-Toolkit.ps1 -Accelerator xpu -TrainerHome "<pinned fork>" -TrainerPython "<XPU venv>\Scripts\python.exe"

Add `-CheckOnly` for the read-only compatibility check, which verifies both the Intel backend and that the Python package comes from the selected trainer checkout. Existing CUDA installs keep their original default.


## Install or launch either accelerator

Double-click Install-Toolkit.cmd and choose NVIDIA CUDA, Intel XPU, or Both. CUDA remains the default. Intel uses a separate Python environment, job database and output folder. Both can reuse the same read-only model files. When both profiles are present, Launch-Toolkit.cmd asks which one to open; pass -Accelerator cuda or -Accelerator xpu to select directly.

A clean Intel-only install and launch passed on the Windows A380; the CUDA and Intel launch profiles then ran independently from one checkout using separate PyTorch environments and job queues. The CUDA side used an existing interpreter, not a second cold installation. The managed install requires a supported Intel driver, package access and at least 12 GiB free for runtime setup. AMD is not included.
## Matched RTX 3090 and Arc A380 timing

Both runs completed nine optimizer steps without skips on the same Windows PC, run sequentially using the same Toolkit and pinned trainer. This is a 128 px synthetic MOSS Base rank-4 LoRA workload: BF16 transformer compute, two resident blocks, batch one, AdamW at 0.0001, CPU INT8 text encoding, previews off, and kernel tuning off. Both runs used Preset attention and recorded one wall-clock metric per optimizer update. This measures the Toolkit and device stack, not isolated GPU kernel time. The device-specific PyTorch runtimes and kernels can differ. The benchmark measures the low-memory recipe on both cards, not each card's individually fastest settings.

| GPU | PyTorch | Step 1 | Step 2 | Warm median, steps 3–9 |
| --- | --- | ---: | ---: | ---: |
| Intel Arc A380 (6 GB), XPU | 2.14.1+xpu | 183.95 s | 32.29 s | 8.24 s |
| NVIDIA GeForce RTX 3090 (24 GB), CUDA | 2.14.1+cu130 | 57.03 s | 15.82 s | 1.57 s |

The 3090 delivered about 5.26 times the warm step throughput in this test. The first two updates include cold costs such as caption encoding and compilation; they are not included in the warm median. Validation on physical Arc A380 hardware covers clean installation, GPU selection, Base LoRA training, checkpoint resume, and ComfyUI adapter export. It does not establish performance at other resolutions or on other Intel cards. Intel XPU also offers a separate experimental MOSS Base Full Model mode.

## Experimental full fine-tuning on Arc A380

A standalone trainer smoke test completed six full-weight optimizer updates at 128 × 128 on a physical 6 GB Intel Arc A380, with Intel driver `32.0.101.9261` and PyTorch `2.14.1+xpu`. It trained the MOSS Base diffusion transformer, not the frozen text encoder. The test used synthetic data, batch one, BF16, streamed AdaFactor with blocking optimizer transfers, two resident swap blocks, activation and gradient offload, plain PyTorch kernels instead of Triton, and Math attention. No weights, checkpoints, or previews were saved.

All six losses and gradient norms were finite with no skipped updates. The optimizer audit verified that all 252 streamed tensor step counters advanced on every update. The first update took **83.90 seconds**; the median for steps 3–6 was **68.97 seconds per update**. One Windows process-memory sample during training showed **4.81 GiB dedicated** and **16.01 GiB shared GPU memory**. Those are a snapshot, not peaks. This required system-memory offloading and is not a claim that the full model fits entirely in 6 GB of VRAM.

The same recipe with the default optimized kernel selection reported non-finite values on this driver. That does not identify the failing operation or invalidate the previously verified LoRA path. This result is an experimental smoke test, not a claim of convergence, practical throughput, high-resolution support, or checkpoint/resume support.

### Use the experimental Full Model option

Launch the Intel XPU Toolkit profile. For a new MOSS Base job, select **Full Model (Intel XPU, experimental)** under **Target Type**. Select a visible Intel XPU device and local MOSS Base BF16 transformer, text encoder and VAE files. The worker prepares caption embeddings on the CPU before loading the transformer, uses plain PyTorch kernels and streams weights through system RAM. CUDA-only attention modes are unavailable.

The Toolkit worker also completed all six updates on the same A380 using the same native smoke recipe, with an optimizer audit of 252 streamed tensors and no weight files or previews. Warm median for Toolkit steps 3–6 was **93.97 seconds per update** in that run; the standalone benchmark above is a separate measurement. An earlier Toolkit test with different job defaults failed in a native GPU operation, so treat settings outside the smoke preset as experimental.

Select **Use the verified 128px six-step smoke test** for the bounded reference check. Use one small dataset; the run does not write model weights, previews or checkpoints, and cannot be resumed. With the checkbox off, the experimental Full Model mode keeps compatible job controls editable, including resolution, steps, learning rate, PyTorch Math or Auto, previews, and saving. The default full-model disk check applies when saving weights. These broader options, other Intel devices, and Edit full fine-tuning are not qualified by the A380 smoke test; they may fail or need more system RAM and disk space. Intel LoRA remains the default.

## Experimental reference-conditioned MOSS Base Edit LoRA

On an Intel XPU launch profile, select **MOSS Image Base Edit**, then **Intel XPU Edit LoRA (experimental)**. Select the local BF16 Base transformer, the 9B INT8 ConvRot Qwen text encoder and the Flux.2 VAE. Set one target directory and two ordered control directories, with a matching reference in both directories for every target. This opt-in profile caches image-conditioned text on the CPU, frees the frozen encoders before training, and uses eager PyTorch kernels and a two-block resident ring with system-memory offloading. The standard CUDA and Intel profiles do not change.

The tested recipe is BF16 rank-4 LoRA (alpha 4), one target per batch, one gradient accumulation, and unfused AdamW at 0.0001. Training previews are disabled in this profile. Higher resolutions, additional Intel GPUs, SFT Edit weights, Edit full fine-tuning, and reference-conditioned previews are not qualified by this check. Runtime and driver compatibility may differ across Intel GPUs.

A separate Toolkit queue test on the same A380 completed step 1 and exported a ComfyUI adapter. A fresh queue worker resumed from that checkpoint, reused both references, completed step 2 and exported again. All 504 AdamW parameter step counters advanced from 1 to 2. The final ComfyUI-format adapter matched the step-two checkpoint export, and 504 tensors changed from step one. This verifies functional resume and export, not bitwise determinism or a ComfyUI inference session.

### Matched Base vs two-reference Edit timing on Intel

Both seven-update trainer runs used the same synthetic target and caption, the same local BF16 MOSS Base weights, rank, optimizer, 128 px target area, seed, eager kernels, batch size and offload profile. Edit additionally conditioned on two reference images. The physical device was an **Intel Arc A380 (6 GB)** on Windows build 19045, driver **32.0.101.9261**, PyTorch **2.14.1+xpu**. No previews or exports were timed. Both runs had seven finite updates and no skips. These figures are wall-clock optimizer-step timings, not isolated kernels or a claim about larger workloads.

| Single A380, one target at 128 px | First update | Warm median, steps 3-7 | Highest post-step device memory sample |
| --- | ---: | ---: | ---: |
| Base LoRA, no references | 17.51 s | 9.03 s | 4.84 GiB |
| Base Edit LoRA, two references | 20.56 s | 12.59 s | 4.88 GiB |

The two-reference run took **39% longer per warm update** in this recipe. The trainer encoded three images per Edit update versus one for Base. Cold caption preparation was outside the measured steps: about 47 seconds for the Base caption and about 31 seconds in the Edit prefill window for one image-conditioned caption. Those startup figures were not a controlled comparison. The memory figures are post-step samples, not peaks; both runs also use host RAM. This matched eager run is separate from the earlier A380-versus-3090 Base benchmark.

## Report Intel Arc results

Open a [GitHub issue](https://github.com/TripleHeadedMonkey/THM-Kohaku-Toolkit/issues/new) for a compatibility report or feature request. Include the exact GPU, driver version, Windows version, PyTorch XPU version, Toolkit revision, training mode and resolution, and a short log excerpt. Say whether the job started, completed an optimizer update, or failed during resume or export. Remove private paths, dataset names, and credentials from excerpts; do not attach weights or training images.
