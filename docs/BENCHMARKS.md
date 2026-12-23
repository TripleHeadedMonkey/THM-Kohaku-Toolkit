# MOSS full fine-tuning benchmarks

These are measurements from specific Windows RTX 3090 configurations, not minimum hardware requirements or comparisons of image quality. See [capabilities and limits](CAPABILITIES.md) for supported workflows.

## 512px low-VRAM full fine-tuning

In **Target**, select **Full Model (BF16 Adafactor)**, then **Apply 512px Low-VRAM settings**. The regular Full Model settings are unchanged. Choose local, unquantized MOSS BF16 weights. For Base Edit, use one dataset with two fixed reference folders and the default reference handling.

The preset offloads trainable transformer blocks and their AdaFactor statistics to system RAM. It uses one GPU, batch and accumulation one, and no training previews. This trades system RAM and step time for GPU headroom. Allow about 23 GiB free on the output drive for checkpoint rotation and export. The preset does not impose a GPU allocator cap.

A paused job saves model weights, optimizer state, and training random state. Use the same preset when resuming. The 512px benchmark below uses an RTX 3090; it does not establish compatibility with physical 8 GB cards, Windows driver shared-memory behavior, or long-run training quality.
On Windows with an RTX 3090, both 512px presets passed the Toolkit job lifecycle: pause and save at step 3, resume in a fresh process, complete step 6, and open the exported safetensors file. Whole-card peak VRAM during these uncapped lifecycle runs was **7.90 GiB for Base** and **8.06 GiB for Base Edit** (two references). Each run retained about **9.19 GiB** of checkpoint files including optimizer and RNG state, plus a **9.47 GiB** export. Those are retained sizes, not peak scratch usage.

The lifecycle check used trainer commit `6e26d7a`. The speed benchmarks below are separate from the pause/resume and export tests.
## Performance comparisons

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
