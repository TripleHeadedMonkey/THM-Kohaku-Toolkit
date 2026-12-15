# MOSS Base release: verified scope

These are representative validations using synthetic data, a separate queue and one RTX 3090. They do not certify every combination. The job's preflight is the authority for what can run; use **Check job settings** before launch.

| Area | Verified and important limits |
| --- | --- |
| Browser and resume | Save/open, Play, Stop at a checkpoint, and Play to continue. The final browser run selected scalar UIntX 3-bit, saved at step 3, finished at 8, preserved 504 AdamW histories and exported 756 finite LoRA tensors matching the final checkpoint export. |
| Full model | BF16 Adafactor Base at representative 256, 768 and 1024 px profiles; tested optimizer continuity retained 432 histories. Selected Base previews and checkpoint learning-rate changes are supported. Do not extrapolate to arbitrary optimizers, previews, or Edit settings. |
| Adapters and export | Selected LoRA, LoHa and LoKr profiles; Comfy-format exports. Full-model export was reloaded locally. Stock AI Toolkit optimizer-history transfer is out of scope. |
| Optimizers | Representative Adam-family, Prodigy (including 0.035), Adafactor, AdamConvRot storage widths 2–8, and supported Automagic modes. Tested custom packing threshold and coupled decay; fused Experimental Automagic crossed its adaptation boundary after resume. Stock non-fused Automagic4 is not a fused-mode claim. |
| Loss and weighting | Clean-latent MSE, MAE and pseudo-Huber; prediction standard deviation; Fourier magnitude; legacy perceptual V3, V4, V6, V7, V8 and V9. Compatible V5 retains stock V4 behavior while the separately labelled intended V5 uses its recovery calculation. The full bell, half bell and measured Weighted preset are scoped to the unshifted 1,000-step grid. Perceptual options require the matching official weights, some gated by the provider. |
| Data, captions and masks | Representative folder, manifest, batching, caching and caption variants. Horizontal/vertical caption transformations and the opt-in backward-lettering annotation don't change reference images or preview prompts. Mask tests include sidecar, embedded alpha and inverted/blurred file masks; differential preservation is measured separately from the masked training loss. |
| Precision and placement | BF16, weight-only FP8/INT8, selected ConvRot and prepared W4A8, fractional INT8 offload, scalar UIntX 2–7 (pack and layer tests across widths, end-to-end runs at 3 and 6). UIntX quantizes a frozen transformer, not the full-weight fine-tune, and its guarded recipe is not equivalent to prepared W4A8 or stock recovery-adapter formats. |
| Cache and compilation | Caption caching alone does not unload encoders. Separate encoder release is gated to tested profiles. Block compilation is separate from opt-in whole-model compilation, whose checked configuration used resident weights and no activation recomputation. |

Existing supported Base Edit profiles remain in the interface. Expanding them, adding SFT, Orbit, Orbit VQ, and additional low-bit text encoder modes is not part of this release.
