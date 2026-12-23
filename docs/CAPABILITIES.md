# Toolkit capabilities and limits

Use **Check job settings** to validate a particular job. The examples below are representative tests, not a guarantee for every combination or GPU. See [benchmarks](BENCHMARKS.md) for measured memory and performance.

| Area | Verified and important limits |
| --- | --- |
| Browser and resume | Save/open, Play, Stop at a checkpoint, and Play to continue. The final browser run selected scalar UIntX 3-bit, saved at step 3, finished at 8, preserved 504 AdamW histories and exported 756 finite LoRA tensors matching the final checkpoint export. |
| Full model | BF16 Adafactor Base at representative 256, 768 and 1024 px profiles; tested optimizer continuity retained 432 histories. Selected Base previews and checkpoint learning-rate changes are supported. Do not extrapolate to arbitrary optimizers, previews, or Edit settings. |
| Adapters and export | Selected LoRA, LoHa and LoKr profiles; Comfy-format exports. Full-model export was reloaded locally. Stock AI Toolkit optimizer-history transfer is out of scope. |
| Optimizers | Representative Adam-family, Prodigy (including 0.035), Adafactor, AdamConvRot storage widths 2–8, and supported Automagic modes. Tested custom packing threshold and coupled decay; fused Experimental Automagic crossed its adaptation boundary after resume. Stock non-fused Automagic4 is not a fused-mode claim. |
| Loss and weighting | Clean-latent MSE, MAE and pseudo-Huber; prediction standard deviation; Fourier magnitude; legacy perceptual V3, V4, V6, V7, V8 and V9. Compatible V5 retains stock V4 behavior while the separately labelled intended V5 uses its recovery calculation. The full bell, half bell and measured Weighted preset are scoped to the unshifted 1,000-step grid. Perceptual options require the matching official weights, some gated by the provider. |
| Scheduled updates and named regions | [Signed Loss and Name-only](SIGNED_SUBJECT_BOOST.md) can run independently or together. Signed Loss does not require masks; Name-only does not require generated targets. [Subject Boost](SUBJECT_BOOST.md) optionally prepares reviewed whole-subject masks. A combined LoHa job completed and resumed through the normal queue on one RTX 3090. |
| Data, captions and masks | Representative folder, manifest, batching, caching and caption variants. Horizontal/vertical caption transformations and the opt-in backward-lettering annotation don't change reference images or preview prompts. Mask tests include sidecar, embedded alpha and inverted/blurred file masks; differential preservation is measured separately from the masked training loss. |
| Caption and resolution schedules | Existing controls are under **Datasets → Additional Kohaku options**. On the pinned public trainer, an isolated non-fused AdamW Base LoRA ran 128 px with full captions to step 2, restored the checkpoint, then ran 256 px with 50% condensed and 50% tag loss to step 4. All 504 optimizer histories advanced, and all 756 finite export tensors matched the final checkpoint. This does not verify fused training, multi-view batches, or image-quality gains. |
| Fixed positive contrast keyframes | Under **Training → Additional Kohaku options**, enable positive conditioning contrast and click **Add contrast schedule**. Enter steps and strengths, for example step 0 at 1.5 and step 50 at 1.0. The strength changes linearly between rows and stays at the last strength. Select **Use fixed strength instead** to return to scalar contrast. Advanced configs still accept `POSITIVE_CONTRAST_SCHEDULE` as `[[0,1.5],[50,1.0]]`. An isolated Windows RTX 3090 run used a synthetic 128 px square, BF16 Base LoRA with AdamW/MSE, batch and accumulation one, zero workers, weight-only INT8 streaming and ConvRot text encoding. Preview strengths at 0/2/4 were 1.5/1.25/1.0; the first resumed update used 1.25. All 504 optimizer histories advanced to step 4, and 756 finite tensors matched the checkpoint export. The same keyframes and blend are required on resume. This does not verify Edit, fused or auxiliary objective combinations, or image quality. [Native guide](https://github.com/TripleHeadedMonkey/KohakuMossTrainer/blob/d1f2057ef9ca29609713080f31e31821328d2c45/docs/guides/fixed-contrast-schedule.md). |
| Precision and placement | BF16, weight-only FP8/INT8, selected ConvRot and prepared W4A8, fractional INT8 offload, scalar UIntX 2–7 (pack and layer tests across widths, end-to-end runs at 3 and 6). UIntX quantizes a frozen transformer, not the full-weight fine-tune, and its guarded recipe is not equivalent to prepared W4A8 or stock recovery-adapter formats. |
| Cache and compilation | Caption caching alone does not unload encoders. Separate encoder release is gated to tested profiles. Block compilation is separate from opt-in whole-model compilation, whose checked configuration used resident weights and no activation recomputation. |

Selected Base Edit profiles are available. For additional Edit, SFT or quantization options, see the [roadmap](../POST_RELEASE_BACKLOG.md).

**Caption prep:** Open Datasets > Caption prep to paste one structured Prompt Poker caption (labelled text or JSON). Preview, copy, or download condensed captions and hybrid tags without changing the original. The grouped training setting uses this same parser; its short tag vocabulary is intentionally limited. No model or training job is used by the preview.

### Multi-resolution captions (opt in)

In **Datasets → Additional Kohaku options**, turn on **Multi-resolution captions**.
The high resolution follows the job target; enter two distinct smaller sizes.
Assign Original, Condensed, or Tags to each one independently. Each update uses
three views of one source image, preserving the crop, with equal loss per view.
This is sequential accumulation, not a packed batch of three. No dataset files are rewritten.

The first verified profile is single-GPU MOSS Base LoRA, BF16 MSE, non-fused AdamW.
Grouped mode uses batch one, accumulation three, square crops, zero workers and no
caption dropout or text/latent caches. Other auxiliary objectives and scheduling
features are not covered by the first profile. For a caption-only change after a
checkpoint, keep the resolution sizes fixed and enable **Allow an intentional
caption reassignment on resume**. The checkpoint records the change. Unrelated
settings are still guarded. Off by default; existing jobs keep their behaviour.

Verified on one RTX 3090 with synthetic 64/96/128-pixel views: save, resume with all
three captions reassigned, preserved and advanced optimizer state, and final LoRA
matching the checkpoint export. Separately verified setting persistence in the
browser, the 1024 high-slot policy and CPU validation of the real job bridge.
This is functional verification, not a real-data training-quality benchmark.

See [Training attention](TRAINING_ATTENTION.md) for backend selection and checkpoint resume controls in Full Model jobs.
