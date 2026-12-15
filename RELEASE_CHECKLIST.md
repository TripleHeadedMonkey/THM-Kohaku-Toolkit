# MOSS Base release checklist

Scope: THM Kohaku Toolkit, MOSS-Image Base. This is the shipping checklist; the fixed Base parity matrix is a separate upstream comparison.

- [x] Verify Base LoRA and full-model training, checkpoint restart, and Comfy-format export in the supported profiles.
- [x] Verify the supported optimizer, loss, masking, preservation, compilation, and memory paths with representative tests as recorded in BASE_PARITY_CHECKLIST.md.
- [x] Verify INT8 offload and native UIntX representative paths; verify the form saves the 3-bit option and rejects unsupported combinations rather than silently changing formats.
- [x] Private browser: select and save 3-bit UIntX, Play, Stop at step 3, Play to step 8. Verified 3-bit recipe identity in both phases, all 504 optimizer histories, 756 finite export tensors matching the final checkpoint, and no change to the live queue.

Release acceptance: complete (100% of the agreed scope). Local project only; not publicly published. See POST_RELEASE_BACKLOG.md for deferred work.
