# MOSS Base release checklist

Contributor reference for validating supported MOSS-Image Base profiles. See [capabilities and limits](docs/CAPABILITIES.md) for user-facing guidance.

- [x] Verify Base LoRA and full-model training, checkpoint restart, and Comfy-format export in the supported profiles.
- [x] Verify the supported optimizer, loss, masking, preservation, compilation, and memory paths with representative tests as summarized in [Verified scope and limits](docs/CAPABILITIES.md).
- [x] Verify INT8 offload and native UIntX representative paths; verify the form saves the 3-bit option and rejects unsupported combinations rather than silently changing formats.
- [x] Browser test: select and save 3-bit UIntX, Play, Stop at step 3, Play to step 8. Verified 3-bit recipe identity in both phases, all 504 optimizer histories, 756 finite export tensors matching the final checkpoint, using an isolated queue.

- [x] Verify standalone Signed Loss and Name-only training, plus pause and resume of a combined job through the queue.

See [Windows setup](docs/INSTALL_WINDOWS.md), [testing](docs/TESTING.md), and the [roadmap](POST_RELEASE_BACKLOG.md).
