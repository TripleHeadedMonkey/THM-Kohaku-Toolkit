# Training attention for MOSS Full Model

In the Full Model job editor, **Training attention** controls training of the diffusion model, not text encoding or preview generation.

| Option | Behaviour |
| --- | --- |
| Preset default | Keeps the existing regular routing and the low-VRAM preset's tiled reference attention. Existing jobs are unchanged. |
| PyTorch Auto | Uses PyTorch's automatic attention dispatch. |
| PyTorch Math (tiled reference) | Uses reference math in bounded query tiles. |
| PyTorch Efficient / cuDNN | Locks the selected CUDA backend. An unsupported locked backend fails instead of silently falling back. |
| PyTorch Efficient, strict determinism | Locks Efficient attention and enables PyTorch's strict deterministic algorithms during the update. Unsupported operations can fail. |

A paused Full Model job can resume with a different choice only if **Allow a different attention backend when resuming** is checked. The checkpoint's model, optimizer, and random state are still restored. The selected policy is recorded in the new checkpoint, and a switch is logged. This does not reset training or switch a running job mid-step. Other resume checks still apply.

Locking a backend can help controlled comparisons but is not a guarantee of bitwise results. Speed, peak memory, supported shapes, and repeatability depend on the device, software build, and workload. Efficient and cuDNN require compatible CUDA; this control does not establish Intel XPU support. Benchmark supported options on your own hardware.
