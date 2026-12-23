# Tests from a clean checkout

## Standard-library suite

With Python 3.12, run from the repository root:

```text
python -B backend/run_public_cpu_tests.py
```

This runs the standard-library checks for configuration, job state, checkpoint metadata, asset selection, previews, and the worker launch adapter. There are no package dependencies, GPUs, model weights, datasets, or active queues required.

On Windows, the starter-model path tests require permission to create a directory symlink in the scratch folder. The test suite does not change Windows permissions.

## Pinned runtime CPU suite

With the Python executable from the [pinned THM trainer fork](INSTALL_WINDOWS.md), run the same command with `--runtime`. It also includes modules that exercise the real trainer packages, including stock INT8 translation, offloading, resume compatibility, dataset and caption fixtures, and the isolated harness. No real models are downloaded or loaded. The runner uses temporary files and keeps Hugging Face offline and CUDA hidden.

## Private GPU validation and optional replay

The published suite does not replace the GPU training recorded in [Verified scope and limits](CAPABILITIES.md). To replay a tiny GPU acceptance job, supply a compatible local model and a prepared synthetic job JSON to `backend/isolated_profile_acceptance.py`. The fixture dataset and output must be isolated under its scratch directory. Start with `--dry-run`; a real test explicitly chooses `--gpu-uuid` and may include `--pause-step`. The production queue and private checkpoints are not included.
