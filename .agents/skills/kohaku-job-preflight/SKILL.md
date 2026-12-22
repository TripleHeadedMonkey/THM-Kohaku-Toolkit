---
name: kohaku-job-preflight
description: "Check and prepare a local MOSS Base job before queueing it; use when asked to set up training or explain a validation failure."
---

# Job Preflight

1. Inspect the current job/model type and installed trainer revision. Use the Toolkit job form and existing settings; do not mutate the live database or bypass its validator.
2. Check source paths, caption pairing, model/trainer compatibility, selected GPU, and space for caches, previews, and checkpoint rotation. Keep defaults unless the requested change requires otherwise. Prefer a separate draft for a comparison.
3. Run **Check job settings** and report the translated profile or the actual rejection. Use the matching feature skill for opt-ins. Confirm the job ID and selected GPU if the user requested a launch; otherwise leave it as a draft.
4. For regression work use an isolated fixture as described in [capabilities](../../../docs/CAPABILITIES.md); a tiny fixture only proves the exercised path.
