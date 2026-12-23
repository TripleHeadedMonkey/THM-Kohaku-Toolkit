---
name: kohaku-signed-loss
description: "Plan and run explicitly opted-in Signed Loss updates against generated frozen-base targets, with optional separate regional masking."
---

# Signed Loss

Use [Signed Loss](../../../docs/SIGNED_SUBJECT_BOOST.md) in **Training** or the local CLI. The preset uses -0.5 on 10% of updates; the frozen target sampler is independent of previews. Tell the user that target generation adds preparation time before the first training step.

- This feature does not require masks, reviewed names, Name-only, or Caption Priority. Set only the requested control. If Subject Boost or Name-only is separately selected, verify each feature and its overlap independently.
- Preserve the original image pass. The local worker must match each frozen target to the correct caption and update. A stale or damaged target is a blocker, not permission to substitute another image or train without the requested term.
- Resume the same job with its original schedule and verified inputs. A completed schedule cannot be extended by changing its step count.
