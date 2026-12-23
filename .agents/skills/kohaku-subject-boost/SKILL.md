---
name: kohaku-subject-boost
description: "Prepare named whole-subject boost using a reviewed full-subject mask. Do not use this for a face-only description or for suppressing an overrepresented subject."
---

# Subject Boost

Use [Subject Boost](../../../docs/SUBJECT_BOOST.md) for automatic whole-subject regions with the pinned trainer and configured local mask models. In a compatible MOSS Base job, enable **Automatically boost named subjects** and run **Check job settings**. This is separate from the manually prepared AI Element Boost cache.

1. Use the exact requested name and literal evidence from the caption; corroborate identity in the frame. Do not substitute name fragments or infer a franchise. Approve one whole-subject mask per identity and reject a neighbour or wrong-person mask.
2. Keep ordinary full-image/full-caption training. The extra regional objective uses the approved named identity caption/profile and its own strength; do not replace the scene caption or borrow a face-only description. Check the job settings for allowed metadata and compatible trainer modes.
3. Preview which images qualify, identity/mask pairings and which are skipped before training. Missing or uncertain identity is a skip, not a nearest match. For combined Balance, use separate reviewed caches and report overlap; the strengths do not cancel arithmetically.
4. Validate with the identity and mask tests and a matched render against no boost. If the local mask models aren't configured, report the missing dependency instead of mapping the request onto a different training option.


## Separate opt-in controls

[Signed Loss](../kohaku-signed-loss/SKILL.md) does not need a region mask.
[Name-only](../kohaku-name-only/SKILL.md) changes some whole-image captions rather
than weighting a region. Enable either only when requested; applying the tested
Subject Boost preset does not enable either feature.
