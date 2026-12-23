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


## Signed local recipe

If the user explicitly requests the signed recipe, see [the signed Subject Boost CLI](../../../docs/SIGNED_SUBJECT_BOOST.md). Generate the ordered plan with the linked local planner, then use the same validation whether a local model or a desktop agent helps prepare the captions. Do not promise graphical queue support or claim better mask quality than a measured acceptance run. Preparation or approval of a plan alone does not authorize sending images to a hosted model.
