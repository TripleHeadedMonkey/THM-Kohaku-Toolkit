---
name: kohaku-subject-boost
description: "Prepare named whole-subject boost using a reviewed full-subject mask. Do not use this for a face-only description or for suppressing an overrepresented subject."
---

# Subject Boost

**Pilot only.** Existing local Character Boost is the named Subject Boost prototype, not the production AI Element Boost cache option. Verify the pilot checkout, reviewed cache and compatible trainer exist. Main does not expose a named Subject Boost switch.

1. Use the exact requested name and literal evidence from the caption; corroborate identity in the frame. Do not substitute name fragments or infer a franchise. Approve one whole-subject mask per identity and reject a neighbour or wrong-person mask.
2. Keep ordinary full-image/full-caption training. The extra regional objective uses the approved named identity caption/profile and its own strength; do not replace the scene caption or borrow a face-only description. Check the pilot's current config for allowed metadata and compatible trainer modes.
3. Preview which images qualify, identity/mask pairings and which are skipped before training. Missing or uncertain identity is a skip, not a nearest match. For combined Balance, use separate reviewed caches and report overlap; the strengths do not cancel arithmetically.
4. Validate with the pilot identity/mask tests and a matched render against no boost. If the pilot isn't installed, report that boundary instead of mapping the request onto a different training option.
