---
name: kohaku-grouped-caption-views
description: "Configure MOSS Base grouped caption views in the supported Toolkit profile. Use for three resolution/caption views, not the separate same-resolution Automagic3 pilot."
---

# Grouped Caption Views

1. Confirm ordinary Base training with one target resolution across structured folder captions. Do not stack this with other resolution or caption modes; use the bridge validator for exact compatibility.
2. Set three distinct increasing resolutions, multiples of 16, with the highest equal to the target. Choose Original, Condensed, or Tags per view. The default maps Tags low, Condensed middle and Original high; changing it is a separate choice from changing image resolution.
3. Preview the same original caption in Caption Prep, confirm it parses, then run **Check job settings**. Do not silently substitute same-resolution 40/20/40 or apply weights from an unrelated pilot.
4. Record the three resolutions and their captions in any comparison. See [UI config](../../../ui/src/app/jobs/new/groupedCaptionConfig.ts) and [bridge checks](../../../backend/skins/kohaku_features.py).
