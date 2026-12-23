---
name: kohaku-name-only
description: "Select scheduled whole-image updates with a reviewed standalone subject name, independently of masks and signed generated targets."
---

# Name-only

Use [Name-only](../../../docs/SIGNED_SUBJECT_BOOST.md) in **Training**. A matching `<stem>.name.txt` file must supply one reviewed `/@name/` tag. Do not infer a name from appearance or use broad descriptors as names. Apply the tested fraction only when requested; check that enough eligible updates exist.

- On a selected update, train the full image with only the name caption; ordinary updates retain their existing captions and settings. The selected update does not add a regional loss.
- This is not Subject Boost. It never requires masks, contrast, or frozen targets. If Signed Loss is also on, overlap is explicit and should be reported separately.
