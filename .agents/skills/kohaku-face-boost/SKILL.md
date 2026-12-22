---
name: kohaku-face-boost
description: "Plan or review face-region boost using a description of the face, not the person's name. Use separately from named whole-subject boost."
---

# Face Boost

1. The target is the face region. Use a grounded description of the particular visible face, not the person's name as the face-conditioning text. Review masks for every included face; do not claim the face workflow selects a named identity like Subject Boost.
2. Preview ownership, coverage and spillover, particularly with overlap or multiple faces. Skip failed or uncertain regions and retain the original full image and scene caption.
3. Main supports face-only mask preparation in the AI Element Boost cache path, but that cache trains against the original full caption and merges accepted masks into a shared weight map. It is not a per-face-description training pass. Use kohaku-ai-element-boost if mask-only weighting meets the request. If the user needs separate face-description conditioning, report that it requires a separate implementation; do not invent a shipped switch or silently substitute the mask cache.
4. Validate each accepted region and its face description separately before any export or launch.
