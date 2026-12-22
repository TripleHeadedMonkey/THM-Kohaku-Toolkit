---
name: kohaku-ai-element-boost
description: "Prepare and review experimental Qwen-assisted face/person masks and attach the generated cache to a MOSS Base dataset."
---

# Ai Element Boost

1. Read [AI Element Boost](../../../docs/AI_ELEMENT_BOOST.md) for the exact local model requirements and config. Use a flat image folder with unique matched captions. Do not upload images or silently download models.
2. Run python backend/prepare_ai_element_boost.py --dataset DATA --output NEW_CACHE --models CONFIG --regions face|character|both (choose one literal region choice). Use a distinct output folder outside the dataset.
3. Inspect cache receipt and representative accepted/skipped masks. Check overlap and bleed into neighbours. Low confidence means the unmasked image can still train normally.
4. Set **Prepared AI Element Boost Cache Folder** on the dataset. Leave external masks, alpha, mask blur/invert and legacy Element Boost off for that dataset. The default weights are 1.0 inside and 0.75 outside; full original caption remains in use. Do not promise crop training or independent text conditioning.
5. Use **Check job settings**, preserve the cache unchanged for resume and rebuild when an original image or caption changes. Tests: backend/test_ai_element_boost.py.
