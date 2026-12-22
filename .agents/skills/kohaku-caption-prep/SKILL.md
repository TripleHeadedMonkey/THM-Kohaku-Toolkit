---
name: kohaku-caption-prep
description: "Preview condensed and tag variants from one verified Prompt Poker caption in the local Toolkit. Does not caption new images or launch training."
---

# Caption Prep

1. Get one verified structured Prompt Poker caption as labelled text or JSON with a Prompt field. Keep the source intact. If no verified caption exists, distinguish drafting from extraction.
2. Open **Caption prep** and click **Preview variants**. Alternatively POST a JSON object with only the caption string to the local /api/kohaku/caption-variants route. The backend uses the pinned trainer parser in subject_first_v1 mode, not a hosted model.
3. Check that condensed text preserves subject order and ownership of actions and props, and tags do not introduce claims. If details are missing or ambiguous, flag them rather than asking a model to invent replacements.
4. Report the preview only unless writing sidecars is separately requested. Main returns Condensed and Tags; it does not contain the five Dragon Half variants. For the corresponding pilot use kohaku-caption-five-views.
5. For changes, run backend/test_caption_prep.py with the project's Python test setup. See [preview code](../../../backend/caption_prep.py) and [route](../../../ui/src/app/api/kohaku/caption-variants/route.ts).
