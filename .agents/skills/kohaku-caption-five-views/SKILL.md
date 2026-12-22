---
name: kohaku-caption-five-views
description: "Use the optional five-variant Caption Prep pilot to derive Names, Title, Anime, Action, and Studio from a verified full caption."
---

# Caption Five Views

**Pilot only.** Check that the local five-view preview or pilot pp_variants.py and its metadata are available. Main only exposes Condensed and Tags. Do not invent an endpoint or offer a nonexistent menu.

1. Keep one full Prompt Poker source per frame. Capture a reviewed viewer-left-to-right roster, exact name tags, frame-specific modifiers, actor/action/target, and one useful setting cue. Verify title, medium and studio details separately in dataset metadata.
2. Derive each variant directly from the full record. Omit Names if no identity is verified. Title adds the franchise; Anime adds the medium; Action keeps the main visual beat; Studio keeps the Action line and adds verified production cues. Leave missing facts missing.
3. If using a local model for extraction, give it that source, the ordered roster and one slot per character. Require source phrases and explicit action ownership. Render names in roster order; move whole character clauses, not individual names. Do not impose order if positions are unclear, assign a target an invented action, or turn an ambiguous pose into a claim.
4. Preview for missing actions, duplicates, unsupported claims, and lost modifiers. Preserve left-to-right first mentions in Action and Studio without swapping roles. Export only to a new folder; keep variants of the same frame together in any train/test split. Previously reviewed fixtures are regressions, not fresh accuracy evidence.
