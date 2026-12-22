---
name: kohaku-matched-benchmark
description: "Set up a small matched comparison for Toolkit captioning, masks or training without touching the live queue or calling an untested result a win."
---

# Matched Benchmark

1. Define the one change and a baseline before preparing the run. Keep source split, seed, model, resolution, caption inputs, and sampling settings fixed where relevant. Record differences that cannot be matched.
2. Use an isolated run or draft and perform preflight; do not override an occupied GPU or modify the live job DB. Use fresh held-out examples and hold variants or near-duplicates of one frame together. Reused examples are regression checks.
3. For training, compare the same prompts, seeds, sampler, checkpoint step and render settings. For captioning, separate names, action/ownership, useful setting cues and unsupported claims. For masks, inspect alignment, omissions and neighbours; count skipped separately.
4. Deliver a side-by-side where the source or matched baseline is beside each candidate. Keep samples, run settings and logs, and report exactly what a smoke test does not establish. Do not start a longer run merely because a setup test passes.
