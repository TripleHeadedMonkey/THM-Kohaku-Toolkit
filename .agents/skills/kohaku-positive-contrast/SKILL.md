---
name: kohaku-positive-contrast
description: "Preview or apply an opt-in positive contrast schedule to a supported MOSS Base job. Use for fixed strength keyframes, not optimizer or guidance scheduling."
---

# Positive Contrast

1. Go to Training, Additional Kohaku options, **Positive contrast schedule**. Confirm ordinary native Base, not Edit/SFT or model compilation, with the compatible pinned trainer.
2. Preserve the scalar configuration when the schedule is off. For opt-in supply 1–64 [checkpoint step, strength] pairs, starting at 0, strictly increasing whole-number steps, finite strengths from 0 through 10. Use checkpoint steps, not epochs unless converted for this run.
3. Preview the schedule against total training steps, then run **Check job settings**. If the native capability is missing or the objective combination is rejected, report it; do not silently flatten the schedule.
4. Compare with a matched scalar or off run. See [bridge](../../../backend/skins/contrast_schedule.py), backend/test_contrast_schedule_bridge.py and ui/tests/contrastSchedule.test.mjs.
