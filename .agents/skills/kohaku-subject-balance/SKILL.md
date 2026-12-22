---
name: kohaku-subject-balance
description: "Review selective downweighting of overrepresented subjects in shared shots, with optional separate Subject Boost. Use for the local Balance pilot."
---

# Subject Balance

**Pilot only.** No released Toolkit switch is implied. Require the isolated Balance runner and its tests.

1. Count reviewed names per unique image and use approved subject masks. An unknown subject is not evidence of a rarer named subject. Solo shots, unresolved masks and protected/overlapping pixels stay at normal weight.
2. Existing defaults require at least three appearances and a co-subject occurring no more than half as often; approved target pixels get 0.8 weight. Preview selection through the pilot's subject_balance.py --config CONFIG --manifest MANIFEST --check. Do not use --train unless launching the isolated test was authorized.
3. Show eligible/affected images and inspect shared masks. For the combination, a separate approved Subject Boost cache supplies the extra named regional pass; Balance changes the ordinary scene pass only. Do not equate them or assume additive cancellation.
4. Use the pilot's CPU checks for selection and combined behavior. Do not present them as proof of trained visual quality.
