# Kohaku Toolkit agent workflows

Use the repo skill for the feature the user asks for. Prefer supported local commands or the same controls as the UI; preserve defaults and use job validation before a launch. Read only the selected skill and any linked reference it needs. Tools that do not discover repo skills automatically can open the linked SKILL.md directly.

Do not confuse shipped features with pilots. A skill does not implement a missing control or authorize starting training, uploading datasets, or changing unrelated jobs.

## Interactive workflow guide

Use `python -B kohaku_workflows.py guide` for a text menu with numbered choices, plain-language trade-offs, and a way to go back. Agents can call `python -B kohaku_workflows.py --format json list`, then `--format json describe <workflow>` and `--format json recommend <workflow>` for Simple or `--format json plan <workflow> <choice>` for Advanced on the same script. Present the relevant choices rather than reading the whole catalogue aloud. The catalog gives relative costs; only estimate exact run times from measured timings. A selection is a read-only plan and never queues work. In **Simple**, use the balanced default for unspecified settings and carry out the requested workflow without a settings interview once execution is authorized. Do not override an explicit requirement; resolve required inputs locally and stop only for genuine blockers. In **Advanced**, explain consequences as you ask the relevant questions in the workflow card, including time, constraints and trade-offs. Follow the linked skill and normal validation; the agent can start an authorized job through the Toolkit and should verify its status.

| Workflow | Skill |
| --- | --- |
| Job Preflight | [kohaku-job-preflight](.agents/skills/kohaku-job-preflight/SKILL.md) |
| Caption Prep | [kohaku-caption-prep](.agents/skills/kohaku-caption-prep/SKILL.md) |
| Caption Five Views | [kohaku-caption-five-views](.agents/skills/kohaku-caption-five-views/SKILL.md) |
| Grouped Caption Views | [kohaku-grouped-caption-views](.agents/skills/kohaku-grouped-caption-views/SKILL.md) |
| Subject Boost | [kohaku-subject-boost](.agents/skills/kohaku-subject-boost/SKILL.md) |
| Signed Loss | [kohaku-signed-loss](.agents/skills/kohaku-signed-loss/SKILL.md) |
| Name-only | [kohaku-name-only](.agents/skills/kohaku-name-only/SKILL.md) |
| Face Boost | [kohaku-face-boost](.agents/skills/kohaku-face-boost/SKILL.md) |
| Ai Element Boost | [kohaku-ai-element-boost](.agents/skills/kohaku-ai-element-boost/SKILL.md) |
| Subject Balance | [kohaku-subject-balance](.agents/skills/kohaku-subject-balance/SKILL.md) |
| Positive Contrast | [kohaku-positive-contrast](.agents/skills/kohaku-positive-contrast/SKILL.md) |
| Checkpoint Resume | [kohaku-checkpoint-resume](.agents/skills/kohaku-checkpoint-resume/SKILL.md) |
| Training Attention | [kohaku-training-attention](.agents/skills/kohaku-training-attention/SKILL.md) |
| Matched Benchmark | [kohaku-matched-benchmark](.agents/skills/kohaku-matched-benchmark/SKILL.md) |

## Feature modularity

Keep each training feature independently usable whenever its algorithm allows it.
Each feature owns its settings, validation, and opt-in preset. Applying one preset
must not enable another feature or overwrite unrelated job settings. Presets may be
composed to reproduce a tested combination; validate combinations without inventing
dependencies. In particular, Signed Loss has no mask dependency. Subject Boost is
the separate optional owner of regional masks and named-subject weighting.
