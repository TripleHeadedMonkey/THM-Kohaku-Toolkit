# THM Kohaku Toolkit

**Built by hands-on trainers and AI agents, for both.** THM Kohaku Toolkit is a local training interface for MOSS-Image, powered by KohakuMossTrainer. Build a job by hand, ask an agent to help with the tricky parts, or switch between the two. Both use the same controls, validation and queue. No agent or hosted service is required.

The Toolkit runs MOSS-Image today. The methods it explores, such as caption weighting, regional loss, and conditioning schedules, are model-agnostic ideas for image diffusion training. The settings are not. What a model learned during pretraining can affect how quickly and strongly it responds, so timing, strength, and training duration need tuning for each model. MOSS-Image is the testbed, not a claim of support for other models.

## What makes it different

- **Agents and trainers use the same tools.** The interactive guide offers a quick recommendation or walks through the trade-offs. Repo skills document the real controls and checks, so an agent can help without creating a separate workflow or locking you out of manual settings.
- **Train the part you mean to change.** Subject Boost applies extra loss to a reviewed whole-subject region. Name-only focuses selected updates on a subject’s name. Signed Loss uses frozen-model targets without requiring masks. Use these separately or together; each preset changes only its own settings.
- **Control how a run evolves.** Use different caption views, change resolution or conditioning contrast over time, and resume compatible checkpoints. Export supported jobs in Comfy format.
- **Choose the right memory trade-off.** Train supported LoRA, LoHa, LoKr and full-model profiles with options for weight streaming, low-VRAM fine-tuning and selected precision modes. The [benchmarks](docs/BENCHMARKS.md) show what these choices cost in VRAM and step time.

New ideas are developed into usable previews, not just listed on a roadmap. A preview should have a runnable starting point, documented inputs and checks, and clear limits. If a local model cannot handle part of the preparation reliably, an agent can help prepare or review those inputs and use the same training workflow. See the [roadmap](POST_RELEASE_BACKLOG.md) for areas under exploration and the [capability guide](docs/CAPABILITIES.md) for current support.

## Get started

1. **Install the Toolkit.** On Windows, run `Install-Toolkit.cmd` from the checkout. It installs the pinned [THM KohakuMossTrainer fork](https://github.com/TripleHeadedMonkey/KohakuMossTrainer) or reuses a compatible copy. Use `Launch-Toolkit.cmd` on later runs. See [Windows setup](docs/INSTALL_WINDOWS.md) or [manual setup](docs/INSTALL_WINDOWS.md#manual-setup).
2. **Choose a model and dataset.** Select **MOSS Base** and point the job at your weights and captioned dataset. The [public starter](docs/INSTALL_WINDOWS.md#public-moss-base-starter) can reuse an existing model folder or offer to download missing files.
3. **Check the job and train.** Choose an adapter or full-model profile, enable the features you want, then use **Check job settings** before starting. Support for individual controls does not mean every combination works.

For Intel Arc, see [Intel XPU setup and supported profiles](docs/INTEL_XPU.md). The web app and worker are designed for a trusted machine, not a public server.

## Use it with an agent

Run `python -B kohaku_workflows.py guide` or point an agent at the [repo skills](AGENTS.md). **Simple** recommends a balanced option. **Advanced** explains the settings and trade-offs as you go. The guide is read-only. When asked to run a job, an agent uses the same checks and local queue as a person does. The workflow does not automatically upload datasets.

## Why I built this

My interest in these training ideas goes back to SDXL. I’ve been a fan of LyCORIS and KohakuBlueLeaf’s training code since then. When I heard he was working on modular training scripts people could build on, I wanted to see what people could do with them. I wasn’t focused on training for a while, but MOSS-Image brought me back. To me, it’s the best image model we’ve had in a long time, and Kohaku’s MOSS trainer gave me something worth building on.

Back in the SDXL days, I didn’t have coding agents to help turn a training idea into a tool I could use. Now I can bring an idea from hands-on training, build a first version with an agent, then run it and see what actually works.

I wanted a place to try ideas without starting over every time: change how a caption is used, apply a loss to one part of an image, or adjust conditioning as training progresses. That’s why the controls are modular. I can run a job by hand, work through it with an agent, or hand off the parts that need more help. The aim is to get each promising idea far enough along that someone else can try it, see what works, and build on it.

*Triple Headed Monkey*

## Documentation

| I want to… | Read |
| --- | --- |
| Find a supported model or training profile | [Capabilities and limits](docs/CAPABILITIES.md) |
| Work with reviewed regions | [Subject Boost](docs/SUBJECT_BOOST.md) · [AI Element Boost](docs/AI_ELEMENT_BOOST.md) |
| Use Signed Loss or Name-only | [Scheduled updates](docs/SIGNED_SUBJECT_BOOST.md) |
| Set up previews or change attention backends | [Checkpoint previews](docs/CHECKPOINT_PREVIEWS.md) · [Training attention](docs/TRAINING_ATTENTION.md) |
| Compare performance or run tests | [Benchmarks](docs/BENCHMARKS.md) · [Testing](docs/TESTING.md) |
| Extend the Toolkit | [Architecture and extension guide](docs/EXTENDING.md) · [Release checklist](RELEASE_CHECKLIST.md) |
| [Local training component extensions](docs/CUSTOM_COMPONENTS.md) | Adapt algorithms for optimization, schedules, timesteps, weighting, loss, captions, dataset sources, planning, masks, conditioning, training-step losses, adapter architectures and selective full-weight methods. |

Face-description training and Subject Balance are separate experiments. See the [skills index](AGENTS.md) for their status.

## Cloud deployment

[Sign up for Runpod via THM](https://runpod.io?ref=89cf2uc8). This is a referral link: THM may receive a reward if you sign up and make qualifying purchases. The referral is optional and separate from deploying the template.

**Cloud deployment:** the [Runpod setup guide](https://github.com/TripleHeadedMonkey/THM-Kohaku-Toolkit/blob/cloud/runpod-preview/cloud/README.md) covers the [public THM Runpod template](https://console.runpod.io/hub/template/n2jyvfv6dz?ref=89cf2uc8). The template link includes THM’s referral code. [Open without referral tracking](https://console.runpod.io/hub/template/n2jyvfv6dz).

## License

The Toolkit’s original code uses [KohakuMoss License 1.0](LICENSE). See [licensing scope and third-party notices](LICENSING.md).

[Whole Transformer Hadamard INT8](docs/WHOLE_HADAMARD_INT8.md) is an experimental, opt-in Full Model method with compressed factor storage and native BF16 export.

## Credits and support

- Triple Headed Monkey: integration and toolkit. [Support THM Labs](https://whop.com/thm-labs/).
- [KohakuBlueLeaf](https://github.com/KohakuBlueleaf): KohakuMossTrainer and LyCORIS.
- [Ostris](https://github.com/ostris/ai-toolkit): original AI Toolkit UI and design inspiration. Its MIT license is retained in AI_TOOLKIT_LICENSE.txt.

Vendored components retain their license notices and upstream source references under `backend/skins/vendor_*/`.
