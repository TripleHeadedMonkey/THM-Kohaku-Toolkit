# Browse saved checkpoint previews

Open a generated sample in a job's **Samples** gallery. If the same sample slot has previews at more than one saved step, the enlarged viewer shows a step slider and **Previous step** / **Next step** buttons. Up and Down also step through the saved previews when the slider or another control is not focused.

The slider follows the same sample slot for that job, even if another checkpoint is missing the slot. It will skip unavailable previews rather than switching to a different prompt's slot. Left and Right move between available sample slots at the current step. The viewer does not generate new samples, load model weights, or change the training job. The slot stays the same, but its prompt or seed can change if you edit the sample settings on resume.

To test path matching and navigation with Node.js 22.18+:

    cd ui
    node --test tests/sampleStepTimeline.test.mjs
