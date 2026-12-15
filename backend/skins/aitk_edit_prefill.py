"""Optional static official-edit prefill so frozen language and vision can leave memory."""
from kohakumoss_common.log import get_logger


def prefill_edit_conditioning(batcher,encoder):
    """Populate prompt+reference keys only for fixed, no-preview edit datasets."""
    if batcher.cache is None or batcher.cache.text is None:
        raise ValueError('Official edit unload requires the conditioned text cache')
    dataset=batcher.dataset
    seen=0
    encodes=0
    # _reference_input retains ordered raw image slots and preprocessing fingerprints.
    for row_id in range(len(dataset.catalog)):
        images,contents,_=batcher._reference_input(row_id,None)
        shared_features=[]
        for ordinal in range(dataset.cfg.caption_variants):
            prompt=dataset.caption(row_id,ordinal)
            def fill():
                nonlocal encodes
                encodes+=1
                if not shared_features:
                    shared_features.extend(batcher.vision_features(images))
                return batcher.embed_prompt(prompt,shared_features)
            batcher.cache.encode_text(prompt,contents,fill)
            seen+=1
    encoder.release()
    batcher.vision=None
    batcher.encoder=None
    get_logger(__name__).info(f'Static official edit prefill verified {seen} row captions; frozen vision and Qwen released '
                             f'(new encodes={encodes}, cache hits={seen-encodes})')


# Bound planner I/O separately from the number of conditioned embeddings.
# The key budget is the old worst-case number of encodes, not a step budget.
OCCURRENCE_PREFILL_LIMIT = 1024
OCCURRENCE_PREFILL_KEY_LIMIT = 128
MASKED_OCCURRENCE_PREFILL_LIMIT = 128


def occurrence_prefill_step_limit(masked):
    return MASKED_OCCURRENCE_PREFILL_LIMIT if masked else OCCURRENCE_PREFILL_LIMIT


def prefill_edit_occurrences(batcher,encoder,loader,steps):
    # Build the bounded full prefix, even on resume: the core restores its actual
    # cursor after input setup. Cache keys bind prompt and ordered reference bytes.
    if (not 1 <= steps <= OCCURRENCE_PREFILL_LIMIT or loader.num_workers != 0
            or loader.rank != 0 or loader.world != 1
            or batcher.cache is None or batcher.cache.text is None):
        raise ValueError('Same-folder encoder release needs a bounded single-rank job and a text cache')
    seen=set()
    encodes=0
    for index in range(steps):
        host=loader.transform(loader.dataset.materialize(index,0,1))
        if len(host.ids)!=1 or host.prompts is None or len(host.prompts)!=1 or bool(host.text_drop.any()):
            raise ValueError('Same-folder encoder release needs batch one and unchanged captions')
        images,contents,_=batcher.references_for_host(host)[0]
        prompt=host.prompts[0]
        key=(prompt,tuple(contents))
        if key in seen:
            continue
        if len(seen)>=OCCURRENCE_PREFILL_KEY_LIMIT:
            raise ValueError(f'Same-folder encoder release exceeds {OCCURRENCE_PREFILL_KEY_LIMIT} distinct caption/reference keys; leave encoders loaded or shorten the job')
        def fill():
            nonlocal encodes
            encodes+=1
            return batcher.embed_prompt(prompt,batcher.vision_features(images))
        batcher.cache.encode_text(prompt,contents,fill)
        seen.add(key)
    encoder.release()
    batcher.vision=None
    batcher.encoder=None
    n=len(seen)
    get_logger(__name__).info(f'Bounded official edit prefill verified {steps} planned occurrences; frozen vision and Qwen released '
                             f'(distinct keys={n}, new encodes={encodes}, cache hits={n-encodes}, repeated occurrences={steps-n})')
