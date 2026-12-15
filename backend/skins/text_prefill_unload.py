"""Precompute the finite recipe captions before freeing the frozen Qwen encoder."""
from contextlib import contextmanager
from functools import partial

import torch
from kohakumoss_common.log import get_logger
from kohakumoss_data.dataset import MossDataset
from skins.trigger_dropout import cached_trigger_online, regularization_mask


def static_captions(dataset,extra=(),include_dataset=True):
    yield ''
    yield from extra
    if not include_dataset:
        return
    for row in range(len(dataset.catalog)):
        for variant in range(dataset.cfg.caption_variants):
            yield dataset.caption(row,variant)


@torch.no_grad()
def prefill(dataset,encoder,extras=(),chunk=2,include_dataset=True):
    """Write missing embeddings to the native TensorStore before training owns it."""
    if type(chunk) is not int or chunk<1 or dataset.texts.store is None:
        raise ValueError('Text unloading requires a positive chunk size and online cache during prefill')
    captions=[]; keys=[]; seen=set(); written=hits=0
    def flush():
        if not keys:
            return
        values=encoder.encode(captions)
        for key,val in zip(keys,values,strict=True):
            dataset.texts.put(key,val)
        keys.clear(); captions.clear()
    for text in static_captions(dataset,extras,include_dataset):
        key=dataset.texts.key(text)
        if key in seen:
            continue
        seen.add(key)
        if key in dataset.texts.store:
            hits+=1
            continue
        captions.append(text); keys.append(key); written+=1
        if len(keys)>=chunk:
            flush()
    flush()
    return written,hits


def fixed_text(dataset,batch,_captions,*,prompt,reg_flags):
    """Public AITK unload-only ignores row captions (blank on reg rows)."""
    reg=(regularization_mask(dataset,batch,reg_flags) or [False]*len(batch.ids))
    batch.text_drop.zero_()
    dataset._text_offline(batch,['' if is_reg else prompt for is_reg in reg])


@contextmanager
def release_after_prefill(entry,compat):
    mode=compat.get('unload_text_encoder')
    if not mode:
        yield
        return
    original,ahead=entry._inputs,entry.build_ahead
    trigger=compat.get('preserve_dropped_trigger','')
    per_source=compat.get('dataset_preserve_triggers')
    reg_flags=compat.get('regularization_caption_flags')

    def inputs(k,built,device,loader,writer):
        dataset=loader.dataset
        encoder=built.text_encoder
        if encoder is None:
            raise ValueError('Frozen text encoder could not be loaded for cache prefill')
        full=mode['dataset_captions']
        prompt=mode['training_prompt']
        extras=tuple(t for t in (per_source or (trigger,)) if t) if full else ((prompt,) if prompt else ())
        entry.attach_text_prewarm(k,built,dataset)
        count,hits=prefill(dataset,encoder,extras,include_dataset=full)
        encoder.release()
        if not full:
            dataset._fill_text=partial(fixed_text,prompt=prompt,reg_flags=reg_flags)
        elif extras:
            dataset._fill_text=partial(cached_trigger_online, trigger=trigger, next_online=MossDataset._text_offline,
                                       regularization_flags=reg_flags,dataset_triggers=per_source)
        else:
            dataset._fill_text=MossDataset._text_offline
        scope='dataset captions' if full else 'job trigger or blank (dataset captions ignored)'
        get_logger(__name__).info(f'Text unload [{scope}]: precomputed {count} missing captions ({hits} reused); frozen Qwen weights released before training')
        return original({**k,'TEXT_CACHE':'offline'},built,device,loader,writer)

    entry._inputs,entry.build_ahead=inputs,lambda *_:None
    try:
        yield
    finally:
        entry._inputs,entry.build_ahead=original,ahead
