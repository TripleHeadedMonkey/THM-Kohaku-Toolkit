"""Explicit AI Toolkit tag dropout and shuffling for live captions."""
from contextlib import contextmanager
from contextvars import ContextVar

from kohakumoss_data.dataset import MossDataset
from kohakumoss_data.registry import CAPTIONS
from kohakumoss_data.seeds import rng_of

from skins.caption_fallback import DefaultCaption

_POSITION = ContextVar('aitk_tag_position', default=None)


def tag_operations(text, rng, dropout, keep, shuffle):
    if not dropout and not shuffle:
        return text
    tokens = [token.strip() for token in text.split(',') if token.strip()]
    if dropout:
        tokens = tokens[:keep] + [token for token in tokens[keep:] if rng.random() >= dropout]
    if shuffle:
        rng.shuffle(tokens)
    return ', '.join(tokens)


@CAPTIONS.register('aitk_tag_caption')
class TagCaption(DefaultCaption):
    def __init__(self, default='', trigger='', prepend_trigger=True, dropout=0., keep=0,
                 shuffle=False, random_triggers=None, random_triggers_max=1):
        super().__init__(default,trigger,prepend_trigger)
        self.dropout,self.keep,self.shuffle=dropout,keep,shuffle
        self.random_triggers=tuple(random_triggers or ())
        self.random_triggers_max=random_triggers_max

    def render(self, row, rng):
        raw = row.caption_nl
        raw = raw if raw and raw.strip() else self.default
        caption = tag_operations(raw,rng,self.dropout,self.keep,self.shuffle)
        caption = caption.replace('[name]',self.trigger).replace('[trigger]',self.trigger)
        if self.prepend_trigger and self.trigger.strip() and self.trigger not in caption:
            caption = self.trigger + ' ' + caption
        if self.random_triggers:
            count = int(rng.integers(0,self.random_triggers_max+1)) if self.random_triggers_max>1 else 1
            selected = rng.choice(len(self.random_triggers),size=count,replace=False)
            extra = [self.random_triggers[int(i)] for i in selected]
            if extra:
                caption = ', '.join(([caption] if caption else []) + extra)
            if self.shuffle:
                tokens=[x.strip() for x in caption.split(',') if x.strip()]
                rng.shuffle(tokens)
                caption=', '.join(tokens)
        return caption

    def estimate_chars(self, catalog):
        extra=sorted((len(t)+2 for t in self.random_triggers),reverse=True)
        return super().estimate_chars(catalog)+sum(extra[:self.random_triggers_max])


def render_occurrence(dataset, row_id, variant, index, rank):
    source = int(dataset.catalog.source[row_id])
    if not isinstance(dataset.templates[source], TagCaption):
        return dataset.caption(row_id, variant)
    rng = rng_of('aitk-tag-ops', dataset.cfg.seed, index, rank, row_id, variant)
    return dataset.renderers[source](dataset.catalog[row_id], rng, row_id)


@contextmanager
def live_tag_operations(enabled):
    if not enabled:
        yield
        return
    materialize, caption = MossDataset.materialize, MossDataset.caption

    def wrap(self,index,rank=0,world=1):
        token=_POSITION.set((index,rank))
        try:
            return materialize(self,index,rank,world)
        finally:
            _POSITION.reset(token)

    def render(self,row_id,variant):
        position=_POSITION.get()
        source=int(self.catalog.source[row_id])
        if position is None or not isinstance(self.templates[source],TagCaption):
            return caption(self,row_id,variant)
        rng=rng_of('aitk-tag-ops',self.cfg.seed,*position,row_id,variant)
        return self.renderers[source](self.catalog[row_id],rng,row_id)

    MossDataset.materialize,MossDataset.caption=wrap,render
    try:
        yield
    finally:
        MossDataset.materialize,MossDataset.caption=materialize,caption
