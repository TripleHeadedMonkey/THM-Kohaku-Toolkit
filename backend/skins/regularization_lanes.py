"""AI Toolkit-style separate main and regularization batches."""
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from math import lcm

import numpy as np
from kohakumoss_common.log import get_logger


def multiples_before(end,period,start=0):
    if not period or end<=start:
        return 0
    return (end-1)//period-(start-1)//period


class Cadence:
    def __init__(self,save_every,sample_every,sample_start):
        self.save = lcm(2,save_every) if save_every else 0
        self.sample = lcm(2,sample_every) if sample_every else 0
        self.combined = lcm(self.save,self.sample)
        self.sample_start = sample_start

    def reg_before(self,index):
        all_even=multiples_before(index,2)
        saves=multiples_before(index,self.save)
        samples=multiples_before(index,self.sample,self.sample_start)
        overlap=multiples_before(index,self.combined,self.sample_start)
        return all_even-saves-samples+overlap

    def lane_and_index(self,index):
        reg=self.reg_before(index)
        return (True,reg) if self.reg_before(index+1)>reg else (False,index-reg)


def lane(planner, included):
    result=copy(planner)
    result.catalog=copy(planner.catalog)
    result.catalog.weight=np.where(included,planner.catalog.weight,np.float32(0.))
    result._epochs,result._counts,result._blocks={},[],{}
    result.drops,result.unbatched={},{}
    if not result.epoch_length(0):
        raise ValueError('A regularization lane has no complete batches; lower batch size or add repeats')
    return result


class LanePlanner:
    def __init__(self, planner, source_flags, cadence):
        self.original,self.cadence=planner,cadence
        mask=np.asarray(source_flags,dtype=bool)[planner.catalog.source]
        self.main,self.reg=lane(planner,~mask),lane(planner,mask)
        self.reported=set()

    def __getattr__(self, name):
        return getattr(self.original,name)

    def plan(self,index,rank,world):
        if rank!=0 or world!=1:
            raise ValueError('Alternating regularization currently requires one training rank')
        is_reg,local=self.cadence.lane_and_index(index)
        selected=self.reg if is_reg else self.main
        result=selected.plan(local,rank,world)
        signature=is_reg,index
        # The same global index can be planned for captions, cache or training.
        # Report the first few slots once, without logging dataset paths or captions.
        if index<8 and signature not in self.reported:
            get_logger(__name__).info(f'Regularization schedule slot {index}: {"reg" if is_reg else "main"} batch {local}')
            self.reported.add(signature)
        return replace(result,index=index)


STATE_KEY='aitk_regularization_lanes_v1'


class LaneCheckpoint:
    """Guard exact lane cursors against configuration changes on resume."""
    def __init__(self,parts,signature):
        self.parts,self.signature=parts,signature

    def __getattr__(self,name):
        return getattr(self.parts,name)

    def __call__(self,state):
        payload=self.parts(state)
        if self.signature is not None:
            payload['state']={**payload['state'],STATE_KEY:self.signature}
        return payload

    def restore(self,payload,state):
        saved=payload.get('state',{}).get(STATE_KEY)
        if saved is not None and saved!=self.signature:
            raise ValueError('Regularization batch cadence or lane flags changed; use the original settings to resume')
        if saved is None and self.signature is not None:
            get_logger(__name__).warning('Legacy checkpoint has no regularization lane signature; lane replay cannot be independently verified')
        return self.parts.restore(payload,state)


@contextmanager
def regularization_lanes(entry,flags,sample_start):
    original, old_parts=entry._inputs,entry._parts
    modified=[]

    def checkpoint(ctx,live,names):
        raw=old_parts(ctx,live,names)
        signature=None if not flags else {
            'reg_sources':list(flags),'save_every':ctx.k['SAVE_EVERY'],
            'sample_every':ctx.k['SAMPLE_EVERY'],'sample_start':sample_start,
        }
        return LaneCheckpoint(raw,signature)

    def inputs(k,built,device,loader,writer):
        dataset=loader.dataset
        if not hasattr(dataset,'planner') or dataset.cfg.num_workers!=0:
            raise ValueError('Alternating regularization requires one ordinary dataset planner and workers=0')
        old=dataset.planner
        dataset.planner=LanePlanner(old,flags,Cadence(k['SAVE_EVERY'],k['SAMPLE_EVERY'],sample_start))
        modified.append((dataset,old))
        return original(k,built,device,loader,writer)

    entry._parts=checkpoint
    if flags:
        entry._inputs=inputs
    try:
        yield
    finally:
        entry._inputs,entry._parts=original,old_parts
        for dataset,old in reversed(modified):
            dataset.planner=old
