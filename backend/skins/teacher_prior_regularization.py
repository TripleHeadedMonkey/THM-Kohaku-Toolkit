"""Detached, adapter-disabled base target for prior-regularization rows."""
from contextlib import contextmanager
from dataclasses import replace

import torch
from kohakumoss.training.step import TrainStep
from kohakumoss_common.log import get_logger


class PriorBatcher:
    def __init__(self, batcher, catalog, flags):
        self.batcher,self.catalog,self.flags=batcher,catalog,tuple(flags)

    def __getattr__(self,name):
        return getattr(self.batcher,name)

    def __call__(self,host):
        # AI Toolkit tests any prior_reg flag and, if present, uses that
        # teacher prediction as the target for the entire physical batch.
        flags=[self.flags[int(self.catalog.source[row])] for row in host.ids.tolist()]
        batch=self.batcher(host)
        batch.aitk_teacher_prior=any(flags)
        batch.aitk_teacher_rows=sum(flags)
        batch.aitk_batch_rows=len(flags)
        return batch


def teacher_target(step,prepared,adapter):
    previous=adapter.multiplier
    try:
        adapter.set_multiplier(0.)
        with torch.no_grad(), step.autocast():
            target=step._predict(prepared).detach()
    finally:
        adapter.set_multiplier(previous)
    if target.shape!=prepared.target.shape:
        raise ValueError('Teacher-prior prediction shape differs from the training target')
    return replace(prepared,target=target.to(prepared.target.dtype))


@contextmanager
def teacher_prior_regularization(entry,flags):
    if not flags:
        yield
        return
    old_inputs, old_prepare=entry._inputs,TrainStep.prepare
    adapter=None
    reported=False

    def inputs(k,built,device,loader,writer):
        nonlocal adapter
        actual_loader,batcher=old_inputs(k,built,device,loader,writer)
        adapter=built.trainable
        if not callable(getattr(adapter,'set_multiplier',None)):
            raise ValueError('Teacher-prior regularization requires a disableable transformer adapter')
        return actual_loader,PriorBatcher(batcher,loader.dataset.catalog,flags)

    def prepare(self,batch,step):
        nonlocal reported
        p=old_prepare(self,batch,step)
        if not getattr(batch,'aitk_teacher_prior',False):
            return p
        if adapter is None or self.composite or self.caption_priority is not None:
            raise ValueError('Teacher-prior regularization requires the ordinary denoising objective')
        if not reported:
            get_logger(__name__).info(
                f'Using detached base prediction for {batch.aitk_batch_rows} packed samples '
                f'({batch.aitk_teacher_rows} marked prior_reg)')
            reported=True
        return teacher_target(self,p,adapter)

    entry._inputs,TrainStep.prepare=inputs,prepare
    try:
        yield
    finally:
        entry._inputs,TrainStep.prepare=old_inputs,old_prepare
