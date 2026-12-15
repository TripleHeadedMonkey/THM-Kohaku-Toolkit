"""AI Toolkit's two-backward blank-preservation order for fused Automagic3."""
from contextlib import contextmanager


@contextmanager
def fused_blank_compat(enabled):
    if not enabled:
        yield
        return
    from kohakumoss.training.step import TrainStep
    original_loss = TrainStep.loss
    original_blank = TrainStep.blank_preservation_loss
    original_call, original_dop = TrainStep.__call__, TrainStep.dop_loss

    def call(self,batch,denom,step=0):
        # The native composite invokes blank before DOP; scope the memo to one
        # invocation so the DOP graph can join main before either fused update.
        if self.blank_preserve_weight <= 0 or not self.dop_weight or batch.dop_text is None:
            return original_call(self,batch,denom,step)
        self._aitk_fused_dop_input=(batch,step)
        try:
            return original_call(self,batch,denom,step)
        finally:
            self._aitk_fused_dop_input=None
            self._aitk_fused_dop_value=None
            self._aitk_task_loss=None

    def dop(self,batch,step,denom):
        finished=getattr(self,'_aitk_fused_dop_value',None)
        if finished is None:
            return original_dop(self,batch,step,denom)
        return finished

    def loss(self, pred, prepared, denom):
        value = original_loss(self, pred, prepared, denom)
        if self.blank_preserve_weight <= 0:
            return value
        if getattr(self, '_aitk_task_loss', None) is not None:
            raise RuntimeError('A prior fused blank-preservation task loss was not consumed')
        self._aitk_task_loss = value
        # The outer trainer still reports and backpropagates the total. This leaf
        # carries its value without sending the task gradient a second time.
        return value.detach().requires_grad_(True)

    def blank(self, prepared, denom):
        task = getattr(self, '_aitk_task_loss', None)
        if task is None:
            raise RuntimeError('Fused blank preservation has no matching task loss')
        self._aitk_task_loss = None
        active=getattr(self,'_aitk_fused_dop_input',None)
        if active is not None:
            batch,step=active
            branch=original_dop(self,batch,step,denom)
            self._aitk_fused_dop_value=branch.detach()
            task=task+self.dop_weight*branch
        task.backward()
        return original_blank(self, prepared, denom)

    TrainStep.loss, TrainStep.blank_preservation_loss = loss, blank
    TrainStep.__call__, TrainStep.dop_loss = call, dop
    try:
        yield
    finally:
        TrainStep.__call__, TrainStep.dop_loss = original_call, original_dop
        TrainStep.loss, TrainStep.blank_preservation_loss = original_loss, original_blank
