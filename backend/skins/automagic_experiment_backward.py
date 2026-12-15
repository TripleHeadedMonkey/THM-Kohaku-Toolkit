"""Use Kohaku's shared backward-step lifecycle with the Experimental controller."""
from contextlib import contextmanager
import torch
from skins.vendor_automagic_experiment.experimental_automagic import AutomagicEXPERIMENT


class SharedExperimental(AutomagicEXPERIMENT):
    @torch.no_grad()
    def step_param(self, param, found_inf):
        # The native shared hook supplies this flag before the update.
        # Reject the entire parameter, including its vote and packed history.
        if bool(found_inf.item()):
            return
        i=self._param_group_index[param]
        self._update_param(param,self.param_groups[i],i)

    @torch.no_grad()
    def finish(self):
        # Kohaku calls this once after all per-parameter callbacks.
        self._apply_group_votes()


@contextmanager
def shared_experimental(enabled):
    if not enabled:
        yield
        return
    from kohakumoss.training.optim.bundle import build
    old=build.SHARED_STEP
    build.SHARED_STEP=old|{"automagicexperiment"}
    try:
        yield
    finally:
        build.SHARED_STEP=old
