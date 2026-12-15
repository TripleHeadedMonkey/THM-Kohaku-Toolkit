"""Skin-specific schedules registered through Kohaku's AnySchedule integration."""
from anyschedule.base import BaseScheduler, register_scheduler
import math


@register_scheduler('aitk_linear')
class ToolkitLinear(BaseScheduler):
    """PyTorch LinearLR's factor interpolation, expressed as a Kohaku schedule."""
    def _sub_init(self, start_factor=1/3, end_factor=1.0):
        self.start_factor, self.end_factor = start_factor, end_factor

    def _get_value(self, step):
        fraction = min(max(step / self.period, 0.0), 1.0)
        return self.start_factor + (self.end_factor - self.start_factor) * fraction


@register_scheduler('aitk_cosine')
class ToolkitCosine(BaseScheduler):
    """Cosine annealing, including PyTorch's continuation beyond T_max."""
    def _sub_init(self, eta_factor=0.0):
        self.eta_factor = eta_factor

    def _get_value(self, step):
        return self.eta_factor + (1.0 - self.eta_factor) * (1.0 + math.cos(math.pi * step / self.period)) / 2.0


@register_scheduler('aitk_cosine_restarts')
class ToolkitCosineRestarts(BaseScheduler):
    """PyTorch's integer-step cosine cycles; no accumulated phase on resume."""
    def _sub_init(self, first_cycle, cycle_mult=1, eta_factor=0.0):
        self.first_cycle = first_cycle
        self.cycle_mult = cycle_mult
        self.eta_factor = eta_factor

    def _get_value(self, step):
        period = self.first_cycle
        if self.cycle_mult == 1:
            step %= period
        else:
            while step >= period:
                step -= period
                period *= self.cycle_mult
        return self.eta_factor + (1.0 - self.eta_factor) * (1.0 + math.cos(math.pi * (step / period))) / 2.0


@register_scheduler('aitk_constant_factor')
class ToolkitConstantFactor(BaseScheduler):
    """Apply a fixed scaling until the requested optimizer update boundary."""
    def _sub_init(self, factor, transition):
        self.factor = factor
        self.transition = transition

    def _get_value(self, step):
        return self.factor if step < self.transition else 1.0
