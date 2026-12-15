"""Resolution-dependent sigma shift applied at Kohaku's batch boundary."""
from contextlib import contextmanager
from functools import lru_cache
import math
import torch


def shift_for_geometry(sigma, hw, base_seq=256, max_seq=4096, base_shift=0.5, max_shift=1.16):
    sizes = hw.to(device=sigma.device, dtype=torch.float32).prod(dim=-1)
    mu = base_shift + (sizes - base_seq) * ((max_shift - base_shift) / (max_seq - base_seq))
    # The logit formulation is numerically stable even for large user-entered shifts.
    return torch.sigmoid(torch.logit(sigma) + mu)


@lru_cache(maxsize=256)
def _clean_end_distribution(share, height, width, base_seq, max_seq, base_shift, max_shift):
    """Calibrate Kohaku's discrete clean-end sampler after the geometry shift.

    The requested share is the mass at final sigma <= 0.5. The native 1% uniform
    component limits the attainable extremes; choose the closest attainable value.
    """
    from kohakumoss.diffusion.timestep.moss import moss_pmf
    mu = base_shift + (height * width - base_seq) * (max_shift - base_shift) / (max_seq - base_seq)
    grid = torch.arange(1, 1001, dtype=torch.float32) / 1000
    shifted = torch.sigmoid(torch.logit(grid) + mu)
    count = int((shifted <= .5).sum().item())
    desired = share / 100.0
    lo, hi = -12.0, 12.0
    def cdf(x, location):
        if x <= 0: return 0.0
        if x >= 1: return 1.0
        return .5 * math.erfc((math.log((1 - x) / x) - location) / (.95 * math.sqrt(2)))
    for _ in range(48):
        middle = (lo + hi) / 2
        actual = .99 * cdf(.95 * count / 1000, middle) / cdf(.95, middle) + .01 * count / 1000
        if actual < desired:
            lo = middle
        else:
            hi = middle
    pmf = moss_pmf(1000, (lo + hi) / 2, .95, .95, .01, 0.)
    cdf = pmf.cumsum(0)
    cdf[-1] = 1.0
    return shifted, cdf


def sample_clean_shifted(sampler, hw, generator, step, options):
    share, _ = sampler.policy.at_step(step)
    result = torch.empty(len(hw), dtype=torch.float32)
    # Draw once in sample order so grouping by dimensions does not change RNG order.
    draws = torch.rand(len(hw), generator=generator)
    groups = {}
    for i, (height, width) in enumerate(hw.detach().cpu().tolist()):
        groups.setdefault((int(height), int(width)), []).append(i)
    for (height, width), indices in groups.items():
        grid, cdf = _clean_end_distribution(float(share), int(height), int(width),
            options['base_seq'], options['max_seq'], options['base_shift'], options['max_shift'])
        index = torch.searchsorted(cdf, draws[indices]).clamp_max(len(grid) - 1)
        result[indices] = grid[index]
    return result


def recovery_sigma_pair(base, hw, options):
    # Use the sampled unshifted slot, before saturation or rounding in the
    # shifted domain. Zero is the terminal slot of the 1000-level grid.
    following=((base * 1000).round() - 50).clamp_min(0) / 1000
    return shift_for_geometry(base, hw, **options), shift_for_geometry(following, hw, **options)


@contextmanager
def dynamic_shift(options, *, recovery=False):
    if not options:
        yield
        return
    from kohakumoss.training.step import TrainStep
    original = TrainStep.noise
    def noise(self, batch, step):
        sample = self.sample_sigma
        following = None
        def shifted(count, generator, current_step):
            nonlocal following
            from kohakumoss.diffusion.timestep.clean_end import CleanEndTimestep
            sampler = getattr(sample, '__self__', None)
            if recovery:
                from skins.timesteps import AitkTrainingGrid
                if not isinstance(sampler, AitkTrainingGrid) or sampler.kind != 'linear' or sampler.n != 1000:
                    raise ValueError('Dynamic Stepped Recovery needs the unshifted 1000-level sampler')
                sigma, following = recovery_sigma_pair(sample(count, generator, current_step), batch.seq.hw, options)
                return sigma
            if isinstance(sampler, CleanEndTimestep):
                return sample_clean_shifted(sampler, batch.seq.hw, generator, current_step, options)
            return shift_for_geometry(sample(count, generator, current_step), batch.seq.hw, **options)
        self.sample_sigma = shifted
        try:
            prepared = original(self, batch, step)
            if recovery:
                if following is None:
                    raise RuntimeError('Dynamic Stepped Recovery did not sample a recovery timestep')
                prepared.stepped_next_sigma = following.to(prepared.sigma.device, non_blocking=True)
            return prepared
        finally:
            self.sample_sigma = sample
    TrainStep.noise = noise
    try:
        yield
    finally:
        TrainStep.noise = original
