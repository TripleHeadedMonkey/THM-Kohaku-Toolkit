"""Additional timestep samplers registered with Kohaku's native registry."""
import torch
from kohakumoss.diffusion.timestep import TIMESTEPS
from kohakumoss.diffusion.timestep.shift import shift_sigma
from kohakumoss.diffusion.objective import WEIGHTINGS


class BiasedUniformTimestep:
    """Uniform noise levels, with optional high- or low-noise sampling bias."""

    def __init__(self, content_or_style='balanced', shift=1.0):
        if content_or_style not in ('balanced', 'content', 'style'):
            raise ValueError('Unknown timestep bias')
        self.mode = content_or_style
        self.shift = shift

    def sample(self, batch, generator, step):
        value = torch.rand(batch, generator=generator)
        if self.mode == 'content':
            value = 1 - value.pow(3)
        elif self.mode == 'style':
            value = value.pow(3)
        return shift_sigma(value.clamp(min=0.001, max=1.0), self.shift)


# Normalize against a uniformly sampled 1000-point noise schedule.
_grid = torch.linspace(0, 1, 1000)
_floor = torch.exp(torch.tensor(-0.5))
_mean = (torch.exp(-2 * (_grid - 0.5).square()) - _floor).mean().item()


def bell_weighting(sigma, weight):
    sigma = sigma.float().clamp(0, 1)
    factor = (torch.exp(-2 * (sigma - 0.5).square()) - _floor.to(sigma.device)) / _mean
    return weight * factor.to(weight.dtype)


TIMESTEPS.add('aitk_linear', BiasedUniformTimestep)
WEIGHTINGS.add('aitk_bell', lambda: bell_weighting)


class AitkTrainingGrid:
    """Seeded index sampling matching the public MOSS explicit training grids."""
    choices={
        'one_step':(0,), 'two_step':(0,499), 'four_step':(0,250,500,750),
        'eight_step':(0,125,250,375,500,625,750,875),
    }
    def __init__(self,kind,content_or_style='balanced',num_timesteps=1000,min_index=0,max_index=None,
                 first_chance=0.,shift=1.):
        self.kind,self.mode,self.n=kind,content_or_style,num_timesteps
        self.lo,self.hi=min_index,num_timesteps-1 if max_index is None else max_index
        self.first,self.shift=first_chance,shift

    def table(self,generator):
        if self.kind=='sigmoid':
            return (1-torch.randn(self.n,generator=generator).sigmoid()).sort(descending=True).values
        if self.kind=='lognorm_blend':
            major=int(.75*self.n)
            special=(torch.randn(major,generator=generator)*.333).exp()
            linear=torch.linspace(1.,.001,self.n-major)
            return ((torch.cat((1.-special/special.max(),linear)).sort(descending=True).values*1000).floor()/1000)
        grid=torch.linspace(1.,.001,self.n)
        return shift_sigma(grid,self.shift) if self.kind in ('shift','next_sample') else grid

    def sample(self,batch,generator,step):
        if self.kind in self.choices:
            choices=torch.tensor(self.choices[self.kind],dtype=torch.long)
            indices=choices.index_select(0,torch.randint(len(choices),(batch,),generator=generator))
        elif self.kind=='next_sample':
            indices=torch.randint(0,self.n-2,(batch,),generator=generator)
        elif self.lo==self.hi:
            indices=torch.full((batch,),self.lo,dtype=torch.long)
        elif self.mode=='balanced':
            indices=torch.randint(self.lo,self.hi,(batch,),generator=generator)
        else:
            u=torch.rand((batch,),generator=generator).pow(3)
            frac=u if self.mode=='content' else 1.-u
            indices=(self.lo+frac*self.n*(self.hi-self.lo)/(self.n-1)).long().clamp(self.lo,self.hi)
        if self.first:
            indices=torch.where(torch.rand((batch,),generator=generator)<self.first,0,indices)
        return self.table(generator)[indices]


TIMESTEPS.add('aitk_training_grid',AitkTrainingGrid)


def x0_velocity_equiv(sigma, weight):
    """Reweight the native x0 error by the floored inverse sigma squared."""
    from kohakumoss.diffusion.objective.weighting import x0_weighting
    sigma=sigma.float()
    return x0_weighting(sigma,weight.float()) / sigma.clamp_min(.01).square()


WEIGHTINGS.add('aitk_x0_velocity_equiv', lambda: x0_velocity_equiv)
