"""AI Toolkit spatial objectives on Kohaku's packed 2-D MOSS velocities."""
from contextlib import contextmanager

import torch
from torch.nn import functional as F


def haar(x):
    pad=F.pad(x,(0,x.shape[-1]%2,0,x.shape[-2]%2))
    a,b=pad[...,::2,::2],pad[...,::2,1::2]
    c,d=pad[...,1::2,::2],pad[...,1::2,1::2]
    return torch.cat([a+b+c+d,a+b-c-d,a-b+c-d,a-b-c+d],dim=1)*.5


def pyramid_bands(x,levels=3):
    low=x
    bands=[]
    before=x
    for _ in range(levels):
        low=F.avg_pool2d(low,2,ceil_mode=True)
        after=F.interpolate(low,size=x.shape[-2:],mode='bilinear',align_corners=False)
        bands.append(before-after)
        before=after
    return [*bands,before]


def stepped_recovery_factor(sigma,grid=None,*,following=None):
    sigma=sigma.float()
    if following is not None:
        following=following.float()
    elif grid is None:
        following=(sigma-.05).clamp_min(0.)
    else:
        # Find the sampled slot on Kohaku's descending schedule, then move
        # 50 slots, including the final zero. This is not a fixed sigma delta.
        values=grid.to(sigma.device)
        pos=torch.searchsorted(-values,-sigma.contiguous()).clamp(1,len(values)-1)
        prev=pos-1
        nearest=torch.where((values[prev]-sigma).abs()<(values[pos]-sigma).abs(),prev,pos)
        following=values[(nearest+50).clamp_max(len(values)-1)]
    return 10.*((following-sigma)/(1.-following).clamp_min(1e-6)).square()


def spatial_objective(kind,pred,p,stepped_grid=None,*,dynamic_recovery=False):
    sizes=p.seq.hw.detach().cpu().tolist()
    lengths=[int(h)*int(w) for h,w in sizes]
    if sum(lengths)!=len(pred) or len(p.target)!=len(pred) or p.mask is not None:
        raise ValueError('MOSS spatial loss requires complete, unmasked image grids')
    stack=lambda tensor:[t.float().transpose(0,1).reshape(1,t.shape[1],h,w)
                          for t,(h,w) in zip(tensor.split(lengths),sizes,strict=True)]
    diff=stack(pred.float()-p.target.float())
    if kind=='wavelet':
        return torch.stack([haar(row).square().mean() for row in diff]),lengths
    if kind=='stepped':
        energy=torch.stack([row.square().mean() for row in diff])
        following=p.stepped_next_sigma if dynamic_recovery else None
        return energy*stepped_recovery_factor(p.sigma,stepped_grid,following=following),lengths
    with torch.no_grad():
        sigma=p.sigma.float().clamp(1e-4,1.-1e-4)
        volume=p.sigma.float().index_select(0,p.seq.seg_img).view(-1,1)
        clean=p.z.float()-volume*p.target.float()
        noise=clean+p.target.float()
        clean_b=[pyramid_bands(out) for out in stack(clean)]
        noise_b=[pyramid_bands(out) for out in stack(noise)]
        def power(entries):
            return torch.stack([sum(x[k].square().sum() for x in entries)/clean.numel() for k in range(4)])
        snr=((1.-sigma)/sigma).square()
        scale=snr[:,None]*(power(clean_b)/power(noise_b).clamp_min(1e-12))[None,:]
        factors=scale/(1.+scale)
    values=[]
    for bands,weights in zip([pyramid_bands(row) for row in diff],factors,strict=True):
        combined=sum(w*b for w,b in zip(weights,bands,strict=True))
        values.append(combined.square().mean())
    return torch.stack(values),lengths


@contextmanager
def spatial_loss(kind,stepped_grid=None,*,dynamic_recovery=False):
    if kind not in ('wavelet','band','stepped'):
        yield
        return
    from kohakumoss.training.step import TrainStep
    grid=None
    if stepped_grid is not None:
        from skins.timesteps import AitkTrainingGrid
        main=AitkTrainingGrid('shift',num_timesteps=1000,shift=stepped_grid['shift']).table(None)
        grid=torch.cat((main,main.new_zeros(1)))
    old=TrainStep.loss
    def loss(self,pred,p,denom):
        values,lengths=spatial_objective(kind,pred,p,grid,dynamic_recovery=dynamic_recovery)
        return self.normalizer((values*p.weight.float()*values.new_tensor(lengths)).sum(),denom)
    TrainStep.loss=loss
    try:
        yield
    finally:
        TrainStep.loss=old
