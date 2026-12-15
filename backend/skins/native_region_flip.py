"""Orient native mask sidecars using Kohaku crop/pooling and token order."""
from dataclasses import replace
import torch

def native_region_weights(weights,image_path,item,grid,image_size,variant,options):
    if not variant:
        return weights(image_path,item,grid,image_size,**options)
    x0,y0,x1,y1=item.crop_ltrb
    w,h=image_size
    if 'x' in variant:
        x0,x1=w-x1,w-x0
    if 'y' in variant:
        y0,y1=h-y1,h-y0
    dims=tuple(a for a,flip in ((0,'y' in variant),(1,('x' in variant) != bool(item.flip))) if flip)
    order=torch.arange(grid[0]*grid[1]).reshape(*grid)
    if dims:
        order=order.flip(dims)
    order=order.reshape(-1)
    if options.get('keep') is not None:
        order=order.index_select(0,options['keep'].to(dtype=torch.long,device='cpu'))
    return weights(image_path,replace(item,crop_ltrb=(x0,y0,x1,y1),flip=False),
                   grid,image_size,**{**options,'keep':order})
