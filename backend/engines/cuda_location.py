"""Validate the selected visible CUDA ordinal before any model conversion."""
def visible_cuda_device(indices,device_count=None):
    if (not isinstance(indices,(list,tuple)) or len(indices)!=1
            or type(indices[0]) is not int or indices[0]<0):
        raise ValueError('Select exactly one nonnegative CUDA device index')
    if device_count is None:
        import torch
        device_count=torch.cuda.device_count
    index=indices[0]
    if index>=device_count():
        raise ValueError(f'CUDA device {index} is not visible to the Kohaku worker')
    return index
