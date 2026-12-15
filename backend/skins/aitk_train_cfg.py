"""Public AI Toolkit fixed classifier-free guidance in the native train step."""
from contextlib import contextmanager
from dataclasses import replace

from hashlib import blake2b
import torch
from kohakumoss.types.seqinfo import build_seqinfo


def negative_prompt_index(seed, step, count):
    if count<=1:
        return 0
    key=f"moss-cfg-negative:{seed}:{step}".encode("ascii")
    return int.from_bytes(blake2b(key,digest_size=8).digest(),"little") % count


def guided_prediction(cond,uncond,scale,rescale,count):
    guided=uncond+scale*(cond-uncond)
    if rescale is None or scale==rescale:
        return guided
    target=(uncond+rescale*(cond-uncond)).detach()
    corrected=[]
    for pred,target in zip(guided.split(count),target.split(count),strict=True):
        with torch.no_grad():
            pred_mean=pred.float().mean()
            pred_std=pred.float().std().nan_to_num().clamp_min(1e-8)
            tgt_mean=target.float().mean()
            tgt_std=target.float().std().nan_to_num()
        corrected.append((pred-pred_mean)*(tgt_std/pred_std)+tgt_mean)
    return torch.cat(corrected)


@contextmanager
def train_cfg(entry,config):
    if not config:
        yield
        return
    from kohakumoss.training.step import TrainStep
    old_inputs,old_predict,old_noise=entry._inputs,TrainStep._predict,TrainStep.noise
    embeddings={}
    def inputs(k,built,device,loader,writer):
        if built.text_encoder is None:
            raise ValueError('Training CFG needs the frozen text encoder')
        with torch.no_grad():
            prompts=config.get('negative_pool') or [config['negative']]
            embeddings['negatives']=tuple(v.detach().to(device) for v in built.text_encoder.encode(prompts))
            embeddings['seed']=k.get('SEED',0) or 0
        embeddings['axes']=built.backbone.cfg.rope_axes
        return old_inputs(k,built,device,loader,writer)
    def noise(self,batch,step):
        p=old_noise(self,batch,step)
        p.aitk_cfg_step=step
        return p
    def predict(self,prepared):
        negatives=embeddings.get('negatives')
        if not negatives:
            raise ValueError('Training CFG has no negative embedding')
        index=negative_prompt_index(embeddings['seed'],getattr(prepared,'aitk_cfg_step',0),len(negatives))
        negative=negatives[index]
        if config.get('negative_pool'):
            from kohakumoss_common.log import get_logger
            get_logger(__name__).info(f'AI Toolkit CFG negative pool: row {index+1}/{len(negatives)} at step {getattr(prepared,"aitk_cfg_step",0)}')
        positive=old_predict(self,prepared)
        # Keep both gradients. Independent packed branches support differing
        # lengths without padding either one into the other's conditioning.
        sizes=prepared.seq.hw
        lengths=torch.full((prepared.seq.batch,),len(negative),dtype=torch.int64)
        new_seq=build_seqinfo(sizes.cpu(),lengths,embeddings['axes']).to(prepared.z.device)
        branch=replace(prepared,text=negative.repeat(prepared.seq.batch,1).to(prepared.text.dtype),seq=new_seq)
        unconditional=old_predict(self,branch)
        count=[h*w for h,w in sizes.cpu().tolist()]
        return guided_prediction(positive,unconditional,config['scale'],config.get('rescale'),count)
    entry._inputs,TrainStep._predict,TrainStep.noise=inputs,predict,noise
    try:
        yield
    finally:
        entry._inputs,TrainStep._predict,TrainStep.noise=old_inputs,old_predict,old_noise
