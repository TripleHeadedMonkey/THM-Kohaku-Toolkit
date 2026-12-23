"""Matched-noise signed loss hooks for scheduled training."""
import math


def noise_hook(noise, negs, matched_noise, fingerprint):
 def lock_noise(self,batch,step):
  if step not in negs:return noise(self,batch,step)
  proof={}
  p=matched_noise(self,noise,batch,step,proof)
  proof['sigma']=fingerprint(p.sigma);self._myth_pos_noise=(step,proof)
  return p
 return lock_noise


def signed_loss_hook(extras, coefficient, record, noise, matched_noise, fingerprint):
 def more(self):
  pair=self._myth_neg;self._myth_neg=None
  yield from extras(self)
  if pair is None:return
  db,step=pair;proof={}
  p=matched_noise(self,noise,db,step,proof)
  proof['sigma']=fingerprint(p.sigma)
  assert self._myth_pos_noise==(step,proof) and p.mask is None and p.reference_latents is None
  self._myth_pos_noise=None
  self.pre_forward(p.sigma,p.seq,step)
  with self.autocast():prediction=self._predict(p)
  loss=self.loss(prediction,p,self.denominator(db))
  val=float(loss.detach());assert math.isfinite(val)
  record(dict(update=step+1,kind='signed',coefficient=coefficient,loss=val,shared_noise=proof))
  yield 'caption_generated',coefficient*loss
 return more
