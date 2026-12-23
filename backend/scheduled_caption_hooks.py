"""Scoped input, caption and name-only hooks for scheduled training."""
import math
from pathlib import Path


def call_caption_route(call, stepper, batch, denom, step, *, name_only):
 """Name-only replaces the caption mix, without changing the next update."""
 if not name_only:
  return call(stepper,batch,denom,step)
 priority=stepper.caption_priority
 try:
  stepper.caption_priority=None
  return call(stepper,batch,denom,step)
 finally:
  stepper.caption_priority=priority

def materialization_hook(materialize, PLAN, BANK, c, negs, native_priority, choose, make_target_fill):
 def materialized(self,index,rank=0,world=1):
  assert rank==0 and world==1
  q=PLAN[index]; stem=q['stem']
  item,=self.planner.plan(index,rank,world).items
  assert Path(self.catalog[item.row_id].locator).stem==stem,'Planned row changed'
  split=bool(c.get('CAPTION_PRIORITY_SCHEDULE'))
  selected=q['name_only'] or index in negs
  replace_priority=split and (not native_priority or selected)
  if not (replace_priority or selected):
   return materialize(self,index,rank,world)
  variants=choose(BANK[stem],index,q['name_only'])
  old_variants,old_caption,old_drop,fill=(self.priority_variants,self.occurrence_caption,self._drop,self._fill_latents)
  try:
   if replace_priority:
    if native_priority and not q['name_only']:
     self.priority_variants=lambda *args: (old_variants(*args)|{'full':variants['full']})
    else:
     self.priority_variants=lambda *_:variants
   if selected:
    self.occurrence_caption=lambda *_:variants['full']
    self._drop=lambda *_:False
   hb=materialize(self,index,rank,world)
   assert hb.ids.numel()==1 and (not selected or not bool(hb.text_drop[0]))
   if q['name_only']:hb.priority_prompts=None
   if index in negs:
    self._fill_latents=make_target_fill({stem:negs[index]})
    aux=materialize(self,index,rank,world)
    aux.priority_prompts=None; hb.generated_aux=aux
   return hb
  finally:
   self.priority_variants,self.occurrence_caption,self._drop,self._fill_latents=(old_variants,old_caption,old_drop,fill)
 return materialized


def device_aux_hook(device_batch):
 def to_device(self,hb):
  db=device_batch(self,hb);aux=getattr(hb,'generated_aux',None)
  db.generated_aux=device_batch(self,aux) if aux is not None else None
  return db
 return to_device


def caption_route_hook(call, PLAN, negs, record):
 def invoke(self,batch,denom,step=0):
  if PLAN[step]['name_only']:
   batch.character_views=[]
   batch._thm_subject_views=[]
  out=call_caption_route(call,self,batch,denom,step,name_only=PLAN[step]["name_only"])
  self._myth_neg=(batch.generated_aux,step) if getattr(batch,'generated_aux',None) is not None else None
  q=PLAN[step]
  record(dict(update=step+1,stem=q['stem'],name_only=q['name_only'],signed=step in negs,kind='route'))
  return out
 return invoke


def name_only_composite_hook(composite, PLAN, StepOut):
 def only(self,batch,p,denom,step):
  if not PLAN[step]['name_only']:return composite(self,batch,p,denom,step)
  self._priority_state=None
  assert not getattr(batch,'character_views',()) and p.mask is None and p.reference_latents is None
  with self.autocast():prediction=self._predict(p)
  loss=self.loss(prediction,p,denom)
  assert math.isfinite(float(loss.detach()))
  return StepOut(loss,denom,{'loss_task':loss.detach(),'sigma_mean':p.sigma.mean()})
 return only
