"""Opt-in local MOSS Base signed loss and Name-only updates; optional Subject Boost."""
from pathlib import Path
from contextlib import nullcontext
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from engines.storage_policy import require_free_space
from feature_presets import (
 SIGNED_COEFFICIENT, SIGNED_TARGET_WIDTH, SIGNED_TARGET_SEED, SUBJECT_BOOST_STRENGTH,
)
from signed_target_manifest import SignedSlot, load_signed_targets
from signed_resume import KEY as RESUME_KEY, audit_summary, input_identity, resume_offset

def read(path):
 return json.loads(path.read_text(encoding='utf-8-sig'))

def sha(path):
 with path.open('rb') as fp:
  return hashlib.file_digest(fp,'sha256').hexdigest()

def expected_slots(bank,plan):
 return {row['update']:SignedSlot(row['stem'],'name' if row['name_only'] else 'full',
         choose(bank[row['stem']],row['update']-1,row['name_only'])['full'])
        for row in plan if row['signed_negative']}

def resolve_targets(cfg,bank,plan,manifest_path,coefficient=SIGNED_COEFFICIENT):
 slots=expected_slots(bank,plan)
 if not slots:
  if manifest_path is not None:
   raise ValueError('The plan has no signed updates; leave the target bank unset')
  return {}
 if manifest_path is None:
  raise ValueError('Signed updates require a verified or automatically prepared target bank')
 manifest=read(manifest_path)
 if not isinstance(manifest, dict):
  raise ValueError("Signed target manifest must be an object")
 for key, field in (("TEXT_ENCODER","text_encoder_sha256"),("VAE","vae_sha256")):
  if not cfg.get(key) or manifest.get(field) != sha(Path(cfg[key])):
   raise ValueError(f"Signed targets must match the frozen {key} file")
 return load_signed_targets(manifest_path,slots,
                            source_sha256=sha(Path(cfg['WEIGHTS'])),coefficient=coefficient)

def choose(row, n, name_only=False):
 if name_only:
  name=row.get('name')
  if not name or not __import__('re').fullmatch(r'/@[a-z0-9_]+/\s*',name):raise ValueError('missing verified name for selected slot')
  return dict(full=name.strip(),condensed='',tags='',trigger='')
 # Retain 40:20:40 total per ordinary update. Rotate the two short loads
 # through the four standalone contextual cuts without duplicating images.
 return dict(full=row['master'].strip(),condensed=row.get(('action_pose','scene')[n%2],'').strip(),
             tags=row.get(('form_texture','mode')[n%2],'').strip(),trigger='')
def preflight(CFG,BANK,PLAN, *, native_priority=False):
 from kohakumoss.training.knobs import check
 k=check(CFG.copy())
 if (len(PLAN)!=k['STEPS'] or [row['update'] for row in PLAN]!=list(range(1,k['STEPS']+1))
     or k['INIT_FROM']):
  raise ValueError('The signed recipe requires one ordered plan row per update and does not accept INIT_FROM')
 split=bool(k.get('CAPTION_PRIORITY_SCHEDULE'))
 if split and k.get('CAPTION_PRIORITY_TRIGGER'):
  raise ValueError('Scheduled updates do not yet support a separate caption-priority trigger')
 if k.get('STATIC_NOISE_FILE') and any(row['signed_negative'] for row in PLAN):
  raise ValueError('Signed Loss uses matched per-update noise; do not use a static noise file')
 for n,slot in enumerate(PLAN):
  if not ((split and not native_priority) or slot['name_only'] or slot['signed_negative']):
   continue
  row=BANK.get(slot['stem'])
  if row is None:
   raise ValueError(f"No verified captions for {slot['stem']}")
  if slot['name_only']:
   choose(row,n,True)
  elif split and not native_priority:
   if not all(choose(row,n)[key] for key in ('full','condensed','tags')):
    raise ValueError(f"Caption split is incomplete for {slot['stem']}")
  elif not row.get("master", "").strip():
   raise ValueError(f"No full training caption for signed update {slot['update']} ({slot['stem']})")
 print(f"Verified {len(PLAN)} routes, including {sum(bool(x['name_only']) for x in PLAN)} name-only "
       f"and {sum(bool(x['signed_negative']) for x in PLAN)} signed slots.",flush=True)
def guard_run_directory(run_dir, resume, *, claimed_job=False):
 # Existing job directories may contain worker logs or an online cache before launch.
 if not run_dir.exists():
  return
 if not claimed_job or run_dir.is_symlink() or getattr(run_dir,'is_junction',lambda:False)():
  raise ValueError('Refusing to overwrite an existing run')
 checkpoints=run_dir/'checkpoints'
 if resume and Path(resume).resolve().parent==checkpoints.resolve():
  return
 if checkpoints.exists() or any(run_dir.glob('*.safetensors')):
  raise ValueError('This job already has training output; choose its verified checkpoint to resume')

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

def run(CFG,BANK,PLAN,plan_path,dataset,mask_cache,target_manifest, *, coefficient=SIGNED_COEFFICIENT,
        native_priority=False, mask_strength=SUBJECT_BOOST_STRENGTH, claimed_job=False):
 from PIL import Image
 import torch
 from kohakumoss.training import entry
 from kohakumoss.training.step import TrainStep,DeviceBatcher
 from kohakumoss.types.step import StepOut
 from kohakumoss_data.dataset import MossDataset
 from signed_step_inputs import make_target_fill,matched_noise,fingerprint
 from subject_boost_runtime import subject_boost_context, validate_subject_boost_config
 c=CFG.copy()
 validate_subject_boost_config(c,dataset)
 identity_hash=input_identity(c,BANK,PLAN,dataset,plan_path,mask_cache,target_manifest)
 start=resume_offset(c,len(PLAN),identity_hash)
 run_dir=Path(c['OUTPUT_DIR']).resolve()/c['RUN_NAME']
 guard_run_directory(run_dir, c.get('RESUME'), claimed_job=claimed_job)
 require_free_space(run_dir.parent,'scheduled_training')
 negs={k-1:v for k,v in resolve_targets(CFG,BANK,PLAN,target_manifest,coefficient).items()}
 for img in set(negs.values()):
  with Image.open(img) as image:
   if image.format!='PNG':raise ValueError('Expected a PNG target')
   image.verify()
 materialize,device_batch,call,composite,extras,recipe,noise=(
  MossDataset.materialize,DeviceBatcher.__call__,TrainStep.__call__,TrainStep._composite,
  TrainStep.priority_losses,TrainStep.contrast_recipe,TrainStep.noise)
 audit=(run_dir.parent/(c['RUN_NAME']+'-routing.jsonl') if not claimed_job
        else run_dir.parent/'.kohaku-scheduled'/c['RUN_NAME']/f'routing-from-{start:08}.jsonl')
 if audit.exists() and not claimed_job:raise ValueError('Refusing to overwrite routing audit')
 if claimed_job and audit.exists():
  from uuid import uuid4
  audit=audit.with_stem(audit.stem+'-'+uuid4().hex)
 def record(d):
  with audit.open('a',encoding='utf-8') as fp:fp.write(json.dumps(d)+'\n')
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
 def to_device(self,hb):
  db=device_batch(self,hb);aux=getattr(hb,'generated_aux',None)
  db.generated_aux=device_batch(self,aux) if aux is not None else None
  return db
 def lock_noise(self,batch,step):
  if step not in negs:return noise(self,batch,step)
  proof={}
  p=matched_noise(self,noise,batch,step,proof)
  proof['sigma']=fingerprint(p.sigma);self._myth_pos_noise=(step,proof)
  return p
 def invoke(self,batch,denom,step=0):
  if PLAN[step]['name_only']:
   batch.character_views=[]
   batch._thm_subject_views=[]
  out=call_caption_route(call,self,batch,denom,step,name_only=PLAN[step]["name_only"])
  self._myth_neg=(batch.generated_aux,step) if getattr(batch,'generated_aux',None) is not None else None
  q=PLAN[step]
  record(dict(update=step+1,stem=q['stem'],name_only=q['name_only'],signed=step in negs,kind='route'))
  return out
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
 def only(self,batch,p,denom,step):
  if not PLAN[step]['name_only']:return composite(self,batch,p,denom,step)
  self._priority_state=None
  assert not getattr(batch,'character_views',()) and p.mask is None and p.reference_latents is None
  with self.autocast():prediction=self._predict(p)
  loss=self.loss(prediction,p,denom)
  assert math.isfinite(float(loss.detach()))
  return StepOut(loss,denom,{'loss_task':loss.detach(),'sigma_mean':p.sigma.mean()})
 def identity(self):
  return (recipe(self) or {})|{'lovecraft_subject_schedule':sha(plan_path), RESUME_KEY:identity_hash,
          'signed_targets_manifest':sha(target_manifest) if target_manifest is not None else None,
          'caption_mapping':('full 40; rotate action/scene 20; rotate form/mode 40; verified name-only slots' if c.get('CAPTION_PRIORITY_SCHEDULE') else 'native ordinary captions; exact captions for scheduled slots')}
 MossDataset.materialize,DeviceBatcher.__call__,TrainStep.__call__,TrainStep._composite,TrainStep.priority_losses,TrainStep.contrast_recipe,TrainStep.noise=materialized,to_device,invoke,only,more,identity,lock_noise
 try:
  ctx=subject_boost_context(mask_cache,dataset,strength=mask_strength) if mask_cache is not None else nullcontext()
  with ctx:state=entry.run(c)
 finally:MossDataset.materialize,DeviceBatcher.__call__,TrainStep.__call__,TrainStep._composite,TrainStep.priority_losses,TrainStep.contrast_recipe,TrainStep.noise=materialize,device_batch,call,composite,extras,recipe,noise
 assert state.step==state.samples==len(PLAN)
 cp=run_dir/'checkpoints'/f'step_{len(PLAN):08d}'
 assert (cp/'trainable.safetensors').is_file()
 summary=audit_summary(list(map(json.loads,audit.read_text().splitlines())),PLAN,start)
 print('TRAINING_VERIFIED',cp,dict(summary),flush=True)

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 for key in ('config','caption-bank','plan'):
  parser.add_argument('--'+key,type=Path,required=True)
 targets=parser.add_mutually_exclusive_group()
 targets.add_argument('--target-manifest',type=Path,help='Use a verified frozen-target bank')
 targets.add_argument('--prepare-targets',type=Path,metavar='OUTPUT_DIR',help='Render missing frozen targets automatically with --start')
 parser.add_argument('--coefficient',type=float,default=SIGNED_COEFFICIENT)
 parser.add_argument('--target-width',type=int,default=SIGNED_TARGET_WIDTH)
 parser.add_argument('--target-seed',type=int,default=SIGNED_TARGET_SEED)
 masks=parser.add_mutually_exclusive_group()
 masks.add_argument('--mask-manifest',type=Path,help='An already verified automatic Subject Boost cache')
 masks.add_argument('--prepare-masks',type=Path,metavar='OUTPUT_DIR',
                    help='Prepare named masks automatically for an explicit --start')
 parser.add_argument('--start',action='store_true',help='Start training; default only verifies inputs')
 a=parser.parse_args()
 try:
  execute(a)
 except ValueError as exc:
  parser.error(str(exc))


def execute(a, progress=None):
 """Run the same signed workflow from a CLI or an already claimed local job."""
 coefficient=getattr(a,'coefficient',SIGNED_COEFFICIENT)
 if type(coefficient) not in (int,float) or not math.isfinite(coefficient) or not -1 <= coefficient < 0:
  raise ValueError('Signed Loss coefficient must be at least -1 and below 0')
 cfg,plan=read(a.config),read(a.plan)
 signed=any(row['signed_negative'] for row in plan)
 if signed != (a.target_manifest is not None or a.prepare_targets is not None):
  raise ValueError('Provide signed targets only when the plan contains signed updates')
 if not signed and not any(row['name_only'] for row in plan):
  raise ValueError('Choose at least one name-only or signed update')
 bank={p.stem:read(p) for p in a.caption_bank.glob('*.json')}
 dataset=Path(cfg['DATASETS'][0]['path']).resolve(strict=True)
 preflight(cfg,bank,plan,native_priority=getattr(a,"native_priority",False))
 from subject_boost_runtime import load_subject_boost_manifest, validate_subject_boost_config
 validate_subject_boost_config(cfg,dataset)
 if not a.start and (a.prepare_targets or a.prepare_masks):
  raise ValueError('Automatic preparation requires --start; validation alone needs saved manifests')
 if cfg.get('RESUME') and (a.prepare_masks or a.prepare_targets):
  raise ValueError('Signed resume requires the original verified mask and target manifests')
 if a.start:
  output=Path(cfg['OUTPUT_DIR']).resolve()
  run_name=cfg['RUN_NAME']
  if not isinstance(run_name,str) or not run_name or run_name in ('.','..') or Path(run_name).name!=run_name or ':' in run_name:
   raise ValueError('Run name must be a plain directory name')
  guard_run_directory(output/run_name, cfg.get('RESUME'), claimed_job=getattr(a,'claimed_job',False))
  output.mkdir(parents=True,exist_ok=True)
  require_free_space(output,'scheduled_training')
 if a.prepare_targets:
  render_root=a.prepare_targets.resolve()
  env=os.environ.copy()
  for key in ('TEMP','TMP','TMPDIR','HF_HOME','HF_HUB_CACHE','CUDA_CACHE_PATH','TORCH_HOME','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','XDG_CACHE_HOME','NUMBA_CACHE_DIR'):
   cache=render_root.parent/'signed-runtime'/key
   cache.mkdir(parents=True,exist_ok=True)
   env[key]=str(cache)
  subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('prepare_signed_targets.py')),
      '--config',str((getattr(a,'render_config',None) or a.config).resolve()),'--plan',str(a.plan.resolve()),
      '--caption-bank',str(a.caption_bank.resolve()),'--output',str(render_root),
      '--width',str(a.target_width),'--seed',str(a.target_seed),'--coefficient',str(coefficient)],env=env,check=True)
  a.target_manifest=render_root/'manifest.json'
 if a.prepare_masks:
  if not a.start:raise ValueError('--prepare-masks requires --start; use a cached manifest for validation only')
  resolve_targets(cfg,bank,plan,a.target_manifest,coefficient)
  from subject_boost_job import prepare
  class ConsoleProgress:
   def update(self,**state):print(state.get('info',''),flush=True)
   def flags(self):return False,False
  a.mask_manifest=prepare(dict(dataset=str(dataset),caption_ext='txt',strength=SUBJECT_BOOST_STRENGTH),
                          a.prepare_masks.resolve(),progress if progress is not None else ConsoleProgress())
  if not a.mask_manifest:raise ValueError('No named training images available for Subject Boost')
 rows={}
 if a.mask_manifest is not None:
  rows,_=load_subject_boost_manifest(a.mask_manifest,dataset)
  if not any(rows.values()):raise ValueError('No subject masks passed review')
  print(f'Verified mask manifest: {a.mask_manifest.resolve()}',flush=True)
 else:
  print('No Subject Boost mask manifest is in use.',flush=True)
 if a.target_manifest is not None:
  print(f'Signed target manifest: {a.target_manifest.resolve()}',flush=True)
  if progress is not None:
   progress.update(info="Verified signed targets; loading the training model")
 if a.start:
  if progress is not None and any(progress.flags()):
   from core.runner import RequestedStop
   raise RequestedStop(Path(cfg['RESUME']) if cfg.get('RESUME') else None)
  run(cfg,bank,plan,a.plan,dataset,a.mask_manifest,a.target_manifest,coefficient=coefficient,
      native_priority=getattr(a,"native_priority",False), mask_strength=getattr(a,"mask_strength",SUBJECT_BOOST_STRENGTH),
      claimed_job=getattr(a,"claimed_job",False))
  return
 else:
  targets=resolve_targets(cfg,bank,plan,a.target_manifest,coefficient)
  resume_offset(cfg,len(plan),input_identity(cfg,bank,plan,dataset,a.plan,a.mask_manifest,a.target_manifest))
  print(f"Verified {len(targets)} signed slots and {sum(bool(r) for r in rows.values())} approved masks. Training not started.")

if __name__=='__main__':
 main()
