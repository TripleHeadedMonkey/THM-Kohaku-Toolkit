"""Replay a small synthetic compatibility fixture in an independent project scratch."""
import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

from aitk_bridge import inspect_job
from smoke_boundary import arm_pause, disarm_pause
from ui_launcher import launch

NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z')
GPU = re.compile(r'GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}\Z')


def beneath(path, root, label):
    candidate = Path(path).resolve(strict=True)
    if candidate == root or root not in candidate.parents:
        raise ValueError(f'{label} must be inside the explicit fixture scratch root')
    return candidate


def prepare(job, scratch, label, max_steps):
    if not NAME.fullmatch(label):
        raise ValueError('Run label must be a short simple directory name')
    config = job['config']
    if len(config['process']) != 1:
        raise ValueError('Expected exactly one trainer process')
    process = config['process'][0]
    steps = process['train']['steps']
    if type(steps) is not int or not 1 <= steps <= max_steps:
        raise ValueError(f'Fixture steps must be between 1 and {max_steps}')
    for dataset in process['datasets']:
        source=beneath(dataset.get('dataset_path') or dataset.get('folder_path'),scratch,'Dataset')
        if dataset.get('mask_path'):
            beneath(dataset['mask_path'], scratch, 'External mask')
        trigger_file=dataset.get('random_triggers')
        if isinstance(trigger_file,str) and trigger_file:
            beneath(trigger_file,scratch,'Random trigger file')
        if source.suffix.lower()=='.jsonl':
            raise ValueError('Use a synthetic folder fixture; JSONL may reference external images')
        if source.suffix.lower()=='.json':
            rows=json.loads(source.read_text(encoding='utf-8-sig'))
            if not isinstance(rows,dict):
                raise ValueError('The fixture image manifest must be keyed by path')
            for ref in rows:
                beneath(source.parent/ref,scratch,'Manifest image')
    from kohakumoss.training.edit_mode.aitk_controls import ordered_control_folders
    for dataset in process['datasets']:
        for folder in ordered_control_folders(dataset):
            beneath(folder,scratch,'Official edit control folder')
    warm_start=(process.get('network') or {}).get('pretrained_lora_path')
    if warm_start:
        beneath(warm_start,scratch,'Pretrained synthetic adapter')
    for reference in process.get('kohaku_options', {}).get('EDIT_SAMPLE_IMAGES', []):
        beneath(reference, scratch, 'Edit preview reference')
    validation=process['train'].get('validation_config')
    if validation:
        for item in validation.get('validation_items',[]):
            beneath(item['image_path'],scratch,'Held-out image')
    run = scratch/label
    if run.exists():
        raise ValueError('Fixture output already exists; choose a new label')
    config['name'] = 'smoke_run'
    process['training_folder'] = str(run)
    plan = inspect_job(job)
    if not plan['ready']:
        raise ValueError('; '.join(plan['errors']))
    first=(plan['compat'].get('first_preview') or {}).get('settings',{})
    for collection in (plan['compat'].get('official_moss_edit_preview', []),
                       first.get('official_edit_references', [])):
        for row in collection:
            for ref in row:
                beneath(ref,scratch,'Official edit preview reference')
    return run, steps


def scoped_settings(job):
    plan = inspect_job(job)
    if plan['ready']:
        settings = plan['draft']
        settings['CACHE_DIR'] = str(Path(settings['OUTPUT_DIR'])/settings['RUN_NAME']/'cache')
    return plan


def selected_environment(uuid):
    if not isinstance(uuid,str) or not GPU.fullmatch(uuid):
        raise ValueError('Use the full NVIDIA GPU UUID to intentionally select a device')
    return {**os.environ,'CUDA_VISIBLE_DEVICES':uuid,'OMP_NUM_THREADS':'4',
            'PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}


def native_preflight(job):
    plan=scoped_settings(job)
    if not plan['ready']:
        return {'ok':False,'errors':plan['errors']}
    from engines.kohaku import KohakuMossEngine
    return KohakuMossEngine().preflight({'settings':plan['draft'],'compat':plan['compat']})


def run_preflight(job, scratch, uuid):
    env=selected_environment(uuid)
    # Keep dependency temporary files out of the project and the system drive.
    env.update(TMP=str(scratch),TEMP=str(scratch))
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)
    p=subprocess.run([sys.executable,'-B',__file__,'--preflight-child'],input=json.dumps(job),
                     encoding='utf-8',env=env,creationflags=flags)
    return p.returncode


def read_status(db):
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute("SELECT status, step, info FROM Job WHERE id='smoke'").fetchone()


def patch_resume_job(job,resume_lr,resume_preview_prompt,resume_controls=None):
    process=job['config']['process'][0]
    if resume_lr is not None:
        process.setdefault('kohaku_options',{})['RESUME_LR_OVERRIDE']=resume_lr
    if resume_controls:
        next_options=process.setdefault('kohaku_options',{})
        next_options['RESUME_CONTROL_CHANGES']=list(resume_controls)
        for key,value in resume_controls.items():
            process['train'][{'grad_clip':'max_grad_norm','loss_cap':'max_loss'}[key]]=value
    if resume_preview_prompt is not None:
        rows=(process.get('sample') or {}).get('samples') or []
        if not rows:
            raise ValueError('A resume preview edit needs at least one original sample row')
        rows[0]['prompt']=resume_preview_prompt


def start(run, job, uuid, steps, pause_step, resume_lr=None,resume_preview_prompt=None,resume_controls=None):
    run.mkdir(exist_ok=False)
    temp=run/'tmp'
    temp.mkdir()
    (run/'job.json').write_text(json.dumps(job,indent=2),encoding='utf-8')
    (run/'.kohaku-parity-smoke').write_text(str(run),encoding='utf-8')
    db=run/'fixture.sqlite'
    with closing(sqlite3.connect(db)) as conn,conn:
        conn.execute('CREATE TABLE Job (id TEXT PRIMARY KEY,job_config TEXT,gpu_ids TEXT,status TEXT,stop INTEGER,return_to_queue INTEGER,step INTEGER,info TEXT,speed_string TEXT)')
        conn.execute('INSERT INTO Job VALUES (?,?,?,?,?,?,?,?,?)',('smoke',json.dumps(job),'0','running',0,0,0,'',''))
    env=selected_environment(uuid)
    env.update(TMP=str(temp),TEMP=str(temp),HF_HOME=str(run/'hf_cache'),TORCH_HOME=str(run/'torch_cache'),
               TRITON_CACHE_DIR=str(run/'triton_cache'),TORCHINDUCTOR_CACHE_DIR=str(run/'inductor_cache'))
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)
    phases=[('train','completed',steps)] if pause_step is None else [
        ('pause','stopped',pause_step),('resume','completed',steps)]
    if pause_step is not None:
        arm_pause(db,pause_step)
    for phase,wanted,step in phases:
        with (run/f'{phase}.log').open('w',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,'-B',__file__,'--child',str(db)],env=env,
                stdout=log,stderr=subprocess.STDOUT,creationflags=flags)
        state=read_status(db)
        print(json.dumps({'phase':phase,'returncode':result.returncode,'status':state}),flush=True)
        if result.returncode or state[:2]!=(wanted,step):
            return 1
        if phase=='pause':
            disarm_pause(db)
            with closing(sqlite3.connect(db)) as conn,conn:
                if resume_lr is None and resume_preview_prompt is None and not resume_controls:
                    conn.execute("UPDATE Job SET status='running' WHERE id='smoke'")
                else:
                    patch_resume_job(job,resume_lr,resume_preview_prompt,resume_controls)
                    conn.execute("UPDATE Job SET status='running', job_config=? WHERE id='smoke'",(json.dumps(job),))
                    (run/'resume_job.json').write_text(json.dumps(job,indent=2),encoding='utf-8')
    return 0


def main():
    if sys.argv[1:]==['--preflight-child']:
        result=native_preflight(json.load(sys.stdin))
        print(json.dumps({'phase':'native-preflight',**result}),flush=True)
        return 0 if result['ok'] else 1
    if len(sys.argv)==3 and sys.argv[1]=='--child':
        db=Path(sys.argv[2]).resolve(strict=True)
        marker=db.parent/'.kohaku-parity-smoke'
        if db.name!='fixture.sqlite' or not marker.is_file() or marker.read_text(encoding='utf-8')!=str(db.parent):
            raise SystemExit('Child may only open a marked harness database')
        def child_settings(job):
            settings=scoped_settings(job)
            if settings['ready'] and Path(settings['draft']['OUTPUT_DIR']).resolve()!=db.parent:
                raise ValueError('Child fixture output does not match its own directory')
            return settings
        return 0 if launch(db,'smoke',inspector=child_settings) else 1
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fixture',type=Path)
    p.add_argument('--scratch',type=Path,required=True)
    p.add_argument('--label',required=True)
    p.add_argument('--gpu-uuid')
    p.add_argument('--max-steps',type=int,default=12)
    p.add_argument('--pause-step',type=int)
    p.add_argument('--resume-lr',type=float,help='Set a positive LR override after the private checkpointed pause')
    p.add_argument('--resume-preview-prompt',help='Edit the first preview prompt at the private checkpointed pause')
    p.add_argument('--resume-grad-clip',type=float,help='Change gradient clipping at the private checkpoint')
    p.add_argument('--resume-loss-cap',type=float,help='Change maximum loss at the private checkpoint')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--dry-run',action='store_true',help='Validate translation, without loading Kohaku')
    mode.add_argument('--native-preflight',action='store_true',help='Also validate native knobs without creating a run or loading model weights')
    a=p.parse_args()
    try:
        scratch=a.scratch.resolve(strict=True)
        if not scratch.is_dir():
            raise ValueError('Scratch root must be an existing directory')
        fixture=beneath(a.fixture,scratch,'Job fixture')
        job=json.loads(fixture.read_text(encoding='utf-8'))
        run,steps=prepare(job,scratch,a.label,a.max_steps)
        if a.pause_step is not None and not 0<a.pause_step<steps:
            raise ValueError('Pause step must precede the final update')
        if a.resume_lr is not None or a.resume_preview_prompt is not None:
            from copy import deepcopy
            if a.pause_step is None or (a.resume_lr is not None and (not math.isfinite(a.resume_lr) or a.resume_lr<=0)):
                raise ValueError('Resume edits need a pause step; LR must be finite and positive')
            planned=deepcopy(job)
            patch_resume_job(planned,a.resume_lr,a.resume_preview_prompt)
            inspection=inspect_job(planned)
            if not inspection['ready']:
                raise ValueError('; '.join(inspection['errors']))
        if a.dry_run:
            print(json.dumps({'ready':True,'steps':steps,'output':str(run)}))
            return 0
        selected_environment(a.gpu_uuid)
        if a.native_preflight:
            return run_preflight(job,scratch,a.gpu_uuid)
        controls={k:v for k,v in {'grad_clip':a.resume_grad_clip,'loss_cap':a.resume_loss_cap}.items() if v is not None}
        if controls and (a.pause_step is None or any(not math.isfinite(v) or v<=0 for v in controls.values())):
            raise ValueError('Checkpoint control tests need a real pause and positive finite values')
        return start(run,job,a.gpu_uuid,steps,a.pause_step,a.resume_lr,a.resume_preview_prompt,controls)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        p.exit(1,f'{exc}\n')


if __name__=='__main__':
    raise SystemExit(main())
