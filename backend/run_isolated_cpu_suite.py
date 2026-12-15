"""Run both script-style and function-style tests without touching a live queue."""
import argparse
import inspect
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
CASE=re.compile(r'test_[a-z0-9_]+\.py\Z')
LABEL=re.compile(r'[A-Za-z0-9_-]{1,64}\Z')
SKIP={'test_queue_cancel_api.py'}


def case(name):
    if not CASE.fullmatch(name) or name in SKIP:
        raise ValueError('Test is outside the isolated CPU suite')
    path=(HERE/name).resolve(strict=True)
    if path.parent!=HERE:
        raise ValueError('Test resolves outside the project backend')
    namespace=runpy.run_path(str(path),run_name='kohaku_isolated_test')
    invoked=[]
    fn=namespace.get('main')
    if callable(fn):
        if fn() not in (None,0):
            raise ValueError('Main returned a failure status')
        invoked.append('main')
    for fn_name,fn in sorted(namespace.items()):
        if not isinstance(fn_name,str) or not fn_name.startswith('test_') or not callable(fn):
            continue
        # No fixture injection is inferred; fail visibly if a future test needs it.
        if inspect.signature(fn).parameters:
            raise ValueError(f'{fn_name} expects an unsupported test fixture argument')
        fn()
        invoked.append(fn_name)
    if not invoked:
        raise ValueError(f'{name}: no test function or script main ran')
    return invoked


def run(scratch,label,names,timeout):
    if not LABEL.fullmatch(label):
        raise ValueError('Suite label must be a simple name')
    root=scratch/label
    root.mkdir(exist_ok=False)
    tmp=root/'tmp'
    tmp.mkdir()
    e={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
       'TMP':str(tmp),'TEMP':str(tmp),'PYTHONDONTWRITEBYTECODE':'1','PYTHONIOENCODING':'utf-8',
       'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HOME':str(root/'hf_cache'),
       'TORCH_HOME':str(root/'torch_cache'),'TORCHINDUCTOR_CACHE_DIR':str(root/'inductor')}
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)
    outcomes={}
    for name in names:
        if not CASE.fullmatch(name) or name in SKIP:
            raise ValueError(f'Test is outside the isolated CPU suite: {name}')
        start=time.monotonic()
        try:
            result=subprocess.run([sys.executable,'-B',__file__,'--case',name],env=e,capture_output=True,
                                  creationflags=flags,timeout=timeout)
            output=result.stdout+result.stderr
            code=result.returncode
        except subprocess.TimeoutExpired as exc:
            output=(exc.stdout or b'')+(exc.stderr or b'')
            code='timeout'
        (root/f'{Path(name).stem}.log').write_bytes(output)
        selectors=[line for line in output.decode('utf-8',errors='replace').splitlines()
                   if line.startswith('CPU_CASE_RESULT=')]
        tests=json.loads(selectors[-1].split('=',1)[1]) if selectors and code==0 else []
        outcomes[name]={'exit':code,'seconds':round(time.monotonic()-start,2),'invoked':tests}
        (root/'summary.json').write_text(json.dumps(outcomes,indent=2),encoding='utf-8')
        if code!=0:
            print(f'{name}: {code}',flush=True)
    executed=sum(len(r['invoked']) for r in outcomes.values())
    failures=sum(r['exit']!=0 for r in outcomes.values())
    (root/'complete.json').write_text(json.dumps({'modules':len(outcomes),'entrypoints':executed,
        'failed_modules':failures,'excluded':sorted(SKIP),'complete':True}),encoding='utf-8')
    print(f'{len(outcomes)} modules, {executed} completed entrypoints, excluded live API test',flush=True)
    return int(bool(failures))


def main():
    if len(sys.argv)==3 and sys.argv[1]=='--case':
        print('CPU_CASE_RESULT='+json.dumps(case(sys.argv[2])),flush=True)
        return 0
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scratch',type=Path,required=True)
    p.add_argument('--label',required=True)
    p.add_argument('--test',action='append')
    p.add_argument('--timeout',type=int,default=60)
    a=p.parse_args()
    if not 1<=a.timeout<=300:
        p.error('Set a timeout between one and 300 seconds')
    names=a.test or sorted(p.name for p in HERE.glob('test_*.py') if p.name not in SKIP)
    try: return run(a.scratch.resolve(strict=True),a.label,names,a.timeout)
    except (OSError,ValueError) as exc: p.exit(1,f'{exc}\n')


if __name__=='__main__':
    raise SystemExit(main())
