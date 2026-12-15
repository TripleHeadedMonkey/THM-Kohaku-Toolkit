"""Inspect a job and optionally preflight native settings. Never launch or queue."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import json
import sys

from aitk_bridge import inspect_job


def inspect_input(payload,gpu=None,engine_factory=None,device_count=None):
    result=inspect_job(payload)
    if gpu is None:
        return result
    result['native_validated']=False
    if not result['ready']:
        return result
    try:
        from engines.cuda_location import visible_cuda_device
        visible_cuda_device([gpu],device_count)
        if engine_factory is None:
            from engines.kohaku import KohakuMossEngine
            engine_factory=KohakuMossEngine
        check=engine_factory().preflight({'settings':{**result['draft'],'DEVICES':[gpu]},
                                          'compat':result['compat']})
    except (ValueError,RuntimeError,ImportError,TypeError,OSError) as exc:
        check={'ok':False,'errors':[str(exc)]}
    if not check['ok']:
        result['ready']=False
        result['errors'].extend(f'Native preflight: {e}' for e in check['errors'])
    else:
        result['native_validated']=True
    return result


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--native-gpu',type=int,help='Also validate on this visible CUDA device, without loading model weights')
    a=p.parse_args()
    try:
        payload=json.load(sys.stdin)
        # A local native package may emit startup diagnostics. Keep stdout JSON-only.
        with redirect_stdout(sys.stderr):
            result=inspect_input(payload,a.native_gpu)
    except (ValueError,TypeError) as exc:
        result={'draft':{},'errors':[str(exc)],'ready':False,'note':'Invalid job input.'}
    print(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    main()
