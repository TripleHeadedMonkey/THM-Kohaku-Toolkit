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
        from engines.accelerator_location import visible_worker_device, require_supported_xpu
        kind, index = visible_worker_device([gpu], device_count)
        if result['compat'].get('arc_xpu_full'):
            if kind != 'xpu':
                raise ValueError('Intel Full Model smoke test requires the Intel XPU runtime')
            from engines.arc_full_probe import require_arc_device
            require_arc_device(index)
        if kind == 'xpu':
            require_supported_xpu(result['draft'], result['compat'])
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
    elif check.get('model_assets_pending'):
        result['model_assets_pending']=check['model_assets_pending']
    else:
        result['native_validated']=True
    return result


def model_asset_check(payload):
    from engines.moss_starter_assets import asset_plan, browse_existing
    result = inspect_job(payload)
    if not result.get('ready'):
        return {'ready': False, 'errors': result.get('errors', [])}
    plan = asset_plan(result['draft'], result['compat'])
    missing = plan[1] if plan is not None else []
    return {'ready': True, 'missing': missing,
            'browse': {asset['knob']: browse_existing(plan[2], asset['knob']) for asset in missing}}



def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--native-gpu',type=int,help='Also validate on this visible GPU in the selected worker runtime, without loading weights')
    p.add_argument('--asset-plan-only',action='store_true',help='Report missing supported model files without downloading or loading weights')
    a=p.parse_args()
    try:
        payload=json.load(sys.stdin)
        # A local native package may emit startup diagnostics. Keep stdout JSON-only.
        with redirect_stdout(sys.stderr):
            result=model_asset_check(payload) if a.asset_plan_only else inspect_input(payload,a.native_gpu)
    except (ValueError,TypeError,OSError) as exc:
        result={'draft':{},'errors':[str(exc)],'ready':False,'note':'Invalid job input.'}
    print(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    main()
