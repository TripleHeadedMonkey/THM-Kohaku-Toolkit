from types import SimpleNamespace

from kohakumoss.training.callbacks.runner import CallbackRunner
from skins.aitk_outputs import preview
from skins.preview_schedule import minimum_periodic_step
from aitk_bridge import UnsupportedSettings


def main():
    fired=[]
    callback=SimpleNamespace(every=2,at_start=True,on_step_end=minimum_periodic_step(
        lambda state,out: fired.append((state.step,out is None)),3))
    runner=CallbackRunner([callback],last=7)
    runner.start(SimpleNamespace(step=0))
    for step in range(1,8):
        runner.run(SimpleNamespace(step=step),object())
    assert fired==[(0,True),(4,False),(6,False)]
    callback.on_step_end(SimpleNamespace(step=2),None)
    assert fired[-1]==(2,True)
    arguments={'sample_every':2,'width':128,'height':128,'seed':2,'samples':[{'prompt':'test'}],
               'sample_steps':4,'sample_start_step':3}
    assert preview(arguments)['SAMPLE_EVERY']==2
    for bad in (-1,True,'3'):
        try: preview({**arguments,'sample_start_step':bad})
        except UnsupportedSettings: pass
        else: raise AssertionError(f'Unsupported preview start: {bad}')
    print('Periodic preview threshold keeps baseline and cadence and does not force final previews')


if __name__=='__main__':
    main()
