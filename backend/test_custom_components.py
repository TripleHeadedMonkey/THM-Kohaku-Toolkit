import copy
import io
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

from custom_components import catalog, custom_settings, read_component
from skins.aitk_errors import UnsupportedSettings

HERE = Path(__file__).resolve().parents[1]
EXAMPLES = HERE / "examples" / "custom_components"


def assert_rejected(fn):
    try:
        fn()
    except UnsupportedSettings:
        return
    raise AssertionError("invalid custom component accepted")


def main():
    # Installed files are copied into isolated host storage, not the real app folder.
    with TemporaryDirectory(prefix="thm-components-") as folder:
        root=Path(folder)/"custom_components"
        shutil.copytree(EXAMPLES,root)
        with patch.dict(os.environ, {"KOHAKU_CUSTOM_COMPONENTS":str(root)}):
            result=catalog()
            assert not result["errors"]
            assert {(s["kind"],s["name"]) for s in result["components"]}=={
                ("optimizer","custom_native_adamw"),("scheduler","custom_linear"),
                ("timestep","custom_native_uniform"),("weighting","custom_sigma_blend"),("loss","custom_native_huber")}
            assert_rejected(lambda: read_component("optimizer","../not_allowed"))
            assert_rejected(lambda: custom_settings("optimizer","custom_native_adamw",{"amsgrad":1}))
            assert_rejected(lambda: custom_settings("scheduler","custom_linear",{"start_factor":2}))
            assert_rejected(lambda: custom_settings("optimizer","custom_native_adamw",{"fused":True}))
            marker=root/"probe.txt"
            src=root/"optimizers"/"custom_native_adamw"/"implementation.py"
            original=src.read_bytes()
            src.write_bytes(original+("\nfrom pathlib import Path\nPath("+repr(str(marker))+").write_text('loaded')\n").encode())
            assert catalog()["components"] and not marker.exists(), "discovery executed the implementation"
            # Loading and state continuation use the real native registries, not mocks.
            import torch
            from aitk_bridge import translate_train
            from custom_component_runtime import register_selected
            from kohakumoss.training.optim.optimizers.factory import OPTIMIZERS
            from kohakumoss.training.optim.optimizers.kwargs import kwargs_problems
            from kohakumoss.training.optim.schedule import build_schedule
            train={"batch_size":1,"steps":3,"train_unet":True,"noise_scheduler":"flowmatch",
                   "optimizer":"custom_native_adamw","optimizer_params":{"amsgrad":True,"weight_decay":0},
                   "lr":.01,"timestep_type":"linear","content_or_style":"balanced",
                   "lr_scheduler":"custom_linear","lr_scheduler_params":{"start_factor":.5,"end_factor":1.0}}
            train.update(timestep_type="custom_native_uniform",timestep_component_params={"low":.05,"high":.95,"shift":1.},
                         weighting_component="custom_sigma_blend",weighting_component_params={"strength":.5},
                         loss_type="custom_native_huber",loss_component_params={"delta":.5})
            # Each extension must also be valid alone; no hidden companion choice.
            basic={**train,"optimizer":"adamw","optimizer_params":{},"lr_scheduler":"constant","lr_scheduler_params":{},
                   "timestep_type":"linear","timestep_component_params":{},"weighting_component":None,
                   "weighting_component_params":{},"loss_type":"mse","loss_component_params":{}}
            for field,params in (("optimizer","optimizer_params"),("lr_scheduler","lr_scheduler_params"),
                                 ("timestep_type","timestep_component_params"),("weighting_component","weighting_component_params"),
                                 ("loss_type","loss_component_params")):
                single=translate_train({**basic,field:train[field],params:train[params]})
                assert single
            settings=translate_train(train)
            from kohakumoss.diffusion.timestep import TIMESTEPS
            from kohakumoss.diffusion.objective import LOSSES, WEIGHTINGS
            from kohakumoss_common.registry import build
            invalid=copy.deepcopy(settings)
            invalid["TIMESTEP_KWARGS"].update(low=.9,high=.1)
            assert_rejected(lambda:register_selected(invalid))
            register_selected(settings)
            sampler=build({"name":settings["TIMESTEP"],**settings["TIMESTEP_KWARGS"]},TIMESTEPS)
            sampler_rng=torch.Generator().manual_seed(12)
            sigma=sampler.sample(4,sampler_rng,0)
            assert ((sigma>=.05)&(sigma<=.95)).all()
            state=sampler_rng.get_state()
            actual=sampler.sample(4,sampler_rng,1)
            new_rng=torch.Generator().set_state(state)
            assert torch.equal(actual,sampler.sample(4,new_rng,1))
            weighting=build(settings["WEIGHTING"],WEIGHTINGS)
            w=weighting(sigma,torch.ones_like(sigma))
            assert torch.allclose(w,.5+.5*sigma.square())
            loss=build({"name":settings["LOSS"],"masked":False,**settings["LOSS_KWARGS"]},LOSSES,token_mse=None)
            pred=torch.tensor([[1.,2.],[.1,.2],[.3,.4],[.5,.6]],requires_grad=True)
            target=torch.zeros_like(pred)
            value=loss(pred,target,torch.arange(4),w,None)
            value.backward()
            assert pred.grad is not None and torch.isfinite(pred.grad).all() and pred.grad.abs().sum()>0
            print("Native timestep RNG continuation, loss gradients and weighting passed")
            assert marker.exists(), "selected component did not load"
            assert not kwargs_problems(settings)
            def make(v):
                p=torch.nn.Parameter(torch.tensor(v))
                opt=OPTIMIZERS.get(settings["OPTIMIZER"])([{"params":[p]}],torch.device("cpu"),
                    settings["LR"],settings["BETAS"],settings["EPS"],**settings["OPTIMIZER_KWARGS"])
                sched=build_schedule(opt,settings["SCHEDULE"],settings["STEPS"])
                return p,opt,sched
            def step(p,o,s):
                o.zero_grad()
                (p.square().sum()).backward()
                o.step()
                s.step()
            p,opt,sched=make([1.,-2.])
            step(p,opt,sched)
            saved=io.BytesIO()
            torch.save((p.detach().clone(),opt.state_dict(),sched.state_dict()),saved)
            saved.seek(0)
            frozen,osd,ssd=torch.load(saved,weights_only=True)
            step(p,opt,sched)
            q,qo,qs=make(frozen.tolist())
            qo.load_state_dict(osd)
            qs.load_state_dict(ssd)
            step(q,qo,qs)
            assert torch.equal(p,q)
            assert opt.param_groups[0]["lr"]==qo.param_groups[0]["lr"]
            from skins.resume_recipe import resume_recipe
            fingerprint=resume_recipe(settings,{})
            src.write_bytes(src.read_bytes()+b"# edited\n")
            assert_rejected(lambda:register_selected(settings))
            assert_rejected(lambda:custom_settings("optimizer","custom_native_adamw",{"component_sha256":settings["OPTIMIZER_KWARGS"]["component_sha256"]}))
            changed=translate_train(train)
            assert resume_recipe(changed,{})!=fingerprint
            print("Drop-in catalog, native optimizer/scheduler updates, exact CPU resume and changed-source rejection passed")

if __name__ == "__main__":
    main()
