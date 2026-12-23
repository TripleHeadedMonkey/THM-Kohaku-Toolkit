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
                ("optimizer","custom_native_adamw"),("scheduler","custom_linear")}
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
            settings=translate_train(train)
            register_selected(settings)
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
