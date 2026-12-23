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
                ("timestep","custom_native_uniform"),("weighting","custom_sigma_blend"),("loss","custom_native_huber"),
                ("caption","custom_caption_prefix"),("dataset","custom_folder_scope"),("planner","custom_native_crop"),("mask","custom_alpha_provider"),("conditioning","custom_native_contrast"),("update","custom_periodic_loss_scale"),("adapter","custom_native_loha_init"),("full_weight","custom_direct_matrix"),("full_weight","custom_hadamard_matrix")}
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
            # Data extensions use the actual catalog, seeded caption template and planner.
            from PIL import Image
            from aitk_bridge import inspect_job
            from kohakumoss_data.config import DataConfig
            from kohakumoss_data.dataset import MossDataset
            images=Path(folder)/"images"
            (images/"nested").mkdir(parents=True)
            for f in (images/"one.png",images/"nested"/"two.png"):
                Image.new("RGB",(320,256),(60,80,100)).save(f)
                f.with_suffix(".txt").write_text("a test image",encoding="utf-8")
            data_train={**basic,"planner_component":"custom_native_crop","planner_component_params":{"geometry_mode":"square_crop"},
                        "disable_sampling":True,"steps":3}
            data_entry={"folder_path":str(images),"caption_ext":"txt","resolution":[256],
                        "dataset_component":"custom_folder_scope","dataset_component_params":{"recursive":False},
                        "caption_component":"custom_caption_prefix","caption_component_params":{"prefix":"Test: ","suffix":"."}}
            job={"config":{"name":"custom-data-cpu","process":[{"type":"diffusion_trainer",
                 "model":{"arch":"moss_image:base","name_or_path":"test-model"},
                 "network":{"type":"lora","linear":4,"linear_alpha":4},"training_folder":str(Path(folder)/"output"),
                 "datasets":[data_entry],"train":data_train,"save":{"save_every":1,"max_step_saves_to_keep":3,"save_format":"comfy"},
                 "sample":{"sample_every":0,"sampler":"flowmatch","samples":[]}}]}}
            plan=inspect_job(job)
            assert plan["ready"],plan["errors"]
            assert plan["compat"]["strict_resume_recipe"]
            ds_settings=plan["draft"]
            register_selected(ds_settings)
            cfg=DataConfig.from_knobs(ds_settings)
            ds=MossDataset(cfg)
            assert len(ds.catalog)==1
            assert ds.caption(0,0)=="Test: a test image."
            expected=ds.planner.plan(0,0,1)
            assert tuple(ds.planner.targets[0])==(256,256)
            ds2=MossDataset(cfg)
            assert ds2.caption(0,0)==ds.caption(0,0) and ds2.planner.plan(0,0,1)==expected
            del ds, ds2
            import gc
            gc.collect()  # release native lazy SQLite catalog handles before Windows deletes the fixture
            print("Native dataset scan, caption processing, crop planner and deterministic reconstruction passed")
            from custom_mask_provider import prepare
            from types import SimpleNamespace
            mask_images=Path(folder)/"mask_images"
            mask_images.mkdir()
            img=Image.new("RGBA",(256,256),(60,80,100,0))
            img.paste((60,80,100,255),(0,0,128,256))
            img.save(mask_images/"alpha.png")
            Image.new("RGB",(256,256),(90,50,80)).save(mask_images/"opaque.png")
            for f in mask_images.glob("*.png"):
                f.with_suffix(".txt").write_text("example",encoding="utf-8")
            mask_job=copy.deepcopy(job)
            proc=mask_job["config"]["process"][0]
            proc["train"]={**basic,"dtype":"bf16","disable_sampling":True}
            proc["datasets"]=[{"folder_path":str(mask_images),"caption_ext":"txt","resolution":[256],
                               "mask_component":"custom_alpha_provider","mask_component_params":{},"mask_min_value":.1}]
            mask_plan=inspect_job(mask_job)
            assert mask_plan["ready"],mask_plan["errors"]
            provider=mask_plan["compat"]["custom_mask_provider"]
            mask_settings=mask_plan["draft"]
            progress=SimpleNamespace(update=lambda **kwargs:None)
            policies=prepare(mask_settings,provider,progress)
            cache=Path(policies[0]["folder"])
            assert (cache/"alpha.png").is_file() and not (cache/"opaque.png").exists()
            assert prepare({**mask_settings,"RESUME":"checkpoint"},provider,progress)==policies
            (mask_images/"alpha.txt").write_text("changed",encoding="utf-8")
            try:
                prepare({**mask_settings,"RESUME":"checkpoint"},provider,progress)
            except ValueError:
                pass
            else:
                raise AssertionError("changed mask source accepted on resume")
            print("Native mask cache, skipped mask and changed-source resume rejection passed")
            from custom_training_hooks import load_hooks, training_hooks
            from kohakumoss.training.step import TrainStep, Prepared, comfy_positive_conditioning
            from kohakumoss.types.step import StepOut
            from dataclasses import replace
            hjob=copy.deepcopy(job)
            hproc=hjob["config"]["process"][0]
            hproc["datasets"]=[{"folder_path":str(mask_images),"caption_ext":"txt","resolution":[256]}]
            hproc["train"]={**basic,"dtype":"bf16","disable_sampling":True}
            for kind,name in (("conditioning","custom_native_contrast"),("update","custom_periodic_loss_scale")):
                one=copy.deepcopy(hjob)
                one["config"]["process"][0]["train"][kind+"_component"]=name
                plan=inspect_job(one)
                assert plan["ready"],plan["errors"]
                assert set(plan["compat"]["custom_training_hooks"])=={kind}
            hproc["train"].update(conditioning_component="custom_native_contrast",update_component="custom_periodic_loss_scale")
            plan=inspect_job(hjob)
            assert plan["ready"],plan["errors"]
            assert plan["compat"]["strict_resume_recipe"]
            specs=plan["compat"]["custom_training_hooks"]
            funcs=load_hooks(specs)
            x=torch.tensor([[-2.,1.,.5]])
            assert torch.equal(funcs["conditioning"](x,0),comfy_positive_conditioning(x,1.25,.5))
            assert torch.equal(funcs["conditioning"](x,2),comfy_positive_conditioning(x,1.0,.5))
            assert torch.equal(funcs["conditioning"](x,2),load_hooks(specs)["conditioning"](x,2))
            z=torch.tensor(2.,requires_grad=True)
            out=funcs["update"](z.square(),0)
            out.backward()
            assert z.grad.item()==2.
            assert funcs["update"](z.square(),1).item()==4.
            noise=TrainStep.noise
            call=TrainStep.__call__
            with training_hooks(specs):
                assert TrainStep.noise is not noise and TrainStep.__call__ is not call
            assert TrainStep.noise is noise and TrainStep.__call__ is call
            try:
                with training_hooks(specs):
                    raise RuntimeError("stop")
            except RuntimeError:
                pass
            assert TrainStep.noise is noise and TrainStep.__call__ is call
            disallowed=copy.deepcopy(hjob)
            disallowed["config"]["process"][0]["train"]["gradient_accumulation"]=2
            assert not inspect_job(disallowed)["ready"]
            hook_src=root/"conditioning"/"custom_native_contrast"/"implementation.py"
            orig=hook_src.read_bytes()
            hook_src.write_bytes(orig+b"\n# changed\n")
            assert_rejected(lambda:load_hooks(specs))
            hook_src.write_bytes(orig)
            print("Independent conditioning/update contracts, native curve, gradient and scope restoration passed")
            # Native adapter construction, trainable tensors, exact continuation and Comfy delta.
            from kohakumoss.adapters.build.config import AdapterConfig
            from kohakumoss.adapters.build.apply import apply
            from kohakumoss.adapters.kinds import BY_ALGO, BY_MODULE
            from kohakumoss.adapters.export.convert import comfy
            from lycoris.wrapper import network_module_dict
            ajob=copy.deepcopy(job)
            ap=ajob["config"]["process"][0]
            ap["datasets"]=[{"folder_path":str(mask_images),"caption_ext":"txt","resolution":[256]}]
            ap["train"]={**basic,"dtype":"bf16","disable_sampling":True}
            ap["network"].update(type="custom_native_loha_init",adapter_component_params={"init_gain":.75})
            plan=inspect_job(ajob)
            assert plan["ready"],plan["errors"]
            assert plan["compat"]["strict_resume_recipe"]
            assert plan["draft"]["ALGO"]=="custom_native_loha_init"
            adapter_options=plan["draft"]["ALGO_KWARGS"]
            native_before=BY_ALGO["loha"]
            register_selected(plan["draft"])
            assert BY_ALGO["loha"] is native_before
            assert BY_MODULE[native_before.module] is native_before
            assert network_module_dict["loha"] is native_before.module
            from kohakumoss.model.linear import MossLinear
            class Tiny(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.proj=MossLinear(8,8,bias=False)
                    with torch.no_grad():
                        self.proj.weight.uniform_(-.2,.2)
                def forward(self,x):
                    return self.proj(x)
            def make_adapter():
                torch.manual_seed(123)
                net=Tiny().requires_grad_(False)
                cfg=AdapterConfig(algo="custom_native_loha_init",algo_kwargs=adapter_options,
                                  preset={"target_name":["proj"]},dim=2,alpha=2,backend="torch")
                adapter=apply(net,cfg)
                opt=torch.optim.AdamW(list(adapter.trainable_params()),lr=.003)
                return net,adapter,opt
            x=torch.arange(8,dtype=torch.float32).reshape(1,8)/8
            def update_adapter(net,adapter,opt):
                opt.zero_grad()
                value=(net(x)-1).square().sum()
                value.backward()
                assert any(p.grad is not None and p.grad.abs().sum()>0 for p in adapter.trainable_params())
                opt.step()
            net,adapter,opt=make_adapter()
            initial=adapter.state_dict()
            update_adapter(net,adapter,opt)
            learned=adapter.state_dict()
            assert any(not torch.equal(learned[k],initial[k]) for k in learned)
            optim=copy.deepcopy(opt.state_dict())
            update_adapter(net,adapter,opt)
            net2,adapter2,opt2=make_adapter()
            adapter2.load_state_dict(learned)
            opt2.load_state_dict(optim)
            update_adapter(net2,adapter2,opt2)
            assert all(torch.equal(v,adapter2.state_dict()[k]) for k,v in adapter.state_dict().items())
            target=adapter.targets[0]
            tensors=comfy(target)
            delta=(tensors["hada_w1_a"]@tensors["hada_w1_b"])*(tensors["hada_w2_a"]@tensors["hada_w2_b"])
            delta=delta*(float(tensors["alpha"])/tensors["hada_w1_b"].shape[0])
            assert torch.allclose(delta,target.record.diff_weight(target),atol=1e-6,rtol=1e-5)
            adsource=root/"adapters"/"custom_native_loha_init"/"implementation.py"
            old=adsource.read_bytes()
            adsource.write_bytes(old+b"\n# edited\n")
            assert_rejected(lambda:register_selected(plan["draft"]))
            adsource.write_bytes(old)
            print("Native custom adapter, exact optimizer resume, exported LoHa delta and unchanged built-ins passed")
            from custom_full_weights import construct_trainable,load_method,full_weight_scope
            from kohakumoss.training.build import model as native_model
            def make_full(kind):
                torch.manual_seed(88)
                net=Tiny()
                spec={"name":"custom_"+kind+"_matrix","options":custom_settings("full_weight","custom_"+kind+"_matrix",{}),
                      "targets":["proj"],"max_elements":128}
                initial=net.proj.weight.detach().clone()
                trainable=construct_trainable(net,spec,load_method(spec))
                assert torch.equal(net.proj.weight,initial)
                opt=torch.optim.AdamW(trainable.trainable_params(),lr=.01,weight_decay=0)
                return net,trainable,opt,initial
            direct,dtrain,dopt,_=make_full("direct")
            hada,htrain,hopt,base=make_full("hadamard")
            assert len(dtrain.names)==1 and len(htrain.names)==2
            assert {p.numel() for p in htrain.trainable_params()}=={64}
            update_adapter(direct,dtrain,dopt)
            update_adapter(hada,htrain,hopt)
            assert torch.allclose(direct.proj.weight,hada.proj.weight,atol=1e-7,rtol=1e-6)
            update_adapter(hada,htrain,hopt)
            state={k:v.clone() for k,v in htrain.state_dict().items()}
            opt_state=copy.deepcopy(hopt.state_dict())
            assert any(k.endswith("gate") and not torch.equal(v,torch.ones_like(v)) for k,v in state.items())
            update_adapter(hada,htrain,hopt)
            resumed,rtrain,ropt,_=make_full("hadamard")
            rtrain.load_state_dict(state)
            ropt.load_state_dict(opt_state)
            update_adapter(resumed,rtrain,ropt)
            assert all(torch.equal(v,rtrain.state_dict()[k]) for k,v in htrain.state_dict().items())
            assert torch.equal(hada.proj.weight,resumed.proj.weight)
            factors=hada.proj.parametrizations.weight[0]
            assert torch.equal(hada.proj.weight,base+factors.delta*factors.gate)
            old=native_model.build_trainable
            scope={"name":"custom_hadamard_matrix","options":custom_settings("full_weight","custom_hadamard_matrix",{}),
                   "targets":["proj"],"max_elements":128}
            with full_weight_scope(scope):
                assert native_model.build_trainable is not old
            assert native_model.build_trainable is old
            from custom_full_weights import select_full_weights
            from skins.resume_recipe import resume_recipe
            config={"full_weight_component":"custom_hadamard_matrix","full_weight_targets":["proj"],
                    "full_weight_max_elements":128}
            draft={"STREAM":"off","SAMPLE_EVERY":0}
            errors=[]
            selected=select_full_weights(config,draft,{},errors,ordinary=True)
            assert not errors and selected and draft["FUSED_STEP"] is False
            assert resume_recipe(draft,{"custom_full_weights":selected})!=resume_recipe(draft,{"custom_full_weights":{**selected,"targets":["other"]}})
            errors=[]
            assert select_full_weights({**config,"full_weight_targets":[["invalid"]]},draft,{},errors,ordinary=True) is None and errors
            try:
                construct_trainable(Tiny(),{**scope,"max_elements":127},load_method(scope))
            except ValueError:
                pass
            else:
                raise AssertionError("two-factor budget exceeded without rejection")
            method_file=root/"full_weights"/"custom_hadamard_matrix"/"implementation.py"
            prior=method_file.read_bytes()
            method_file.write_bytes(prior+b"\n# changed\n")
            assert_rejected(lambda:load_method(scope))
            method_file.write_bytes(prior)
            print("Native full-weight direct/Hadamard first-update parity, learned gate, exact resume and merge passed")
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
