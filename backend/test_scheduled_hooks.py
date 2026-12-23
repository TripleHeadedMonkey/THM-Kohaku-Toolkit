from scheduled_hook_scope import installed_hooks
from scheduled_caption_hooks import call_caption_route, name_only_composite_hook
from contextlib import nullcontext
from types import SimpleNamespace
from scheduled_checkpoint_hook import checkpoint_recipe_hook

def main():
    class Test:
        def routine(self):
            return "original"
    old=Test.routine
    try:
        with installed_hooks([(Test,"routine",lambda self:"patched")]):
            assert Test().routine()=="patched"
            raise RuntimeError("stop")
    except RuntimeError:
        pass
    assert Test.routine is old
    # A failed installation of a second hook must unwind the first.
    try:
        with installed_hooks([(Test,"routine",lambda self:"patched"),(Test,"missing",lambda self:None)]):
            raise AssertionError("invalid hook installed")
    except AttributeError:
        pass
    assert Test.routine is old
    class Step:
        caption_priority="ordinary"
    step=Step()
    def call(obj,batch,denom,index):
        assert obj.caption_priority is None
        raise RuntimeError("failure")
    try:
        call_caption_route(call,step,None,None,0,name_only=True)
    except RuntimeError:
        pass
    assert step.caption_priority=="ordinary"
    # Run the standalone Name-only composite, including finite-loss validation.
    class Scalar(float):
        def detach(self): return self
    class FakeProcessor:
        def autocast(self): return nullcontext()
        def _predict(self,p): return Scalar(2)
        def loss(self,pred,p,denom): return Scalar(3)
    processor=FakeProcessor()
    batch=SimpleNamespace(character_views=[])
    prepared=SimpleNamespace(mask=None,reference_latents=None,sigma=SimpleNamespace(mean=lambda: .5))
    composite=name_only_composite_hook(lambda *a: None,[{"name_only":True}],lambda *a: a)
    output=composite(processor,batch,prepared,1,0)
    assert output==(3,1,{"loss_task":3,"sigma_mean":.5})
    recipe=checkpoint_recipe_hook(lambda self:{"native":1},lambda p:"hash:"+p,"plan","identity","targets",{"CAPTION_PRIORITY_SCHEDULE":True})
    assert recipe(None)=={"native":1,"lovecraft_subject_schedule":"hash:plan","signed_subject_inputs_v1":"identity",
        "signed_targets_manifest":"hash:targets","caption_mapping":"full 40; rotate action/scene 20; rotate form/mode 40; verified name-only slots"}
    print("Scoped hooks restore original methods, preserve caption scope and checkpoint protocol")

if __name__=="__main__":main()
