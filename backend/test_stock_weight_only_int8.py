from copy import deepcopy
from aitk_bridge import inspect_job
from test_compile_profile import JOB


def main():
    old=deepcopy(JOB)
    p=old["config"]["process"][0]
    p["model"]["compile"]=False
    expected=inspect_job(old)
    assert expected["ready"] and expected["draft"]["BASE_PRECISION"]=="int8"
    j=deepcopy(old)
    p=j["config"]["process"][0]
    p["kohaku_options"].pop("BASE_PRECISION")
    p["model"].update(quantize=True,qtype="int8")
    got=inspect_job(j)
    assert got["ready"] and got["draft"]==expected["draft"],got["errors"]
    for group,key,value in [
        ("model","qtype","int8|recovery.safetensors"),
        ("model","accuracy_recovery_adapter","recovery.safetensors"),
        ("model","arch","moss_image:edit"),
        ("model","name_or_path","moss_image_sft.safetensors"),
        ("kohaku_options","BASE_PRECISION","fp8"),
        ("kohaku_options","INT8_COMPUTE",True),
    ]:
        bad=deepcopy(j)
        bad["config"]["process"][0][group][key]=value
        assert not inspect_job(bad)["ready"],(group,key,value)
    bad=deepcopy(j)
    bad["config"]["process"][0]["model"].update(quantize_te=True,qtype_te="int8")
    assert not inspect_job(bad)["ready"]


if __name__=="__main__":
    main()
