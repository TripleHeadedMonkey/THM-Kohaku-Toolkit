from skins.kohaku_features import merge, UnsupportedSettings
p={"TARGET_AREA":128*128,"DATASETS":[{"source":"folder","path":"synthetic"}]}
v={"enabled":True,"views":[{"resolution":64,"caption":"original"},{"resolution":96,"caption":"tags"},{"resolution":128,"caption":"condensed"}]}
assert merge(p, {}) == p
out=merge(p,{"GROUPED_CAPTION_VIEWS":v,"ALLOW_GROUPED_CAPTION_REASSIGN":True})
assert out["GROUPED_CAPTION_VIEWS"] == v and out["ALLOW_GROUPED_CAPTION_REASSIGN"]
assert (out["GRAD_ACC"],out["BATCH_SIZE"],out["DATASETS"][0]["txt_as"]) == (3,1,"nl")
for invalid in (96,144):
    v["views"][2]["resolution"]=invalid
    try:
        merge(p,{"GROUPED_CAPTION_VIEWS":v})
    except UnsupportedSettings:
        pass
    else:
        raise AssertionError(invalid)
print("Form bridge CPU check passed: settings round-trip and target ceiling enforced.")
