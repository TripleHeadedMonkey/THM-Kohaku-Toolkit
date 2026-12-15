from skins.aitk_outputs import preview, preview_options, official_preview_inputs, save
from aitk_bridge import UnsupportedSettings


def main():
    sample = {'sampler':'flowmatch', 'sample_every':10, 'width':896, 'height':1184,
              'samples':[{'prompt':'one'}, {'prompt':'two'}], 'neg':'', 'seed':42,
              'walk_seed':False, 'guidance_scale':4, 'sample_steps':25, 'num_frames':1, 'fps':1}
    p = preview(sample)
    assert p['SAMPLE_SIZE'] == [1184,896] and p['SAMPLE_SEEDS'] == [42,42]
    assert p['SAMPLE_PROMPTS'] == ['one','two']
    old={k:v for k,v in sample.items() if k!='samples'}
    assert preview({**old,'prompts':['one','two']})==p
    assert preview({**sample,'prompts':['ignored']})==p
    try: preview({**old,'prompts':'not a list'})
    except UnsupportedSettings: pass
    else: raise AssertionError('Malformed legacy prompts accepted')
    assert save({'save_every':50,'max_step_saves_to_keep':2,'save_format':'comfy'})['FINAL_CHECKPOINT']
    assert save({'save_every':50,'max_step_saves_to_keep':2,'save_format':'comfy','dtype':'bf16'})['SAVE_FORMAT'] == 'comfy'
    assert save({'save_every':50,'max_step_saves_to_keep':2,'save_format':'diffusers','dtype':'fp32'})['SAVE_FORMAT']=='comfy'
    try: save({'save_every':50,'max_step_saves_to_keep':2,'save_format':'comfy','dtype':'int8'}); raise AssertionError('unsupported export dtype accepted')
    except UnsupportedSettings: pass
    assert preview({**sample,'walk_seed':True})['SAMPLE_SEEDS'] == [42,43]
    assert preview({**sample,'samples':[{'prompt':'x','seed':3},{'prompt':'y'}]})['SAMPLE_SEEDS'] == [3,3]
    assert preview({**sample,'samples':[{'prompt':'x','width':512},{'prompt':'y','height':512}]})['SAMPLE_SIZE']==[[1184,512],[512,896]]
    for bad in ({**sample,'walk_seed':'yes'}, {**sample,'samples':[{'prompt':'x','width':513}]},
                {**sample,'width':True}):
        try: preview(bad); raise AssertionError('unsupported preview accepted')
        except UnsupportedSettings: pass
    try: save({'save_every':50,'max_step_saves_to_keep':2,'save_format':'unknown'}); raise AssertionError('unsupported format accepted')
    except UnsupportedSettings: pass
    text={**sample,'samples':[{'prompt':'two-tone shape --w 512 --seed 93 --cfg 2.5 --m .45 --n blue sky'}]}
    values=preview(text)
    assert values['SAMPLE_PROMPTS']==['two-tone shape'] and values['SAMPLE_SIZE']==[[1184,512]]
    assert values['SAMPLE_SEEDS']==[93]
    assert preview_options(text)==[{'guidance_scale':2.5,'network_multiplier':.45,'neg':'blue sky'}]
    refs={**sample,'samples':[{'prompt':'shape --ctrl_img first.png','ctrl_img_1':'first.png',
                             'ctrl_img_2':'second.png','ctrl_img_3':'first.png'}]}
    cleaned,latent,vision=official_preview_inputs(refs,include_vision=True)
    assert cleaned['samples']==[{'prompt':'shape'}]
    assert latent==[['first.png','second.png']] and vision==[['first.png','second.png','first.png']]
    assert save({'save_format':'safetensors','dtype':'float32','hf_private':True})['SAVE_FORMAT']=='comfy'
    print('preview and checkpoint mappings accept supported settings and reject unsupported semantics')


if __name__ == '__main__': main()
