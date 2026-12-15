from unittest.mock import Mock

from skins.resume_recipe import ASSETS,CONTROL_HISTORY,KEY,RecipeParts,resume_recipe


def main():
    plan={'LR':.0002,'DATASETS':[{'source':'folder','path':'images'}], 'OUTPUT_DIR':'other'}
    compat={'strict_resume_recipe':True,'dataset_network_scales':[1.]}
    recipe=resume_recipe(plan,compat)
    assert recipe==resume_recipe({**plan,'OUTPUT_DIR':'moved','SAMPLE_EVERY':4,'STEPS':6},compat)
    changed=resume_recipe({**plan,'LR':.0001},compat)
    preview={'SAMPLE_PROMPTS':['other'],'SAMPLE_NEGATIVE':'grainy','SAMPLE_SIZE':[384,512],
             'SAMPLE_SEEDS':[20],'SAMPLE_STEPS':12,'EDIT_SAMPLE_IMAGES':['new-reference']}
    assert resume_recipe({**plan,**preview},compat)==recipe
    legacy={'state':{KEY:{**recipe,'trainer.SAMPLE_PROMPTS':'older fingerprint','trainer.EDIT_SAMPLE_IMAGES':'older ref'}}}
    mock=Mock()
    RecipeParts(mock,recipe,True).restore(legacy,None)
    mock.restore.assert_called_once()
    assert recipe!=changed and KEY not in str(recipe)
    for name,old,new in [('TEACHER','base','realism'),('SDA_ANCHOR_WEIGHT',1.,2.),
                         ('POSITIVE_CONTRAST_BLEND',.25,.75),('MASK_FLOOR',.1,.9),
                         ('CLEAN_END_STEPS_PER_EPOCH',100,10),('FUTURE_TRAINING_FEATURE',1,2)]:
        assert resume_recipe({**plan,name:old},compat)!=resume_recipe({**plan,name:new},compat), name
    assert resume_recipe(plan,{**compat,'future_objective':1})!=resume_recipe(plan,{**compat,'future_objective':2})
    for name in ('TEACHER','SDA_ANCHOR_WEIGHT','POSITIVE_CONTRAST_BLEND','MASK_FLOOR','CLEAN_END_STEPS_PER_EPOCH'):
        original=resume_recipe({**plan,name:1},compat)
        changed_setting=resume_recipe({**plan,name:2},compat)
        inner=Mock(return_value={'state':{}})
        checkpoint=RecipeParts(inner,original,True)(None)
        try: RecipeParts(inner,changed_setting,True).restore(checkpoint,None)
        except ValueError as exc: assert 'trainer.'+name in str(exc)
        else: raise AssertionError('Changed setting was accepted: '+name)
        inner.restore.assert_not_called()
    parts=Mock(return_value={'state':{'step':2}})
    saved=RecipeParts(parts,recipe,True)(None)
    assert saved['state'][KEY]==recipe and 'images' not in str(saved['state'][KEY])
    try: RecipeParts(parts,changed,False).restore(saved,None)
    except ValueError as exc: assert 'trainer.LR' in str(exc)
    else: raise AssertionError('Changed LR was accepted')
    parts.restore.assert_not_called()
    try: RecipeParts(parts,recipe,True).restore({'state':{}},None)
    except ValueError as exc: assert 'no strict resume recipe' in str(exc)
    else: raise AssertionError('Unverified legacy checkpoint accepted in strict mode')
    parts.restore.assert_not_called()
    restored=RecipeParts(parts,recipe,False)
    restored.restore(saved,None)
    parts.restore.assert_called_once()
    assert restored.strict and KEY in restored(None)['state']
    assert KEY not in RecipeParts(parts,recipe,False)(None)['state']
    controls={'resume_control_changes':['grad_clip','loss_cap']}
    before=resume_recipe({**plan,'GRAD_CLIP':1.},compat)
    after=resume_recipe({**plan,'GRAD_CLIP':.075},{**compat,**controls,'loss_cap':{'value':2.}})
    saved=RecipeParts(parts,before,True,assets={'WEIGHTS':[['known',100,12]]})(None)
    change=RecipeParts(parts,after,True,controls['resume_control_changes'],{'WEIGHTS':[['known',100,12]]})
    change.restore(saved,None)
    assert set(change(None)['state'][CONTROL_HISTORY])=={'grad_clip','loss_cap'}
    assert change(None)['state'][ASSETS]==saved['state'][ASSETS]
    try:
        RecipeParts(parts,after,True,controls['resume_control_changes'],{'WEIGHTS':[['known',100,13]]}).restore(saved,None)
    except ValueError as exc:
        assert 'assets changed' in str(exc)
    else:
        raise AssertionError('Changed checkpoint asset was accepted')
    unexpected=resume_recipe({**plan,'GRAD_CLIP':.075,'LR':.3},{**compat,**controls,'loss_cap':{'value':2.}})
    try:
        RecipeParts(parts,unexpected,True,controls['resume_control_changes'],{'WEIGHTS':[['known',100,12]]}).restore(saved,None)
    except ValueError as exc:
        assert 'trainer.LR' in str(exc)
    else:
        raise AssertionError('Unapproved learning rate change leaked through resume controls')
    print('Strict recipe blocks changed training settings but allows output and preview changes')


if __name__=='__main__':
    main()
