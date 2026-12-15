from copy import deepcopy
from aitk_bridge import translate_train, inspect_job, UnsupportedSettings

def main():
    train={'eps':1e-30, 'batch_size':1,'bypass_guidance_embedding':False,'steps':2000,
           'gradient_accumulation':1,'train_unet':True,'train_text_encoder':False,
           'gradient_checkpointing':True,'noise_scheduler':'flowmatch','optimizer':'automagic3',
           'timestep_type':'sigmoid','content_or_style':'content','optimizer_params':{
               'weight_decay':0,'min_lr':1e-8,'max_lr':1000,'beta2':.999,
               'clip_threshold':1,'polarity_history':8,'fused':True},
           'unload_text_encoder':False,'cache_text_embeddings':False,'lr':1e-6,
           'ema_config':{'use_ema':False,'ema_decay':.995}}
    result=translate_train(train)
    assert result['OPTIMIZER_KWARGS']['fused'] and result['TIMESTEP_KWARGS']['content_or_style']=='content'
    assert result['EPS']==1e-30 and result['STEPS']==2000 and result['CHECKPOINT']=='block'
    for change in ({'gradient_accumulation':2},{'new_option':True},{'train_unet':False},{'cache_text_embeddings':True,'train_text_encoder':True}):
        try: translate_train({**train,**change});raise AssertionError('unsupported option accepted')
        except UnsupportedSettings: pass
    assert translate_train({**train,'train_text_encoder':True})['TRAIN_QWEN_TEXT']
    assert translate_train({**train,'cache_text_embeddings':True})['TEXT_CACHE']=='online'
    assert translate_train({**train,'train_text_encoder':True,'train_unet':False})['QWEN_TEXT_ONLY']
    common={k:v for k,v in train.items() if k != 'eps'}
    common.update({'optimizer':'prodigy','optimizer_params':{},'lr':0.01})
    p=translate_train(common)
    assert p['LR']==0.01 and p['EPS']==1e-6 and p['BETAS']==[0.9,0.999]
    a=translate_train({**common,'optimizer':'adamw','lr':0.001})
    assert a['WEIGHT_DECAY']==0.01 and a['LR']==0.001
    assert translate_train({**common,'optimizer':'adamw','eps':1e-8})['EPS']==1e-8
    assert translate_train({**common,'optimizer':'prodigy','optimizer_params':{'eps':1e-12}})['EPS']==1e-12
    assert translate_train({**common,'max_grad_norm':0.25,'loss_type':'mae','dtype':'fp16'})['GRAD_CLIP']==0.25
    assert translate_train({**common,'loss_type':'mae','dtype':'fp16'})['LOSS']=='l1'
    assert translate_train({**common,'lr_scheduler':'constant_with_warmup','lr_scheduler_params':{'num_warmup_steps':3}})['SCHEDULE']['warmup']==3
    assert translate_train({**common,'lr_scheduler':'cosine'})['SCHEDULE']['mode']=='aitk_cosine'
    assert translate_train({**common,'lr_scheduler':'cosine','lr_scheduler_params':{'T_max':7,'eta_min':0.1}})['SCHEDULE']['end']==7
    assert translate_train({**common,'steps':10,'lr_scheduler':'constant_with_warmup','lr_scheduler_params':{'num_warmup_steps':100}})['SCHEDULE']['end']==101
    assert translate_train({**common,'steps':10,'lr_scheduler':'step','lr_scheduler_params':{'step_size':100}})['SCHEDULE']['end']==100
    assert translate_train({**common,'lr_scheduler':'linear','lr_scheduler_params':{'start_factor':0,'end_factor':2}})['SCHEDULE']['end_factor']==2
    try: translate_train({**common,'lr_scheduler':'cosine','lr_scheduler_params':{'eta_min':-1}}); raise AssertionError('unsupported scheduler accepted')
    except UnsupportedSettings: pass
    req={**common,'lr_scheduler':'cosine_with_restarts',
         'lr_scheduler_params':{'total_iters':4,'T_mult':2,'eta_min':.1}}
    got=translate_train(req)['SCHEDULE']
    assert got['mode']=='aitk_cosine_restarts' and got['first_cycle']==4 and got['cycle_mult']==2
    scaled_constant=translate_train({**common,'lr_scheduler':'constant',
                                     'lr_scheduler_params':{'factor':.25,'total_iters':4}})['SCHEDULE']
    assert scaled_constant['mode']=='aitk_constant_factor' and scaled_constant['transition']==4
    for bad_constant in [{'factor':0},{'factor':True},{'factor':1.1},{'total_iters':0}]:
        try:
            translate_train({**common,'lr_scheduler_params':bad_constant})
        except UnsupportedSettings:
            pass
        else:
            raise AssertionError('Accepted invalid constant-factor settings')
    for bad in [{'T_0':0},{'T_mult':True},{'last_epoch':5},{'eta_min':float('nan')},
                {'total_iters':4,'T_0':8}]:
        try:
            translate_train({**req,'lr_scheduler_params':bad})
        except UnsupportedSettings:
            pass
        else:
            raise AssertionError(f'Accepted invalid restart parameters: {bad}')
    options={**common,'ema_config':{'use_ema':True}}
    assert translate_train(options)['EMA']=={'kind':'constant','decay':.999,'warmup':False}
    reference_options={'use_ema':True,'use_feedback':False,'feedback_rate':.001,'param_multiplier':1.}
    assert translate_train({**common,'ema_config':reference_options})['EMA']==translate_train(options)['EMA']
    for bad_ema in ['yes',{'use_ema':'yes'},{'use_ema':True,'ema_decay':1.},
                    {'use_ema':True,'ema_decay':0.},{'use_ema':True,'use_feedback':'yes'},
                    {'use_ema':True,'param_multiplier':-1.2},{'use_ema':True,'use_feedback':True,'feedback_rate':2.}]:
        try:
            translate_train({**options,'ema_config':bad_ema})
        except UnsupportedSettings:
            pass
        else:
            raise AssertionError('Unsupported EMA settings accepted')
    prodigy={'d0':1e-5,'d_coef':.75,'growth_rate':1.05,'slice_p':3,'beta3':.99,
             'decouple':True,'use_bias_correction':True,'safeguard_warmup':False}
    assert translate_train({**common,'optimizer':'prodigy','optimizer_params':prodigy})['OPTIMIZER_KWARGS']==prodigy
    for invalid_option in [{'growth_rate':.9},{'d_coef':True},{'slice_p':0},{'beta3':1.},{'fsdp_in_use':True}]:
        try:
            translate_train({**common,'optimizer':'prodigy','optimizer_params':invalid_option})
        except UnsupportedSettings:
            pass
        else:
            raise AssertionError('Invalid Prodigy options accepted')
    try: translate_train({**common,'max_grad_norm':float('nan')}); raise AssertionError('invalid clipping accepted')
    except UnsupportedSettings: pass
    job={'config':{'process':[{'model':{'arch':'moss_image','name_or_path':'model'},
          'network':{'type':'lora','linear':16,'linear_alpha':16},
          'datasets':[{'folder_path':'images','resolution':[512],'caption_ext':'txt'}], 'train':train}]}}
    plan=inspect_job(job)
    assert not plan['ready'] and plan['draft']['TARGET_AREA']==512**2
    assert plan['draft']['CAPTION'] == {'template':'nl'} and plan['draft']['TEXT_DROP'] == 0
    assert plan['draft']['LATENT_CACHE'] == 'off'
    job['config']['process'][0]['datasets'][0]['caption_dropout_rate']=0.05
    assert inspect_job(job)['draft']['TEXT_DROP']==0.05
    job['config']['process'][0]['datasets'][0]['caption_dropout_rate']=2
    assert any('Caption dropout' in e for e in inspect_job(job)['errors'])
    del job['config']['process'][0]['datasets'][0]['caption_dropout_rate']
    job['config']['process'][0]['datasets'][0]['cache_latents_to_disk']=True
    assert inspect_job(job)['draft']['LATENT_CACHE']=='online'
    assert inspect_job(job)['draft']['LATENT_DRAW']=='sample'
    del job['config']['process'][0]['datasets'][0]['cache_latents_to_disk']
    job['config']['process'][0]['datasets'][0]['default_caption']='a blue square'
    assert inspect_job(job)['draft']['DATASETS'][0]['caption']=={'template':'aitk_default_caption','default':'a blue square','trigger':''}
    job['config']['process'][0]['kohaku_options']={'EDIT_TRAINING':True}
    assert inspect_job(job)['draft']['DATASETS'][0]['source']=='edit_pairs'
    mixed_edit=deepcopy(job)
    mixed_process=mixed_edit['config']['process'][0]
    mixed_process['datasets'].append({**mixed_process['datasets'][0], 'cache_latents_to_disk': True})
    mixed_process['kohaku_options']['NUM_WORKERS']=2
    plan=inspect_job(mixed_edit)
    assert plan['compat']['dataset_latent_cache_flags']==[False,True]
    assert not (set(plan['errors']) - {'OUTPUT_DIR must be explicitly configured', 'RUN_NAME must be explicitly configured',
                                        'SAVE_EVERY must be explicitly configured', 'SAMPLE_EVERY must be explicitly configured'})
    mixed_process['kohaku_options']['NUM_WORKERS']=0
    assert inspect_job(mixed_edit)['compat']['dataset_latent_cache_flags']==[False,True]
    job['config']['process'][0]['kohaku_options']={'CAPTION_PRIORITY_SCHEDULE':[[0, {'full':1}]]}
    assert any('caption-priority' in e for e in inspect_job(job)['errors'])
    del job['config']['process'][0]['kohaku_options']
    del job['config']['process'][0]['datasets'][0]['default_caption']
    job['config']['process'][0]['trigger_word']='subjecttoken'
    assert inspect_job(job)['draft']['DATASETS'][0]['caption']['trigger']=='subjecttoken'
    job['config']['process'][0]['datasets'][0]['caption_dropout_rate']=0.5
    assert inspect_job(job)['compat']['preserve_dropped_trigger']=='subjecttoken'
    job['config']['process'][0]['preserve_trigger_on_caption_dropout']=False
    assert inspect_job(job)['compat']['preserve_dropped_trigger']==''
    del job['config']['process'][0]['preserve_trigger_on_caption_dropout']
    del job['config']['process'][0]['datasets'][0]['caption_dropout_rate']
    del job['config']['process'][0]['trigger_word']
    assert plan['draft']['MEMORY_PROFILE'] == 'manual'
    job['config']['name']='test_run'
    job['config']['process'][0]['training_folder']='output'
    job['config']['process'][0]['logging']={'log_every':2,'use_ui_logger':True}
    plan=inspect_job(job)
    assert plan['draft']['RUN_NAME']=='test_run' and plan['draft']['LOG_EVERY']==2
    weighted=deepcopy(job)
    weighted_process=weighted['config']['process'][0]
    weighted_process['train']=common
    weighted_data=weighted_process['datasets'][0]
    weighted_data['loss_multiplier']=.5
    weighted_plan=inspect_job(weighted)
    assert weighted_plan['compat']['per_example_loss']
    assert weighted_plan['draft']['DATASETS'][0]['loss_weight']==.5
    assert not any('Dataset loss multipliers require' in e for e in weighted_plan['errors'])
    weighted_data['network_weight']=.5
    assert any('network weight' in e for e in inspect_job(weighted)['errors'])
    del weighted_data['network_weight']
    scaled=deepcopy(weighted)
    scaled_process=scaled['config']['process'][0]
    scaled_data=scaled_process['datasets'][0]
    del scaled_data['loss_multiplier']
    scaled_data['network_weight']=-.5
    scaled_plan=inspect_job(scaled)
    assert scaled_plan['compat']['dataset_network_scales']==[-.5]
    assert not any('Dataset network weight requires' in e for e in scaled_plan['errors'])
    scaled_process['train']={**common,'batch_size':2}
    assert inspect_job(scaled)['compat']['packed_network_scale']
    scaled_process['train']['gradient_accumulation']=2
    assert any('Dataset network weight requires' in e for e in inspect_job(scaled)['errors'])
    for invalid in (-1, True, float('nan'), '2'):
        weighted_data['loss_multiplier']=invalid
        assert any('finite nonnegative' in e for e in inspect_job(weighted)['errors'])
    weighted_data['loss_multiplier']=2
    weighted_process['train']={**common,'gradient_accumulation':2}
    assert inspect_job(weighted)['compat']['per_example_loss']
    assert not any('Dataset loss multipliers require' in e for e in inspect_job(weighted)['errors'])
    weighted_data['alpha_mask']=True
    weighted_process['kohaku_options']={'NUM_WORKERS':0}
    masked_weighted=inspect_job(weighted)
    assert masked_weighted['compat']['external_mask_policies'][0]['alpha']
    assert masked_weighted['compat']['per_example_loss']
    assert not any('Dataset loss multipliers require' in e for e in masked_weighted['errors'])
    weighted_data['flip_y']=True
    flipped_mask=inspect_job(weighted)
    assert flipped_mask['draft']['DATASETS'][0]['source']=='aitk_flip_folder'
    assert not any('Dataset masks require' in e for e in flipped_mask['errors'])
    del weighted_data['flip_y']
    del weighted_data['alpha_mask']
    weighted_process['kohaku_options']['MASKED_TRAINING']=True
    assert any('Dataset loss multipliers require' in e for e in inspect_job(weighted)['errors'])
    mask_prior=deepcopy(job)
    masked_process=mask_prior['config']['process'][0]
    masked_process['train']={**common,'inverted_mask_prior':True}
    masked_process['kohaku_options']={'NUM_WORKERS':0}
    masked_process['datasets'][0].update(alpha_mask=True,mask_min_value=.15)
    prior=inspect_job(mask_prior)
    assert prior['compat']['inverted_mask_prior'] and prior['draft']['MASK_PRIOR_WEIGHT']==.5
    assert not any('Inverted mask prior requires' in e for e in prior['errors'])
    masked_process['datasets'][0]['mask_min_value']=0.
    assert any('Inverted mask prior requires' in e for e in inspect_job(mask_prior)['errors'])
    packed_prior=deepcopy(job)
    packed_process=packed_prior['config']['process'][0]
    packed_process['train']={**common,'batch_size':2}
    packed_process['datasets'][0]['prior_reg']=True
    prior_plan=inspect_job(packed_prior)
    assert prior_plan['compat']['prior_regularization_flags']==[True]
    assert not any('Teacher-prior regularization requires' in e for e in prior_plan['errors'])
    packed_process['train']['gradient_accumulation']=2
    assert any('Teacher-prior regularization requires' in e for e in inspect_job(packed_prior)['errors'])
    huber=deepcopy(job)
    huber_process=huber['config']['process'][0]
    huber_process['train']={**common,'loss_type':'pseudo_huber'}
    huber_process['save']={'save_every':2,'max_step_saves_to_keep':1,'save_format':'comfy'}
    huber_process['sample']={'sampler':'flowmatch','sample_every':2,'width':128,'height':128,
                             'seed':42,'sample_steps':4,'samples':[{'prompt':'fixture'}]}
    huber_plan=inspect_job(huber)
    assert huber_plan['draft']['LOSS']=='aitk_pseudo_huber' and not huber_plan['errors'],huber_plan
    huber_process['train']['blank_prompt_preservation']=True
    assert any('pseudo-Huber requires' in e for e in inspect_job(huber)['errors'])
    for ema_algo in ('lora','loha','lokr'):
        ema_job=deepcopy(huber)
        procedure=ema_job['config']['process'][0]
        procedure['train']={**common,'ema_config':{'use_ema':True,'ema_decay':.9}}
        procedure['network']['type']=ema_algo
        plan=inspect_job(ema_job)
        assert plan['ready'] and plan['compat']['ema_artifacts'],plan
    checkpoint=deepcopy(huber)
    cp=checkpoint['config']['process'][0]
    cp['train']={**common,'optimizer':'adamw','max_grad_norm':.075,'max_loss':1.05}
    cp['kohaku_options']={'STRICT_RESUME_RECIPE':True,'RESUME_CONTROL_CHANGES':['grad_clip','loss_cap']}
    plan=inspect_job(checkpoint)
    assert plan['ready'],plan['errors']
    assert plan['draft']['GRAD_CLIP']==.075
    assert plan['compat']['resume_control_changes']==['grad_clip','loss_cap']
    assert plan['compat']['loss_cap']=={'value':1.05,'debug':False}
    assert 'RESUME_CONTROL_CHANGES' not in plan['draft']
    cp['kohaku_options']['STRICT_RESUME_RECIPE']=False
    assert any('require strict resume' in e for e in inspect_job(checkpoint)['errors'])
    lanes=deepcopy(huber)
    lane_proc=lanes['config']['process'][0]
    lane_proc['train']={**common,'batch_size':2,'reg_batch_schedule':'alternating','reg_weight':.5}
    lane_proc['kohaku_options']={'NUM_WORKERS':0}
    lane_proc['datasets'].append({**lane_proc['datasets'][0],'folder_path':'reg','is_reg':True})
    lanes_plan=inspect_job(lanes)
    assert lanes_plan['ready'] and lanes_plan['compat']['regularization_lanes']==[False,True],lanes_plan
    assert lanes_plan['draft']['DATASETS'][1]['loss_weight']==.5
    lane_proc['train']['reg_batch_schedule']='mixed'
    assert any('Ordinary regularization' in e for e in inspect_job(lanes)['errors'])
    lane_proc['train']['reg_batch_schedule']='alternating'
    lane_proc['kohaku_options']['NUM_WORKERS']=2
    assert any('Alternating regularization requires' in e for e in inspect_job(lanes)['errors'])
    half=deepcopy(job)
    half_p=half['config']['process'][0]
    half_p['train']={**common,'dtype':'fp16','optimizer':'adamw'}
    half_p['kohaku_options']={'BASE_PRECISION':'int8','FP16_FIX':'fp32_residual'}
    half_plan=inspect_job(half)
    assert not any('FP16 requires' in e for e in half_plan['errors'])
    assert half_plan['draft']['PRECISION']=='fp16' and half_plan['draft']['FP16_FIX']=='fp32_residual'
    half_p['kohaku_options'].pop('FP16_FIX')
    assert any('FP16 requires' in e for e in inspect_job(half)['errors'])
    job['config']['name']='../invalid'
    assert any('folder name' in e for e in inspect_job(job)['errors'])
    job['config']['name']='test_run'
    job['config']['process'][0]['datasets'][0]['num_repeats']=2
    assert inspect_job(job)['draft']['DATASETS'][0]['weight']==2.0
    from kohakumoss_data.resolution.base import epoch_order
    import numpy as np
    assert np.bincount(epoch_order(np.array([1., 3., 2.]), 42, 0)).tolist()==[1, 3, 2]
    job['config']['process'][0]['kohaku_options']={'EDIT_TRAINING':True}
    assert inspect_job(job)['draft']['DATASETS'][0]['weight']==2.0
    del job['config']['process'][0]['kohaku_options']
    for invalid in (0, -1, 1.5, True):
        job['config']['process'][0]['datasets'][0]['num_repeats']=invalid
        assert any('repeats' in e for e in inspect_job(job)['errors'])
    del job['config']['process'][0]['datasets'][0]['num_repeats']
    job['config']['process'][0]['network']['unexpected']=True
    assert any('Unmapped network setting: unexpected' in e for e in inspect_job(job)['errors'])
    del job['config']['process'][0]['network']['unexpected']
    job['config']['process'][0]['save']={'save_every':-50}
    assert any('save settings' in e for e in inspect_job(job)['errors'])
    del job['config']['process'][0]['save']
    assert not inspect_job({'config':{'process':['invalid']}})['ready']
    job['config']['process'][0]['datasets'][0]['resolution']=[512,768,1024]
    assert inspect_job(job)['errors']
    print('AI Toolkit supplied train settings translated; unsupported options rejected')

if __name__=='__main__': main()

