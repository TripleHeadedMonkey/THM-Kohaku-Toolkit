from copy import deepcopy

from aitk_bridge import inspect_job

JOB = {'config': {'name': 'resume_probe', 'process': [{'type': 'diffusion_trainer', 'training_folder': 'private_output', 'model': {'arch': 'moss_image', 'name_or_path': 'moss_image_base.safetensors', 'model_kwargs': {}, 'te_name_or_path': 'encoder.safetensors', 'vae_path': 'vae.safetensors', 'compile': True, 'quantize': False}, 'network': {'type': 'lora', 'linear': 16, 'linear_alpha': 16}, 'datasets': [{'folder_path': 'synthetic_source_0', 'resolution': [256], 'caption_ext': 'txt', 'caption_dropout_rate': 0.0, 'trigger_word': 'first', 'cache_latents_to_disk': True}, {'folder_path': 'synthetic_source_1', 'resolution': [256], 'caption_ext': 'txt', 'caption_dropout_rate': 0.0, 'trigger_word': 'second', 'cache_latents_to_disk': False}], 'train': {'batch_size': 1, 'steps': 2, 'gradient_accumulation': 1, 'train_unet': True, 'train_text_encoder': False, 'gradient_checkpointing': False, 'noise_scheduler': 'flowmatch', 'optimizer': 'adamw', 'timestep_type': 'linear', 'content_or_style': 'balanced', 'optimizer_params': {}, 'cache_text_embeddings': True, 'lr': 0.0002, 'lr_scheduler': 'constant', 'lr_scheduler_params': {}, 'disable_sampling': True, 'loss_type': 'mse', 't0_loss_target': False, 't0_velocity_equiv_weight': False, 'target_norm_std': False, 'target_norm_std_value': 0.7, 'do_fft_loss': False, 'do_fft_velocity_equiv_weight': False}, 'sample': {'sampler': 'flowmatch', 'sample_every': 2, 'width': 256, 'height': 256, 'samples': [{'prompt': 'a blue square'}], 'neg': '', 'seed': 42, 'walk_seed': False, 'guidance_scale': 3, 'num_inference_steps': 4}, 'save': {'save_every': 1, 'max_step_saves_to_keep': 3, 'save_format': 'comfy'}, 'kohaku_options': {'TEXT_ENCODE': {'memory': 'ring', 'stream_resident': 2}, 'STREAM': 'off', 'STREAM_RESIDENT': 2, 'BASE_PRECISION': 'int8', 'NUM_WORKERS': 0, 'DATA_SCAN_WORKERS': 1, 'TUNE': 'off', 'STRICT_RESUME_RECIPE': True, 'METRICS_LEVEL': 'debug'}}]}}

def main():
    job=deepcopy(JOB)
    def process(item):
        return item['config']['process'][0]
    p=process(job)
    old=inspect_job(job)
    assert old['ready'] and old['draft']['COMPILE']=='block',old['errors']
    p['model']['block_compile']=True
    assert inspect_job(job)['draft']==old['draft']
    p['model']['block_compile']=False
    new=inspect_job(job)
    assert new['ready'] and new['draft']=={**old['draft'],'COMPILE':'model'},new['errors']
    assert new['compat']['strict_resume_recipe']
    mutations=[('train','gradient_checkpointing',True),('kohaku_options','STREAM','ring'),
               ('datasets','resolution',[768]),('train','disable_sampling',False),
               ('model','block_compile','false')]
    for group,key,value in mutations:
        test=deepcopy(job)
        x=process(test)[group]
        if group=='datasets':
            x=x[0]
        x[key]=value
        rejected=inspect_job(test)
        assert not rejected['ready'] and any('ompil' in e for e in rejected['errors']), rejected

if __name__=='__main__':
    main()
