from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from isolated_profile_acceptance import beneath,prepare,native_preflight,selected_environment


def main():
    with TemporaryDirectory() as temp:
        root=Path(temp).resolve()
        source=root/'images';source.mkdir()
        fixture={'config':{'name':'original','process':[{'model':{'arch':'moss_image','name_or_path':'model'},
            'network':{'type':'lora','linear':8,'linear_alpha':8},'training_folder':'unused',
            'datasets':[{'folder_path':str(source),'resolution':[128],'caption_ext':'txt'}],
            'train':{'batch_size':1,'steps':2,'gradient_accumulation':1,'train_unet':True,
                     'noise_scheduler':'flowmatch','optimizer':'prodigy','timestep_type':'sigmoid',
                     'content_or_style':'balanced','lr':1.},
            'sample':{'sampler':'flowmatch','sample_every':2,'width':128,'height':128,'seed':42,'sample_steps':4,
                      'samples':[{'prompt':'synthetic square'}]},
            'save':{'save_every':2,'max_step_saves_to_keep':1,'save_format':'comfy'},'logging':{'log_every':1}}]}}
        assert beneath(source,root,'Data')==source
        try: beneath(root.parent,root,'Outside')
        except ValueError: pass
        else: raise AssertionError('accepted outside fixture root')
        for label,limit in [('../outside',12),('fine',1)]:
            try: prepare(fixture,root,label,limit)
            except ValueError: pass
            else: raise AssertionError('accepted invalid replay')
        run,steps=prepare(fixture,root,'new-run',12)
        assert run==root/'new-run' and not run.exists() and steps==2
        with patch('engines.kohaku.KohakuMossEngine.preflight',return_value={'ok':True,'errors':[]}) as preflight:
            result=native_preflight(fixture)
            assert result['ok'] and not run.exists()
            request=preflight.call_args.args[0]
            assert Path(request['settings']['CACHE_DIR'])==run/'smoke_run'/'cache'
        removed=fixture['config']['process'][0]['train'].pop('noise_scheduler')
        with patch('engines.kohaku.KohakuMossEngine.preflight') as preflight:
            assert not native_preflight(fixture)['ok']
            assert not preflight.called
        fixture['config']['process'][0]['train']['noise_scheduler']=removed
    uuid='GPU-11111111-2222-3333-4444-123456789012'
    assert selected_environment(uuid)['CUDA_VISIBLE_DEVICES']==uuid
    for invalid in ['GPU-123','0','GPU-00000000-00000000-00000000-00',None]:
        try: selected_environment(invalid)
        except ValueError: pass
        else: raise AssertionError('Bad UUID accepted')
    print('Fixture dry-run validates bounds, job settings and isolated output without writing them')


if __name__=='__main__':
    main()
