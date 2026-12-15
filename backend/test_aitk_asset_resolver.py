from pathlib import Path
from tempfile import TemporaryDirectory
from engines.aitk_asset_resolver import resolve_assets


def main():
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        for name in ('unet','vae','clip'):
            (root/name).mkdir()
        base=root/'unet'/'moss_image_base_bf16.safetensors'; base.touch()
        te=root/'clip'/'qwen3.5_9b_int8_convrot.safetensors'; te.touch()
        vae=root/'vae'/'flux2-vae.safetensors'; vae.touch()
        opts={'convrot_transformer':True,'convrot_text':True}
        got=resolve_assets({'WEIGHTS':'OpenMOSS-Team/MOSS-Image-Base'},opts,roots=[],comfy_root=root)
        assert got=={'WEIGHTS':str(base),'VARIANT':'base','TEXT_ENCODER':str(te),'VAE':str(vae)}
        try:
            resolve_assets({'WEIGHTS':'OpenMOSS-Team/MOSS-Image-SFT'},opts,roots=[],comfy_root=root)
        except ValueError as e:
            assert 'SFT' in str(e)
        else:
            raise AssertionError('Base model must not stand in for SFT')
        assert resolve_assets({'WEIGHTS':str(base)},opts,roots=[],comfy_root=root)=={'WEIGHTS':str(base)}
        from engines.aitk_asset_resolver import SFT_CONVROT
        modern,legacy=SFT_CONVROT
        path=root/'unet'/modern
        path.touch()
        sft={**opts,'model_asset_variant':'sft'}
        named=lambda file: {'WEIGHTS':f'Comfy-Org/MOSS-Image/diffusion_models/{file}'}
        assert resolve_assets(named(legacy),sft,roots=[],comfy_root=root)['WEIGHTS']==str(path)
        assert resolve_assets({'WEIGHTS':'OpenMOSS-Team/MOSS-Image-SFT'},opts,roots=[],comfy_root=root)['WEIGHTS']==str(path)
        old_name=root/'unet'/legacy
        old_name.touch()
        assert resolve_assets(named(legacy),sft,roots=[],comfy_root=root)['WEIGHTS']==str(old_name)
        cached=root/'models--Comfy-Org--MOSS-Image'/'snapshots'/'abcd1234'/'diffusion_models'
        cached.mkdir(parents=True)
        (cached/modern).touch()
        (cached/base.name).touch()
        assert resolve_assets(named(legacy),sft,roots=[root],comfy_root=root)['WEIGHTS']==str(cached/modern)
        try:
            resolve_assets(named(base.name),sft,roots=[root],comfy_root=root)
        except ValueError as exc:
            assert 'does not match the SFT profile' in str(exc)
        else:
            raise AssertionError('A cached Base alias silently became SFT')
        site=root/'models--OpenMOSS-Team--MOSS-Image-Base'
        snap=site/'snapshots'/'abcdef0123456789'
        (snap/'transformer').mkdir(parents=True)
        (snap/'text_encoder').mkdir()
        (snap/'vae').mkdir()
        (snap/'transformer'/'weights.safetensors').touch()
        (site/'refs').mkdir()
        (site/'refs'/'main').write_text('abcdef0123456789')
        got=resolve_assets({'WEIGHTS':'OpenMOSS-Team/MOSS-Image-Base'},{},roots=[root],comfy_root=root)
        assert got['WEIGHTS']==str(snap) and 'VAE' not in got
    print('Local official aliases preserve MOSS variants and never substitute Base for SFT')

if __name__=='__main__': main()
