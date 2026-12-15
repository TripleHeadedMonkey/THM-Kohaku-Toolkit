from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from skins.validation_items import ValidationItems,isolated_validation_knobs,validation_settings


def main():
    with TemporaryDirectory() as root:
        image=Path(root)/'test.png'
        Image.new('RGB',(128,192),'blue').save(image)
        options={'resolution':192,'validate_every_n_steps':4,'validation_sigmas':[.25,.6],
                 'validation_items':[{'image_path':str(image),'prompt':'a square'}]}
        val=validation_settings(options)
        assert val['VALIDATE_EVERY']==4
        source=ValidationItems(val['VALIDATION']['datasets'][0]['items'])
        row,=source.scan()
        assert (row.w,row.h,row.caption_nl)==(128,192,'a square')
        assert source.open(row.locator)==image.read_bytes()
        for bad in [{**options,'resolution':193},{**options,'validation_sigmas':[.5,.5]},
                    {**options,'validate_every_n_steps':0},{**options,'validation_items':[]}]:
            try: validation_settings(bad)
            except ValueError: pass
            else: raise AssertionError('Invalid held-out config accepted')
        k=isolated_validation_knobs({'BATCH_SIZE':4,'LATENT_CACHE':'online','TEXT_CACHE':'online',
                                     'RESOLUTION_MODE':'aitk_dataset_resolutions','FLIP':True},192**2)
        assert k['BATCH_SIZE']==1 and not k['FLIP'] and k['RESOLUTION_MODE']=='resize'
        assert k['LATENT_CACHE']==k['TEXT_CACHE']=='off' and k['TARGET_AREA']==192**2
    print('Explicit held-out rows and validation planning stay separate from the training data')


if __name__=='__main__':
    main()
