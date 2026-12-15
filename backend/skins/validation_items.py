"""AI Toolkit explicit held-out image/prompt items, using Kohaku's validation pass."""
from contextlib import contextmanager
from math import isfinite
from pathlib import Path

from kohakumoss_data.registry import SOURCES
from kohakumoss_data.sources.base import image_row, is_image


def validation_settings(value):
    if value is None:
        return None
    if not isinstance(value,dict) or set(value)-{'validation_items','resolution','validate_every_n_steps','validation_sigmas'}:
        raise ValueError('Unsupported validation configuration')
    items=value.get('validation_items')
    if not isinstance(items,list) or not 1<=len(items)<=16:
        raise ValueError('Validation needs 1–16 explicit held-out image/prompt pairs')
    clean=[]
    for index,item in enumerate(items,1):
        if not isinstance(item,dict) or set(item)!={'image_path','prompt'}:
            raise ValueError(f'Validation item {index} needs exactly image_path and prompt')
        path,prompt=item['image_path'],item['prompt']
        if (not isinstance(path,str) or not is_image(path) or not Path(path).is_absolute()
                or not Path(path).is_file()):
            raise ValueError(f'Validation item {index} needs an existing absolute image file')
        if not isinstance(prompt,str):
            raise ValueError(f'Validation item {index} needs a text prompt')
        clean.append({'image_path':str(Path(path).resolve()),'prompt':prompt})
    size=value.get('resolution',512)
    every=value.get('validate_every_n_steps',10)
    sigmas=value.get('validation_sigmas',[1.,.75,.5,.25])
    if type(size) is not int or not 64<=size<=1024 or size%16:
        raise ValueError('Validation resolution must be a multiple of 16 between 64 and 1024')
    if type(every) is not int or every<1:
        raise ValueError('Validation interval must be a positive integer')
    if (not isinstance(sigmas,list) or not 1<=len(sigmas)<=8 or
        any(type(s) not in (int,float) or not isfinite(s) or not 0<=s<=1 for s in sigmas)
        or len(set(sigmas))!=len(sigmas)):
        raise ValueError('Validation needs 1–8 distinct finite sigmas between zero and one')
    return {'VALIDATE_EVERY':every,'VALIDATION':{
        'datasets':[{'source':'aitk_validation_items','items':clean}],
        'sigmas':list(map(float,sigmas)),'batches':len(clean),'seed':42,'aitk_resolution':size,
    }}


@SOURCES.register('aitk_validation_items')
class ValidationItems:
    def __init__(self,items):
        self.items=tuple(items)

    def scan(self):
        rows=[]
        for i,item in enumerate(self.items):
            row=image_row(item['image_path'],str(i),'validation',hash_content=False)
            row.caption_nl=item['prompt']
            rows.append(row)
        return rows

    def open(self,locator):
        if not locator.isascii() or not locator.isdecimal() or not 0<=int(locator)<len(self.items):
            raise ValueError('Invalid held-out image locator')
        return Path(self.items[int(locator)]['image_path']).read_bytes()


def isolated_validation_knobs(k,area):
    return {**k,'RESOLUTION_MODE':'resize','PLANNER_KWARGS':{},'TARGET_AREA':area,
            'UPSCALE':'to_area','CROP':'center','FLIP':False,'BATCHING':'count','BATCH_SIZE':1,
            'MAX_SAMPLES':1,'DATA_BALANCE':False,'TEXT_DROP':0.,'CAPTION':{'template':'nl'},
            'CAPTION_VARIANTS':1,'LATENT_CACHE':'off','TEXT_CACHE':'off','NUM_WORKERS':0}


@contextmanager
def isolated_validation_data(entry,enabled):
    if not enabled:
        yield
        return
    old=entry.validation_data_config
    def validation(k):
        return old(isolated_validation_knobs(k,k['VALIDATION']['aitk_resolution']**2))
    entry.validation_data_config=validation
    try:
        yield
    finally:
        entry.validation_data_config=old
