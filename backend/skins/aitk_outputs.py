"""Explicit AI Toolkit-to-Kohaku output mappings for the supported subset."""
from math import isfinite
from skins.aitk_errors import UnsupportedSettings
from skins.inline_preview import parse_inline_preview


def _fields(value, allowed, kind):
    if not isinstance(value, dict):
        raise UnsupportedSettings(f'{kind} must be an object')
    unknown = set(value) - allowed
    if unknown:
        raise UnsupportedSettings(f'Unmapped {kind} settings: ' + ', '.join(sorted(unknown)))


def _preview_rows(sample):
    if 'samples' in sample:
        if not isinstance(sample['samples'],list):
            raise UnsupportedSettings('Preview samples must be a list')
        return [parse_inline_preview(row) for row in sample['samples']]
    prompts=sample.get('prompts',[])
    if not isinstance(prompts,list) or not all(isinstance(x,str) for x in prompts):
        raise UnsupportedSettings('Legacy preview prompts must be a list of strings')
    return [parse_inline_preview({'prompt':x}) for x in prompts]


def official_preview_inputs(sample,*,include_vision=False):
    """Strip reference paths from generic preview validation without dropping their order."""
    if not isinstance(sample,dict):
        return (sample,None,None) if include_vision else (sample,None)
    keys=('ctrl_img','ctrl_img_1','ctrl_img_2','ctrl_img_3')
    clean,controls,vision=[],[],[]
    for row in _preview_rows(sample):
        if not isinstance(row,dict):
            raise UnsupportedSettings('Official MOSS edit preview rows must be objects')
        raw=[]
        for key in keys:
            v=row.get(key)
            if v is not None and v!='':
                if not isinstance(v,str) or not v.strip():
                    raise UnsupportedSettings('Official MOSS edit preview reference paths must be text')
                raw.append(v)
        controls.append(list(dict.fromkeys(raw)))
        vision.append([v for j,v in enumerate(raw) if j==0 or v!=raw[j-1]])
        clean.append({k:v for k,v in row.items() if k not in keys})
    result=({**sample,'samples':clean},controls)
    return (*result,vision if controls!=vision else None) if include_vision else result


def preview_format(values):
    name=values.get('format','png')
    if not isinstance(name,str) or name.lower() not in ('png','jpg','jpeg','webp'):
        raise UnsupportedSettings('MOSS previews can be PNG, JPEG, or WebP')
    return 'jpg' if name.lower()=='jpeg' else name.lower()


def preview(sample):
    if not isinstance(sample,dict):
        raise UnsupportedSettings('Preview settings must be an object')
    sample={'width':1024,'height':1024,'seed':0,'guidance_scale':3.,**sample}
    _fields(sample, {'sampler', 'sample_every', 'width', 'height', 'samples', 'prompts', 'neg', 'seed',
                     'walk_seed', 'guidance_scale', 'sample_steps', 'sigmas','network_multiplier','num_inference_steps', 'sample_start_step', 'num_frames', 'fps','format'}, 'preview')
    if 'num_inference_steps' in sample:
        if 'sample_steps' in sample and sample['sample_steps'] != sample['num_inference_steps']:
            raise UnsupportedSettings('Preview step fields conflict')
        sample = {**sample, 'sample_steps':sample['num_inference_steps']}
    preview_format(sample)
    start=sample.get('sample_start_step',0)
    if type(start) is not int or start<0:
        raise UnsupportedSettings('Periodic preview start must be a nonnegative integer')
    if sample.get('sampler', 'flowmatch') != 'flowmatch':
        raise UnsupportedSettings('Only flowmatch preview sampling is mapped')
    if type(sample.get('walk_seed', False)) is not bool:
        raise UnsupportedSettings('walk_seed must be a boolean')
    if sample.get('num_frames', 1) != 1:
        raise UnsupportedSettings('Video preview is not supported')
    prompts, seeds, sizes = [], [], []
    current_seed = sample.get('seed')
    for i, item in enumerate(_preview_rows(sample)):
        _fields(item, {'prompt','seed','width','height','neg','guidance_scale','sample_steps','network_multiplier','sigmas','num_frames','fps','ctrl_idx'}, 'individual preview')
        if not isinstance(item.get('prompt'), str):
            raise UnsupportedSettings('Each preview requires a text prompt')
        if item.get('num_frames',1)!=1 or item.get('ctrl_idx',0)!=0:
            raise UnsupportedSettings('Only still MOSS previews without indexed control frames are supported')
        if sample.get('walk_seed', False):
            if type(sample.get('seed')) is not int:
                raise UnsupportedSettings('seed must be an integer')
            current_seed = sample['seed'] + i
        if item.get('seed') is not None:
            current_seed = item['seed']
        if type(current_seed) is not int or current_seed < 0:
            raise UnsupportedSettings('Preview seeds must be nonnegative integers')
        width = item.get('width') if item.get('width') is not None else sample.get('width')
        height = item.get('height') if item.get('height') is not None else sample.get('height')
        if any(type(v) is not int or v < 1 or v % 16 for v in (width, height)):
            raise UnsupportedSettings('Individual preview dimensions must be positive multiples of 16')
        prompts.append(item['prompt'])
        seeds.append(current_seed)
        sizes.append([height, width])
    every = sample.get('sample_every', 0)
    width, height = sample.get('width'), sample.get('height')
    steps, seed = sample.get('sample_steps',30), sample.get('seed')
    for key, value, minimum in (('sample_every', every, 0), ('width', width, 1),
                                ('height', height, 1), ('sample_steps', steps, 1), ('seed', seed, 0)):
        if type(value) is not int or value < minimum:
            raise UnsupportedSettings(f'{key} must be an integer >= {minimum}')
    if every and not prompts:
        raise UnsupportedSettings('Periodic previews require at least one prompt')
    guidance = sample.get('guidance_scale', 3.0)
    if type(guidance) not in (float,int) or not isfinite(guidance) or guidance<0:
        raise UnsupportedSettings('guidance_scale must be a finite nonnegative number')
    if width % 16 or height % 16:
        raise UnsupportedSettings('Preview width and height must be multiples of 16')
    if not isinstance(sample.get('neg', ''), str):
        raise UnsupportedSettings('Preview negative prompt must be text')
    sample_size = [height, width] if not sizes or all(size == [height, width] for size in sizes) else sizes
    return {'SAMPLE_EVERY': every, 'SAMPLE_PROMPTS': prompts, 'SAMPLE_NEGATIVE': sample.get('neg', ''),
            'SAMPLE_SIZE': sample_size, 'SAMPLE_STEPS': steps, 'SAMPLE_CFG': guidance,
            'SAMPLE_SEEDS': seeds}


def normalize_sample_sigmas(value):
    if value is None:
        return None
    if type(value) in (int,float):
        value=[value]
    if not isinstance(value,(tuple,list)) or any(type(x) not in (int,float) or not isfinite(x) or not 0<=x<=1000 for x in value):
        raise UnsupportedSettings('Preview sigmas must be finite numbers in 0..1 or 0..1000')
    if not value:
        return None
    scale=1000. if max(value)>1. else 1.
    result=sorted({x/scale for x in value if x>0},reverse=True)
    if not result:
        raise UnsupportedSettings('Preview sigmas need at least one noise level above zero')
    return result


def preview_options(sample):
    """Sanitize optional per-prompt settings without passing them as native knobs."""
    if not sample:
        return None
    result=[]
    for item in _preview_rows(sample):
        options={}
        sigmas=normalize_sample_sigmas(item.get("sigmas",sample.get("sigmas")))
        if sigmas is not None:
            options["sigmas"]=sigmas
        for key,default in (('neg',sample.get('neg','')),('guidance_scale',sample.get('guidance_scale',3.)),
                            ('sample_steps',sample.get('sample_steps',sample.get('num_inference_steps'))),('network_multiplier',1.)):
            v=item.get(key,sample.get("network_multiplier") if key=="network_multiplier" else None)
            if v is None:
                continue
            if key=='neg':
                if not isinstance(v,str):
                    raise UnsupportedSettings('Individual negative prompt must be text')
            elif key=='sample_steps':
                if type(v) is not int or v<1:
                    raise UnsupportedSettings('Individual preview steps must be a positive integer')
            elif key=='guidance_scale':
                if type(v) not in (float,int) or not isfinite(v) or v<0:
                    raise UnsupportedSettings('Individual guidance must be finite and nonnegative')
            elif key=='network_multiplier':
                # The original form emitted this field as a number-like string.
                if type(v) not in (float,int,str):
                    raise UnsupportedSettings('Individual adapter strength must be numeric')
                try:
                    v=float(v)
                except ValueError as exc:
                    raise UnsupportedSettings('Individual adapter strength must be numeric') from exc
                if not isfinite(v):
                    raise UnsupportedSettings('Individual adapter strength must be finite')
            if v!=default:
                options[key]=v
        result.append(options)
    return result if any(result) else None


def save_dtype_for(options):
    name=options.get('dtype','bf16')
    return {'bfloat16':'bf16','float16':'fp16','float32':'fp32'}.get(name,name) if isinstance(name,str) else name


def save(save):
    _fields(save, {'save_every', 'max_step_saves_to_keep', 'save_format', 'push_to_hub', 'dtype',
                   'hf_private','hf_repo_id'}, 'save')
    if save_dtype_for(save) not in ('bf16', 'fp16', 'fp32'):
        raise UnsupportedSettings('Adapter export dtype must be BF16, FP16 or FP32')
    if save.get('push_to_hub', False):
        raise UnsupportedSettings('Publishing checkpoints to a model hub is not mapped')
    if save.get('save_format','safetensors') not in ('comfy','safetensors','diffusers'):
        raise UnsupportedSettings('This adapter save format is not mapped')
    every, keep = save.get('save_every',1000), save.get('max_step_saves_to_keep',5)
    if type(every) is not int or every < 0 or type(keep) is not int or keep < 0:
        raise UnsupportedSettings('Save interval and retention must be nonnegative integers')
    return {'SAVE_EVERY': every, 'KEEP_LAST': keep, 'SAVE_FORMAT': 'comfy',
            'CHECKPOINT_EXPORT': True, 'FINAL_CHECKPOINT': True}
