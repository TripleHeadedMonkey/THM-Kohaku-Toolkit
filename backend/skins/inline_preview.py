"""AI Toolkit inline options for MOSS preview prompts, no shell execution."""
import re

FLAGS={'n':('neg',str),'w':('width',int),'h':('height',int),'d':('seed',int),
       'seed':('seed',int),'l':('guidance_scale',float),'cfg':('guidance_scale',float),
       's':('sample_steps',int),'steps':('sample_steps',int),'m':('network_multiplier',float),
       'network_multiplier':('network_multiplier',float),'ctrl_img':('ctrl_img',str),
       'ctrl_idx':('ctrl_idx',int),'frames':('num_frames',int),'num_frames':('num_frames',int),
       'fps':('fps',int)}
PATTERN=re.compile(r'(?<!\S)--([a-zA-Z][a-zA-Z0-9_]*)(?=\s|$)')


def parse_inline_preview(row):
    if not isinstance(row,dict) or not isinstance(row.get('prompt'),str):
        return row
    text=row['prompt']
    matches=list(PATTERN.finditer(text))
    if not matches:
        return row
    spec={**row,'prompt':text[:matches[0].start()].strip()}
    for i,option in enumerate(matches):
        flag=option.group(1)
        if flag not in FLAGS:
            raise ValueError(f'Inline MOSS preview option is not mapped: --{flag}')
        raw=text[option.end():matches[i+1].start() if i+1<len(matches) else len(text)].strip()
        key,cast=FLAGS[flag]
        try:
            spec[key]=cast(raw)
        except ValueError as exc:
            raise ValueError(f'Invalid inline preview value for --{flag}') from exc
    return spec
