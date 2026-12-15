"""Path-keyed AI Toolkit JSON manifests backed by Kohaku's catalog scanner."""
import json
from functools import partial
from pathlib import Path

from kohakumoss_data.registry import SOURCES
from kohakumoss_data.scan.walk import Listings, WalkItem, rows_of
from kohakumoss_data.sources.base import content_stamp, is_image, probe_manifest, read_bytes
from skins.caption_source import _probe


def distinct_object(pairs):
    obj={}
    for key,value in pairs:
        if key in obj:
            raise ValueError(f'Duplicate JSON manifest key: {key}')
        obj[key]=value
    return obj


@SOURCES.register('aitk_image_manifest')
class ImageManifest:
    def __init__(self,path,extension='.txt',use_short=False,hash_content=False):
        self.path=Path(path)
        self.extension=extension
        self.use_short=use_short
        self.hash_content=hash_content

    def walk(self):
        data=json.loads(self.path.read_text(encoding='utf-8-sig'),object_pairs_hook=distinct_object)
        if not isinstance(data,dict) or not data:
            raise ValueError('MOSS image manifest must be a nonempty JSON object keyed by file path')
        seen=set()
        out=[]
        files=Listings()
        for raw,item in data.items():
            path=(self.path.parent/raw).resolve(strict=True)
            canonical=path.as_posix().casefold()
            if not path.is_file() or not is_image(path.name) or canonical in seen:
                raise ValueError(f'Duplicate or unsupported image in MOSS manifest: {raw}')
            seen.add(canonical)
            if not isinstance(item,dict):
                raise ValueError(f'MOSS manifest item must be an object: {raw}')
            name=str(path); group=str(path.parent)
            which='caption_short' if self.use_short and 'caption_short' in item else 'caption'
            sidecars=[path.with_suffix(self.extension),path.parent/('default'+self.extension),path.parent/'default.txt']
            stamp=files.stat(name)+tuple(bit for sidecar in sidecars for bit in files.stat(str(sidecar)))
            if which in item:
                if not isinstance(item[which],str):
                    raise ValueError(f'{which} must be text in MOSS manifest: {raw}')
                value=item[which].strip()
                probe=partial(probe_manifest,name,name,group,self.hash_content,1.,{'caption':value})
                key=f'{name}:{content_stamp(value)}'
            else:
                probe=partial(_probe,name,name,group,self.hash_content,self.extension,self.use_short)
                key=f'{name}:{self.extension}:{self.use_short}'
            out.append(WalkItem(key,stamp,probe))
        return out

    def scan(self):
        return rows_of(self.walk())

    def open(self,locator):
        return read_bytes(locator)
