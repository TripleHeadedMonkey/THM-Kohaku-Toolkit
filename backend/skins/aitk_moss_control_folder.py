"""Catalog the target image and ordered raw reference paths separately."""
from dataclasses import replace
from functools import partial
from pathlib import Path

from kohakumoss.training.edit_mode.aitk_controls import ControlFolders
from kohakumoss_data.registry import SOURCES
from kohakumoss_data.scan.walk import Listings, WalkItem, rows_of, listing
from kohakumoss_data.sources.folder import FolderSource
from kohakumoss_data.seeds import text_hash, rng_of
from kohakumoss_data.sources.base import is_image
from skins.caption_source import CaptionFolder
from skins.flip_source import flip_kinds, open_variant, variant_items


def _with_references(probe, references, pool_size=0):
    return [replace(row,extra={**row.extra,'aitk_edit_references':list(references),
                               'aitk_same_folder_count':pool_size})
            for row in probe()]


def pick_same_folder(pool,target,count,*coordinates):
    rest=[name for name in pool if name!=target]
    options=rest or list(pool)
    if not options:
        raise ValueError(f'MOSS edit target has no usable same-folder references: {target}')
    rng=rng_of('aitk-edit-references-v1',*coordinates)
    return [options[int(i)] for i in rng.choice(len(options),min(len(options),count),replace=False)]



@SOURCES.register('aitk_moss_control_folder')
class MossControlFolder:
    """The AITK target tree with control images matched by stem and slot order."""
    def __init__(self,path,control_paths,extension='.txt',use_short=False,txt_as='nl',
                 recursive=True,hash_content=False,require_controls=True,same_folder_count=0,
                 flip_x=False,flip_y=False,flip_captions=False,caption_upside_down=False,native_sidecars=False):
        self.path=path
        self.names=tuple(control_paths)
        self.require=require_controls
        self.same_count=same_folder_count
        self.native_sidecars=native_sidecars
        self.kinds=flip_kinds(flip_x,flip_y)
        self.flip_captions=flip_captions
        self.caption_upside_down=caption_upside_down
        if extension=='.txt':
            self.base=FolderSource(path,recursive,txt_as,hash_content)
        else:
            self.base=CaptionFolder(path,extension,recursive,txt_as,hash_content,use_short)

    def walk(self):
        controls=ControlFolders(tuple(Path(name) for name in self.names)) if not self.same_count else None
        stats=Listings()
        out=[]
        for item in self.base.walk():
            if self.native_sidecars and Path(item.key).stem.casefold().endswith('-masklabel'):
                continue
            refs=tuple(str(path) for path in controls.for_target(item.key,required=self.require)) if controls else ()
            ref_key=text_hash('aitk-control-slots-v1',refs,self.same_count) if self.same_count else text_hash('aitk-control-slots-v1',refs)
            fingerprints=tuple(v for name in refs for v in stats.stat(name))
            out.append(WalkItem(f'{ref_key}:{item.key}',item.stamp+fingerprints,
                                partial(_with_references,item.probe,refs,self.same_count)))
        # Raw MOSS vision and reference latents use the original ordered inputs.
        # Only the target is augmented, as in the public raw-control loader.
        return variant_items(out,self.kinds,self.flip_captions,self.caption_upside_down) if len(self.kinds)>1 else out

    def scan(self):
        return rows_of(self.walk())

    def open(self, locator):
        return open_variant(self.base.open,locator) if len(self.kinds)>1 else self.base.open(locator)


class FolderReferencePool:
    def __init__(self):
        self.cache={}
    def paths(self,target,count,*coordinates):
        target=Path(target).resolve()
        parent=target.parent
        stamp=parent.stat().st_mtime_ns
        if parent not in self.cache or self.cache[parent][0]!=stamp:
            entries=listing(str(parent))
            pool=[str(parent/n) for n in entries.names
                  if is_image(n) and n not in entries.dirs and not n.startswith('.')]
            self.cache[parent]=(stamp,pool)
        return pick_same_folder(self.cache[parent][1],str(target),count,*coordinates)
