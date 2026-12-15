"""Structured caption fallback for native Prompt Poker priority jobs."""
from dataclasses import replace
from functools import partial
from hashlib import sha256

from kohakumoss.training.caption_priority import variants
from kohakumoss_data.registry import SOURCES
from kohakumoss_data.scan.walk import WalkItem, rows_of
from kohakumoss_data.sources.folder import FolderSource

from skins.caption_source import CaptionFolder
from skins.flip_source import FlipFolder


def fallback_rows(probe, fallback):
    out = []
    for row in probe():
        if not row.caption_nl or not row.caption_nl.strip():
            row = replace(row, caption_nl=fallback)
        out.append(row)
    return out


@SOURCES.register('aitk_priority_fallback_folder')
class PriorityFallbackFolder:
    """Supply the default before native planning and priority variant extraction."""
    def __init__(self, path, fallback_caption, extension='.txt', use_short=False,
                 txt_as='nl', flip_x=False, flip_y=False, recursive=True, hash_content=False):
        self.path = path
        self.fallback = fallback_caption.strip()
        variants(self.fallback)  # Reject defaults that cannot yield all native branches.
        self.identity = sha256(self.fallback.encode('utf-8')).hexdigest()[:20]
        if flip_x or flip_y:
            self.base = FlipFolder(path, flip_x, flip_y, extension, use_short,
                                   txt_as, recursive, hash_content)
        elif extension.lower() == '.txt':
            self.base = FolderSource(path, recursive, txt_as, hash_content)
        else:
            self.base = CaptionFolder(path, extension, recursive, txt_as, hash_content, use_short)

    def walk(self):
        return [WalkItem(f'aitk-priority-default-v1:{self.identity}:{item.key}', item.stamp,
                         partial(fallback_rows, item.probe, self.fallback))
                for item in self.base.walk()]

    def scan(self):
        return rows_of(self.walk())

    def open(self, locator):
        return self.base.open(locator)
