"""Folder source with an explicit per-dataset caption extension."""
import os
import json
from functools import partial

from kohakumoss_data.registry import SOURCES
from kohakumoss_data.scan.walk import WalkItem
from kohakumoss_data.sources.base import image_row, read_text
from kohakumoss_data.sources.folder import FolderSource


def caption_text(caption, path, use_short=False):
    if caption is not None and str(path).lower().endswith('.json'):
        data = json.loads(caption)
        if not isinstance(data, dict):
            raise ValueError(f'JSON caption must be an object: {path}')
        if use_short and 'caption_short' in data:
            if not isinstance(data['caption_short'], str):
                raise ValueError(f'JSON caption_short must be text: {path}')
            return data['caption_short']
        if not isinstance(data.get('caption'), str):
            raise ValueError(f'JSON caption needs a text caption field: {path}')
        return data['caption']
    return caption


def _probe(full, locator, group, hash_content, extension, use_short):
    row = image_row(full, locator, group, hash_content)
    caption_path = os.path.splitext(full)[0] + extension
    caption = read_text(caption_path)
    if caption is None:
        caption_path = os.path.join(os.path.dirname(full), 'default' + extension)
        caption = read_text(caption_path)
    if caption is None:
        caption_path = os.path.join(os.path.dirname(full), 'default.txt')
        caption = read_text(caption_path)
    row.caption_nl = caption_text(caption, caption_path, use_short)
    return [row]


@SOURCES.register('aitk_caption_folder')
class CaptionFolder(FolderSource):
    def __init__(self, path, extension, recursive=True, txt_as='nl', hash_content=False, use_short=False):
        super().__init__(path, recursive, txt_as, hash_content)
        self.extension = extension
        self.use_short = use_short

    def walk(self):
        result = []
        for item in super().walk():
            full = os.path.join(self.path, item.key)
            group = os.path.dirname(item.key)
            sidecar = os.path.splitext(full)[0] + self.extension
            def stamp_of(path):
                try:
                    stat = os.stat(path)
                    return stat.st_size, stat.st_mtime_ns
                except FileNotFoundError:
                    return -1, -1
            # Keep Kohaku's standard eight-field stamp shape for the scanner cache.
            stamp = (item.stamp[:2] + stamp_of(sidecar)
                     + stamp_of(os.path.join(os.path.dirname(full), 'default' + self.extension))
                     + stamp_of(os.path.join(os.path.dirname(full), 'default.txt')))
            # Include the extension in the scan key, while retaining the actual image locator.
            key = self.extension + (':short:' if self.use_short else ':full:') + item.key
            result.append(WalkItem(key, stamp, partial(_probe, full, item.key, group, self.hash_content, self.extension, self.use_short)))
        return result
