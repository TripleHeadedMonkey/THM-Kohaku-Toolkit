"""Paired edit source with selectable instruction sidecars."""
from kohakumoss_data.registry import SOURCES
from kohakumoss_data.scan.walk import WalkItem
from kohakumoss_data.sources.edit_pairs import EditPairsSource
from kohakumoss_data.sources.base import image_row, is_image
from skins.caption_source import caption_text
from functools import partial
import hashlib
import struct
import json


def _scan_all(source):
    return list(source.scan())


@SOURCES.register('edit_pairs')
class CaptionedEditPairs(EditPairsSource):
    def __init__(self, path, extension='.txt', use_short=False, default_caption='', **kwargs):
        super().__init__(path, **kwargs)
        self.extension, self.use_short = extension, use_short
        self.default_caption = default_caption

    def scan(self):
        if self.path.is_dir() or not self.default_caption:
            yield from super().scan()
            return
        with self.path.open(encoding='utf-8-sig') as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                    source = (self.path.parent / entry['source']).resolve(strict=True)
                    target = (self.path.parent / entry['target']).resolve(strict=True)
                    instruction = entry.get('instruction') or self.default_caption
                    if not source.is_file() or not target.is_file() or not isinstance(instruction, str) or not instruction.strip():
                        raise ValueError('source, target and instruction must be valid and nonempty')
                    row = image_row(str(target), str(target), '', False)
                    row.caption_nl, row.extra['edit_reference'] = instruction.strip(), str(source)
                    yield row
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    raise ValueError(f'{self.path}:{number}: {exc}') from exc

    def walk(self):
        # The upstream edit source has no change-aware scan. Fingerprint all pair
        # files so edits, additions and deletions invalidate its catalog record.
        digest = hashlib.sha256()
        if self.path.is_dir():
            paths = sorted(p for p in self.path.rglob('*') if p.is_file())
        else:
            paths = [self.path]
            with self.path.open(encoding='utf-8-sig') as handle:
                for line in handle:
                    if line.strip():
                        entry = json.loads(line)
                        paths.extend((self.path.parent / entry[k]).resolve(strict=True) for k in ('source', 'target'))
        for path in paths:
            stat = path.stat()
            digest.update(str(path).encode('utf-8'))
            digest.update(f'\0{stat.st_size}:{stat.st_mtime_ns}\0'.encode('ascii'))
        stamp = struct.unpack('<8I', digest.digest())
        return [WalkItem('scan', stamp, partial(_scan_all, self))]

    def _scan_folders(self):
        def index(folder):
            if not folder.is_dir():
                raise ValueError(f'Edit image folder does not exist: {folder}')
            result = {}
            for image in sorted(folder.rglob('*')):
                if image.is_file() and is_image(image.name):
                    key = image.relative_to(folder).with_suffix('').as_posix().casefold()
                    if key in result:
                        raise ValueError(f'Ambiguous edit image pair: {image}')
                    result[key] = image
            return result
        source_root, target_root = self.path / self.source_dir, self.path / self.target_dir
        caption_root = target_root if self.caption_dir is None else self.path / self.caption_dir
        sources, targets = index(source_root), index(target_root)
        if not sources or sources.keys() != targets.keys():
            raise ValueError('Edit folders must contain matching, nonempty source and target image sets')
        for key, target in targets.items():
            caption = caption_root / target.relative_to(target_root).with_suffix(self.extension)
            try:
                instruction = caption_text(caption.read_text(encoding='utf-8-sig').strip(), caption, self.use_short)
            except OSError as exc:
                if not self.default_caption:
                    raise ValueError(f'Missing edit instruction: {caption}') from exc
                instruction = self.default_caption
            if not instruction or not instruction.strip():
                instruction = self.default_caption
            if not instruction or not instruction.strip():
                raise ValueError(f'Empty edit instruction: {caption}')
            row = image_row(str(target), str(target), '', False)
            row.caption_nl, row.extra['edit_reference'] = instruction.strip(), str(sources[key])
            yield row
