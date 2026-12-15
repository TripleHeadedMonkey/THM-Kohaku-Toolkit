"""AI Toolkit-style virtual flip variants for ordinary image folders."""
from dataclasses import replace
from functools import partial
from io import BytesIO
from pathlib import PurePath

from PIL import Image, ImageOps
from kohakumoss_data.registry import SOURCES
from kohakumoss_data.scan.walk import WalkItem, rows_of
from kohakumoss_data.sources.folder import FolderSource

from skins.caption_source import CaptionFolder
from skins.caption_orientation import flip_caption, label_upside_down

_PREFIX = '@aitk-flip:'  # ':' is not a valid Windows filename component.
_X = Image.Transpose.FLIP_LEFT_RIGHT
_Y = Image.Transpose.FLIP_TOP_BOTTOM


def split_variant(locator):
    """Return augmentation axes and the original relative path."""
    if not locator.startswith(_PREFIX):
        return '', locator
    kind, path = locator[len(_PREFIX):].split(':', 1)
    pure = PurePath(path)
    if kind not in {'x', 'y', 'xy'} or pure.is_absolute() or '..' in pure.parts or ':' in path:
        raise ValueError('Invalid virtual flipped image locator')
    return kind, path


def flip_pixels(image, kind):
    if 'x' in kind:
        image = image.transpose(_X)
    if 'y' in kind:
        image = image.transpose(_Y)
    return image


def _variant_rows(probe, kind, flip_captions=False, upside_down=False):
    rows = probe()
    if not kind:
        return rows
    def caption_for(row):
        text=flip_caption(row.caption_nl,kind) if flip_captions else row.caption_nl
        return label_upside_down(text) if upside_down and 'y' in kind else text
    return [replace(row, locator=f'{_PREFIX}{kind}:{row.locator}',
                    caption_nl=caption_for(row),
                    extra={**row.extra, 'hash': f"aitk-flip-v1:{kind}:{row.extra['hash']}"})
            for row in rows]


def flip_kinds(flip_x, flip_y):
    return (('',) + (('x',) if flip_x else ()) + (('y',) if flip_y else ())
            + (('xy',) if flip_x and flip_y else ()))


def variant_items(items, kinds, flip_captions=False, upside_down=False):
    def scan_key(item, kind):
        direction='caption-v3:' if flip_captions and kind else ''
        orientation='upside-down-v2:' if upside_down and 'y' in kind else ''
        return f'aitk-flip-v1:{kind}:{direction}{orientation}{item.key}'
    return [WalkItem(scan_key(item,kind),item.stamp,
                     partial(_variant_rows,item.probe,kind,flip_captions,upside_down))
            for kind in kinds for item in items]


def open_variant(open_image, locator):
    kind, path = split_variant(locator)
    if not kind:
        return open_image(path)
    with Image.open(BytesIO(open_image(path))) as raw:
        image = ImageOps.exif_transpose(raw)
        if image.mode not in ('RGB', 'RGBA'):
            image = image.convert('RGBA' if 'A' in image.getbands() or 'transparency' in image.info else 'RGB')
        image = flip_pixels(image, kind)
        stream = BytesIO()
        image.save(stream, format='PNG')
        return stream.getvalue()


@SOURCES.register('aitk_flip_folder')
class FlipFolder:
    """Enumerate originals, X, Y and XY; use distinct latent identities."""
    def __init__(self, path, flip_x=False, flip_y=False, extension='.txt',
                 use_short=False, txt_as='nl', recursive=True, hash_content=False):
        self.path = path
        self.kinds = flip_kinds(flip_x, flip_y)
        if extension.lower() == '.txt':
            self.base = FolderSource(path, recursive, txt_as, hash_content)
        else:
            self.base = CaptionFolder(path, extension, recursive, txt_as, hash_content, use_short)

    def walk(self):
        return variant_items(self.base.walk(), self.kinds)

    def scan(self):
        return rows_of(self.walk())

    def open(self, locator):
        return open_variant(self.base.open, locator)
