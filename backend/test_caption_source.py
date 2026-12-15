import tempfile
from pathlib import Path
from PIL import Image
from skins.caption_source import CaptionFolder


def test_custom_caption_and_cache_stamp():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        Image.new('RGB', (16, 16)).save(root / 'a.png')
        (root / 'a.txt').write_text('wrong caption', encoding='utf-8')
        (root / 'a.prompt').write_text('first caption', encoding='utf-8')
        source = CaptionFolder(str(root), '.prompt')
        item = source.walk()[0]
        assert item.probe()[0].caption_nl == 'first caption'
        (root / 'a.prompt').write_text('changed caption', encoding='utf-8')
        updated = source.walk()[0]
        assert item.stamp != updated.stamp
        assert updated.probe()[0].caption_nl == 'changed caption'
        (root / 'a.prompt').unlink()
        assert source.walk()[0].probe()[0].caption_nl is None
        (root / 'default.txt').write_text('folder fallback', encoding='utf-8')
        assert source.walk()[0].probe()[0].caption_nl == 'folder fallback'
        (root / 'default.prompt').write_text('extension fallback', encoding='utf-8')
        assert source.walk()[0].probe()[0].caption_nl == 'extension fallback'
        (root / 'a.json').write_text('{"caption":"a JSON caption"}', encoding='utf-8')
        assert CaptionFolder(str(root), '.json').walk()[0].probe()[0].caption_nl == 'a JSON caption'
        (root / 'a.json').write_text('{"caption":"long", "caption_short":"brief"}', encoding='utf-8')
        assert CaptionFolder(str(root), '.json', use_short=True).walk()[0].probe()[0].caption_nl == 'brief'
        (root / 'a.json').write_text('{"caption_short":"short only"}', encoding='utf-8')
        assert CaptionFolder(str(root), '.json', use_short=True).walk()[0].probe()[0].caption_nl == 'short only'
        from skins.live_tag_operations import TagCaption
        import numpy as np
        (root / 'a.json').write_text('{"caption":"long full text","caption_short":"short, remove"}',encoding='utf-8')
        row=CaptionFolder(str(root), '.json', use_short=True).walk()[0].probe()[0]
        assert TagCaption(dropout=1.,keep=1).render(row,np.random.default_rng(0))=='short'
        (root / 'a.json').write_text('{"caption":17}', encoding='utf-8')
        try:
            CaptionFolder(str(root), '.json').walk()[0].probe()
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid JSON caption was accepted')
