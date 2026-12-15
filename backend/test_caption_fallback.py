"""Exercise the registered fallback with real Kohaku folder and paired sources."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

import skins.caption_fallback
from kohakumoss_data.caption.template import build_template
from kohakumoss_data.sources.folder import FolderSource


def main():
    template = build_template({'template': 'aitk_default_caption', 'default': 'fallback subject'})
    rng = np.random.default_rng(9)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        Image.new('RGB', (32, 32), 'red').save(root / 'a.png')
        Image.new('RGB', (32, 32), 'blue').save(root / 'b.png')
        (root / 'b.txt').write_text('blue subject', encoding='utf-8')
        rows = list(FolderSource(str(root), recursive=False, txt_as='nl').scan())
        assert [template.render(row, rng) for row in rows] == ['fallback subject', 'blue subject']
        with_trigger = build_template({'template': 'aitk_default_caption', 'default': 'fallback subject', 'trigger':'testword'})
        assert with_trigger.render(rows[0], rng) == 'testword fallback subject'
        rows[1].caption_nl = '[trigger], blue [name]'
        assert with_trigger.render(rows[1], rng) == 'testword, blue testword'
        rows[1].caption_nl = 'already testword'
        assert with_trigger.render(rows[1], rng) == 'already testword'
        rows[1].caption_nl = 'Prose,  with an exact comma.\nSecond line.'
        assert with_trigger.render(rows[1], rng) == 'testword Prose,  with an exact comma.\nSecond line.'
        reg = build_template({'template':'aitk_default_caption', 'trigger':'testword', 'prepend_trigger':False})
        assert reg.render(rows[1], rng) == rows[1].caption_nl
        rows[1].caption_nl = 'explicit [name]'
        assert reg.render(rows[1], rng) == 'explicit testword'
    estimates = template.estimate_chars(SimpleNamespace(chars={'nl_chars': np.array([0, 4, 30])}))
    assert estimates.tolist() == [16, 16, 30]
    print('Registered default-caption template works with Kohaku folder sources')


if __name__ == '__main__':
    main()
