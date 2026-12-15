from pathlib import Path
from tempfile import TemporaryDirectory
from skins.offloading import plan, slots


def main():
    assert slots(42, 0)==0 and slots(42, 1)==2 and slots(42, 0.5)==21
    assert slots(24, 0.5)==12
    for value in (-0.1, 1.1, float('nan'), True):
        try:
            slots(42, value)
            raise AssertionError('invalid percentage accepted')
        except ValueError:
            pass
    with TemporaryDirectory() as folder:
        (Path(folder) / 'config.json').write_text('{"num_hidden_layers": 24}', encoding='utf-8')
        p=plan(0.5, 0.5, plato_config=folder)
    assert p['STREAM']=='ring' and p['STREAM_RESIDENT']==21
    assert p['TEXT_ENCODE']=={'memory':'ring','stream_resident':12}
    zero=plan(0,0)
    assert zero['STREAM']=='off' and zero['TEXT_ENCODE']['memory']=='resident'
    print('Offload percentages map to bounded Kohaku streaming slots')


if __name__ == '__main__':
    main()
