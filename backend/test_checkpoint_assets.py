from pathlib import Path
from tempfile import TemporaryDirectory
from skins.checkpoint_assets import fingerprint_assets,require_same_assets

def main():
    with TemporaryDirectory() as folder:
        root=Path(folder)
        model=root/'transformer'
        model.mkdir()
        original=model/'a.safetensors'
        original.write_bytes(b'checkpoint fixture')
        one=fingerprint_assets({'WEIGHTS':str(root)})
        require_same_assets(one,fingerprint_assets({'WEIGHTS':str(root)}))
        original.write_bytes(b'longer model fixture')
        try:
            require_same_assets(one,fingerprint_assets({'WEIGHTS':str(root)}))
        except ValueError as exc:
            assert 'WEIGHTS' in str(exc)
        else:
            raise AssertionError('Changed strict checkpoint model must not restore')
    print('Strict checkpoint stat checks discover changed asset files without reading their contents')

if __name__=='__main__': main()
