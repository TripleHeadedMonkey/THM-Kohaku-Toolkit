import json
from pathlib import Path
from tempfile import TemporaryDirectory
from engines.host_settings import default_convrot_text_encoder


def main():
    with TemporaryDirectory() as directory:
        root=Path(directory)
        cfg=root/'host.json'
        first=root/'first.safetensors'; first.touch()
        second=root/'second.safetensors'; second.touch()
        assert default_convrot_text_encoder(cfg,{}) == ''
        cfg.write_text(json.dumps({'convrot_text_encoder':str(first)}),encoding='utf-8')
        assert default_convrot_text_encoder(cfg,{}) == str(first.resolve())
        assert default_convrot_text_encoder(cfg,{'KOHAKU_CONVROT_TEXT_ENCODER':str(second)}) == str(second.resolve())
        cfg.write_text('{"convrot_text_encoder":"missing"}',encoding='utf-8')
        try: default_convrot_text_encoder(cfg,{})
        except ValueError: pass
        else: raise AssertionError('invalid default path was accepted')


if __name__=='__main__': main()
