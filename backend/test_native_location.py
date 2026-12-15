from pathlib import Path
from tempfile import TemporaryDirectory
from engines.native_location import native_home,native_script


def main():
    with TemporaryDirectory() as tmp:
        home=Path(tmp)/'moved trainer'
        scripts=home/'scripts'/'train'
        scripts.mkdir(parents=True)
        expected=scripts/'moss.py'
        expected.write_text('# Fixture, never launched',encoding='utf-8')
        e={'KOHAKU_MOSS_HOME':str(home)}
        assert native_home(e)==home
        assert native_script('train/moss.py',e)==expected.resolve()
        for invalid in ('../moss.py','train/missing.py','train/notpython.exe'):
            try: native_script(invalid,e)
            except ValueError: pass
            else: raise AssertionError('Invalid native script accepted')
    try: native_home({'KOHAKU_MOSS_HOME':'relative'})
    except ValueError: pass
    else: raise AssertionError('Relative host path accepted')
    print('Native location honors spaced absolute paths and confines scripts to the selected trainer')


if __name__=='__main__':
    main()
