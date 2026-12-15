"""Host-level paths only; job payloads cannot select an executable or trainer checkout."""
import os
from pathlib import Path


def native_home(environ=None):
    e=os.environ if environ is None else environ
    value=e.get('KOHAKU_MOSS_HOME','').strip()
    if value:
        location=Path(value).expanduser()
        if not location.is_absolute():
            raise ValueError('KOHAKU_MOSS_HOME must be an absolute native trainer directory')
        return location
    return Path.home()/'KohakuMossTrainer'


def native_script(relative,environ=None):
    home=native_home(environ).resolve()
    requested=Path(relative)
    if requested.is_absolute() or '..' in requested.parts:
        raise ValueError('Native script must be relative to the trainer scripts directory')
    file=(home/'scripts'/requested).resolve()
    if home/'scripts' not in file.parents or file.suffix!='.py':
        raise ValueError('Native script must be a local Python file inside trainer scripts')
    if not file.is_file():
        raise ValueError(f'Kohaku native script not found: {requested.as_posix()}. Set KOHAKU_MOSS_HOME to the installed trainer checkout.')
    return file
