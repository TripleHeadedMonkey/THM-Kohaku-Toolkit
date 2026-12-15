"""Versioned job envelope: a skin describes a request; an engine validates it."""
from dataclasses import dataclass
import json
from typing import Any

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class JobRequest:
    name: str
    engine: str
    settings: dict[str, Any]
    skin: str = 'native'
    version: int = SCHEMA_VERSION

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise ValueError('Job must be an object')
        unknown = set(value) - {'version', 'name', 'engine', 'settings', 'skin'}
        if unknown:
            raise ValueError('Unknown job fields: ' + ', '.join(sorted(unknown)))
        version = value.get('version', SCHEMA_VERSION)
        name, engine, skin, settings = value.get('name'), value.get('engine'), value.get('skin', 'native'), value.get('settings')
        if type(version) is not int or version != SCHEMA_VERSION:
            raise ValueError('Unsupported job schema version')
        for key, val in (('name', name), ('engine', engine), ('skin', skin)):
            if not isinstance(val, str) or not val.strip() or len(val) > 200:
                raise ValueError(f'{key} must be a nonempty string of at most 200 characters')
        if not isinstance(settings, dict):
            raise ValueError('settings must be an object')
        json.dumps(settings, allow_nan=False)  # reject non-JSON values and NaNs
        return cls(name.strip(), engine.strip(), settings, skin.strip(), version)

    def to_dict(self):
        return {'version': self.version, 'name': self.name, 'engine': self.engine,
                'settings': self.settings, 'skin': self.skin}
