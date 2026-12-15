"""Orchestrates explicit skin and engine components without launching training."""
from .registry import Registry


class JobService:
    def __init__(self, store):
        self.store = store
        self.engines, self.skins = Registry('engine'), Registry('skin')

    def register_engine(self, engine):
        self.engines.register(engine.id, engine)

    def register_skin(self, skin):
        self.skins.register(skin.id, skin)

    def capabilities(self):
        return {'schema_version': 1, 'skins': list(self.skins.names()),
                'engines': [self.engines.get(name).capabilities() for name in self.engines.names()],
                'execution_available': False}

    def inspect_skin_settings(self, skin, settings):
        adapter = self.skins.get(skin)
        if not hasattr(adapter, 'inspect_train_settings'):
            raise ValueError('This skin does not provide partial settings inspection')
        return adapter.inspect_train_settings(settings)

    def create_draft(self, skin, payload):
        request = self.skins.get(skin).translate(payload)
        engine = self.engines.get(request.engine)
        result = engine.validate(request.settings)
        if not result['ok']:
            return {'ok': False, 'errors': result['errors']}
        return {'ok': True, 'id': self.store.create(request.to_dict())}
