"""Compatibility adapter for the retained AI Toolkit skin; translation is incomplete."""
from aitk_bridge import inspect_job
from train_translators import translate
from core.contracts import JobRequest


class AitkSkin:
    id = 'aitk'

    def inspect_train_settings(self, settings):
        return {'ok': True, 'settings': translate(settings),
                'note': 'Only the train-settings subset was checked; the Kohaku job backend is not connected.'}

    def translate(self, payload):
        plan = inspect_job(payload)
        if not plan['ready']:
            raise ValueError('AI Toolkit job translation is incomplete: ' + '; '.join(plan['errors'] or [plan['note']]))
        return JobRequest.from_dict({'name': payload['config']['name'], 'engine': 'kohaku_moss',
                                     'settings': plan['draft'], 'skin': self.id})
