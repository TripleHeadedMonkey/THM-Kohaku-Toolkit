"""Validate the implemented train-settings subset; never launch a job."""
import json
import sys
from skins.aitk_errors import UnsupportedSettings
from core.service import JobService
from skins.aitk import AitkSkin

def main():
    try:
        value = json.load(sys.stdin)
        service = JobService(None)
        service.register_skin(AitkSkin())
        print(json.dumps(service.inspect_skin_settings('aitk', value)))
    except (ValueError, TypeError, KeyError, UnsupportedSettings) as exc:
        print(json.dumps({'ok': False, 'error': str(exc),
                          'note': 'Only the train-settings subset is supported by this prototype.'}))

if __name__ == '__main__':
    main()
