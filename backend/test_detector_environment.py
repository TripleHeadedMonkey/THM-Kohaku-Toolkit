import os
from skins.detector_environment import detector_environment


def test_detector_root_is_restored():
    before = os.environ.get('INSIGHTFACE_HOME')
    try:
        with detector_environment('test-root'):
            assert os.environ['INSIGHTFACE_HOME'] == 'test-root'
            raise RuntimeError('test')
    except RuntimeError:
        pass
    assert os.environ.get('INSIGHTFACE_HOME') == before
