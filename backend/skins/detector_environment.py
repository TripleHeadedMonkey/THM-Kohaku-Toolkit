"""Set a job-local InsightFace model root for detector subprocesses."""
import os
from contextlib import contextmanager


@contextmanager
def detector_environment(root):
    if not root:
        yield
        return
    previous = os.environ.get('INSIGHTFACE_HOME')
    os.environ['INSIGHTFACE_HOME'] = root
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop('INSIGHTFACE_HOME', None)
        else:
            os.environ['INSIGHTFACE_HOME'] = previous
