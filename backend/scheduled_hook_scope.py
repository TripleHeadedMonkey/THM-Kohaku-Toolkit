"""Install selected hooks for one worker and restore them on all exits."""
from contextlib import contextmanager


@contextmanager
def installed_hooks(patches):
    saved = []
    try:
        for owner, name, hook in patches:
            original = getattr(owner, name)
            setattr(owner, name, hook)
            saved.append((owner, name, original))
        yield
    finally:
        for owner, name, original in saved:
            setattr(owner, name, original)
