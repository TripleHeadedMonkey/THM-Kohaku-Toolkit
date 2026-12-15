"""Reject positional optimizer-state restores when the ordered adapter identity changed."""
from contextlib import contextmanager
from hashlib import sha256
import json

from kohakumoss_common.log import get_logger

KEY='aitk_optimizer_identity_v1'


def optimizer_identity(trainable,optimizer):
    """Stable names, shapes and dtypes in native group order; never reorder them."""
    if optimizer is None or not hasattr(optimizer,'param_groups'):
        return None
    by_object={id(p):(name,p) for name,p in trainable.named_trainable()}
    groups=[]
    for group in optimizer.param_groups:
        names=[]
        for param in group['params']:
            pair=by_object.get(id(param))
            if pair is None:
                # Separate native optimizer masters need an explicit semantic mapper.
                return None
            name,p=pair
            names.append([name,list(p.shape),str(p.dtype)])
        groups.append(names)
    if not groups or not any(groups):
        return None
    identity={'algorithm':type(optimizer).__module__+'.'+type(optimizer).__qualname__,
              'groups':groups}
    digest=sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {**identity,'sha256':digest}


class GuardedParts:
    def __init__(self, parts, identity):
        self.parts,self.identity=parts,identity

    def __getattr__(self,name):
        return getattr(self.parts,name)

    def __call__(self,state):
        payload=self.parts(state)
        if self.identity is not None:
            payload['state']={**payload['state'],KEY:self.identity}
        return payload

    def restore(self,payload,state):
        old=payload.get('state', {}).get(KEY)
        if old is not None and old!=self.identity:
            raise ValueError('Checkpoint optimizer parameter identity changed (algorithm, group order, names, shape or dtype); use the original profile to resume')
        if old is None and self.identity is not None:
            get_logger(__name__).warning('Legacy checkpoint has no optimizer-order identity; native restore checks still apply')
        return self.parts.restore(payload,state)


@contextmanager
def guard_optimizer_resume(entry):
    original=entry._parts

    def parts(ctx,live,names):
        inner=original(ctx,live,names)
        bundle=live[1]
        return GuardedParts(inner,optimizer_identity(ctx.built.trainable,getattr(bundle,'optimizer',None)))

    entry._parts=parts
    try:
        yield
    finally:
        entry._parts=original
