from io import BytesIO
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np

def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
        name = tmp.name
    try:
        os.replace(name,path)
    finally:
        Path(name).unlink(missing_ok=True)

def png(path, image):
    b=BytesIO()
    image.save(b,format="PNG")
    atomic(path,b.getvalue())

def trim_detached(alpha,head):
    x,y,z,t=head
    n,l=cv2.connectedComponents((alpha>=128).astype('uint8'),connectivity=8)
    if n<=2: return alpha,[]
    votes=np.bincount(l[y:t,x:z].ravel(),minlength=n)
    votes[0]=0
    owner=int(votes.argmax())
    if votes[owner]<max(1,.17*(z-x)*(t-y)):return alpha,[]
    dist=cv2.distanceTransform((l!=owner).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    keep=np.zeros_like(alpha,dtype=bool)
    removed=[]
    discard=np.zeros_like(alpha,dtype=bool)
    for i in range(1,n):
        b=l==i
        gap=float(dist[b].min())
        if i!=owner and votes[i]==0 and gap>=max(8,.7*min(z-x,t-y)):
            discard|=b
            removed.append({'pixels':int(b.sum()),'gap':round(gap,2)})
        else: keep|=b
    if not removed:return alpha,[]
    support=cv2.dilate(keep.astype('uint8'),np.ones((5,5),np.uint8))>0
    drop=(cv2.dilate(discard.astype('uint8'),np.ones((5,5),np.uint8))>0)&~support
    drop[y:t,x:z]=False
    return np.where(drop,0,alpha).astype('uint8'),removed
