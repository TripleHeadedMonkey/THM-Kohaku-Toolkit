"""Verify exact raw cut cache, offline main captions and release ordering."""
import unittest
from types import SimpleNamespace
import torch
from caption_cuts import packed_prefill
class Encoder:
    def __init__(self): self.released=False;self.calls=[]
    def encode(self,prompts):
        assert not self.released
        self.calls.extend(prompts)
        return [torch.tensor([[len(p),sum(map(ord,p))]],dtype=torch.float32) for p in prompts]
    def release(self): self.released=True
class Texts:
    def __init__(self): self.store={}
    def key(self,text): return text
    def put(self,key,value): self.store[key]=value
class Tests(unittest.TestCase):
    def test_cache_release_before_gradients(self):
        enc=Encoder();ds=SimpleNamespace(texts=Texts(),catalog=[1],cfg=SimpleNamespace(caption_variants=1),caption=lambda *_:'master')
        built=SimpleNamespace(text_encoder=enc,sample_embeds=[1,2]);orig=lambda *args:['warm']
        def inputs(k,*args): return k['TEXT_CACHE'], enc.released
        entry=SimpleNamespace(_prewarm=orig,_inputs=inputs,build_ahead=lambda *_:1,attach_text_prewarm=lambda *_:None)
        bank={'one':dict(action_pose='pose',scene='scene',form_texture='texture',mode='mode')}
        k=dict(TEXT_CACHE='online',NUM_WORKERS=0,SAMPLE_EVERY=1,SAMPLE_PROMPTS=['preview'])
        with packed_prefill(entry,bank):
            self.assertEqual(entry._prewarm(k,built,None,None,ds,None),['warm']); self.assertTrue(enc.released)
            self.assertEqual(set(ds.texts.store),{'','master'}); self.assertTrue(torch.equal(enc.encode(['pose'])[0],torch.tensor([[4,439.]])))
            self.assertEqual(entry._inputs(k,built,None,None,None),('offline',True))
            with self.assertRaisesRegex(ValueError,'missing'): enc.encode(['unknown'])
        self.assertIs(entry._prewarm,orig); self.assertIs(entry._inputs,inputs)
if __name__=='__main__':unittest.main()
