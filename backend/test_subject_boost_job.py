import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main

import subject_boost_job as mod
from aitk_bridge import inspect_job

class Progress:
    def __init__(self): self.messages=[]
    def update(self,info): self.messages.append(info)
    def flags(self): return (False,False)

class Process:
    pid=1
    def __init__(self,status): self.status=status
    def wait(self,timeout=None): return self.status

class SubjectBoostTests(TestCase):
    def setUp(self):
        td=TemporaryDirectory();self.addCleanup(td.cleanup)
        self.root=Path(td.name)
        self.img=self.root/'dataset';self.img.mkdir()
        (self.img/'image.png').write_bytes(b'unused bytes')
        (self.img/'image.txt').write_text('Subjects: Cthulhu stands.',encoding='utf8')
        self.models=self.root/'models.json'
        models={}
        for k in mod.MODEL_KEYS:
            p=self.root/k
            if k=='comfy_root':p.mkdir()
            else:p.write_bytes(b'fake asset')
            models[k]=str(p)
        self.models.write_text(json.dumps(models),encoding='utf8')
        self.env={'KOHAKU_SUBJECT_BOOST_MODELS':str(self.models)}
    def job(self,process_options=None,**dataset):
        process={'model':{'arch':'moss_image','name_or_path':'model'},
                 'training_folder':str(self.root/'runs'),
                 'network':{'type':'lora','linear':16,'linear_alpha':16},
                 'train':{'optimizer':'adamw','batch_size':1,'steps':2,'dtype':'bf16','lr':.0001,
                          'noise_scheduler':'flowmatch','timestep_type':'linear','content_or_style':'balanced',
                          'train_unet':True,'train_text_encoder':False,'gradient_accumulation':1,'disable_sampling':True},
                 'save':{'save_every':1,'dtype':'bf16','max_step_saves_to_keep':1},
                 'sample':{'sample_every':0,'samples':[]},
                 'datasets':[{'folder_path':str(self.img),'resolution':[512],'caption_ext':'txt',**dataset}]}
        process.update(process_options or {})
        return inspect_job({'config':{'name':'subject_boost_fixture','process':[process]}})
    def test_only_opt_in_and_reject_conflict(self):
        self.assertNotIn('subject_boost',self.job()['compat'])
        got=self.job(kohaku_subject_boost=True)
        self.assertTrue(got['ready'],got['errors'])
        self.assertEqual(got['compat']['subject_boost']['strength'],.25)
        self.assertEqual(got['draft']['NUM_WORKERS'],0)
        self.assertNotEqual(got['draft']['TEXT_CACHE'],'offline')
        bad=self.job(kohaku_subject_boost=True,alpha_mask=True)
        self.assertTrue(any('Subject Boost' in e for e in bad['errors']))
        bad=self.job(kohaku_subject_boost=True,kohaku_subject_boost_strength=True)
        self.assertTrue(any('strength' in e for e in bad['errors']))
    def test_job_screen_features_translate_without_enabling_other_features(self):
        signed = {"enabled": True, "coefficient": -.25}
        name_only = {"enabled": True}
        cases = (
            ({"kohaku_signed_loss": signed}, {"signed_loss"}),
            ({"kohaku_name_only": name_only}, {"name_only"}),
            ({"kohaku_signed_loss": signed, "kohaku_name_only": name_only}, {"signed_loss", "name_only"}),
        )
        for options, expected in cases:
            with self.subTest(options=options):
                result = self.job(options)
                self.assertTrue(result["ready"], result["errors"])
                self.assertEqual(set(result["compat"]["scheduled_updates"]), expected)
                self.assertNotIn("subject_boost", result["compat"])
                self.assertFalse(result["draft"].get("CAPTION_PRIORITY_SCHEDULE"))
        self.assertNotIn("scheduled_updates", self.job()["compat"])

    def test_job_policy_and_runtime_agree_on_tested_loha_profile(self):
        from subject_boost_runtime import validate_subject_boost_config

        rows = [{"kohaku_subject_boost": True, "caption_ext": "txt"}]
        settings = {"ALGO": "loha", "OPTIMIZER": "automagic3", "OPTIMIZER_KWARGS": {"fused": False},
                    "DATASETS": [{"source": "folder", "path": str(self.img)}]}
        self.assertEqual(mod.job_policy(rows, settings, base=True)["strength"], .25)
        validate_subject_boost_config(settings, self.img)
        for kwargs in ({}, {"fused": True}, {"fused": False, "in_backward": True}):
            unsupported = settings | {"OPTIMIZER_KWARGS": kwargs}
            with self.assertRaisesRegex(ValueError, "Subject Boost"):
                mod.job_policy(rows, unsupported, base=True)
            with self.assertRaisesRegex(ValueError, "Subject Boost"):
                validate_subject_boost_config(unsupported, self.img)

    def test_missing_prerequisite_is_actionable(self):
        (self.root/'editor_vae').unlink()
        self.assertRaisesRegex(ValueError,'editor_vae',mod.host_models,env=self.env)
    def test_worker_prepares_then_reuses_and_refreshes_after_caption_edit(self):
        calls=[]
        def fake(cmd,**kw):
            calls.append(cmd)
            out=Path(cmd[cmd.index('--output')+1]);out.mkdir()
            (out/mod.MANIFEST).write_text('{}',encoding='utf8')
            return Process(0)
        helper=self.root/'fake-subject-tool.py'; helper.write_text('# test stub',encoding='utf8')
        policy={'dataset':str(self.img),'caption_ext':'txt','strength':.25}
        kwargs=dict(popen=fake,environ=self.env,preparer_path=helper)
        one=mod.prepare(policy,self.root/'runs',Progress(),**kwargs)
        repeat=mod.prepare(policy,self.root/'runs',Progress(),**kwargs)
        self.assertEqual(one,repeat)
        self.assertEqual(len(calls),1)
        (self.img/'image.txt').write_text('Subjects: Yig stands.',encoding='utf8')
        two=mod.prepare(policy,self.root/'runs',Progress(),**kwargs)
        self.assertNotEqual(one,two)
        self.assertEqual(len(calls),2)
        self.assertEqual(calls[0][-2:],['--regions','subject'])

    def test_unnamed_dataset_does_not_require_masks_or_model_config(self):
        (self.img/'image.txt').write_text('Subjects: A pale creature crouches.',encoding='utf8')
        p=Progress()
        self.assertIsNone(mod.prepare({'dataset':str(self.img),'caption_ext':'txt'},self.root/'runs',p,
                                      popen=lambda *a,**kw:self.fail('mask preparation should not start'),environ={}))
        self.assertFalse((self.root/'runs').exists())
        self.assertIn('training ordinary captions only',p.messages[-1])
if __name__=='__main__':main()
