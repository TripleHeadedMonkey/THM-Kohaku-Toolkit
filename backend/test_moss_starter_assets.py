"""Public MOSS starter-model download planning without network or real weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from engines.moss_starter_assets import (REPO, REVISION, FILES, normalize_model_page,
                                         asset_plan, browse_existing, download_assets)

PROFILE = {'model_asset_variant':'base','convrot_transformer':True,'convrot_text':True}


class MossStarterAssetsTests(unittest.TestCase):
    @staticmethod
    def put(root, asset):
        file = root / asset['path']
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open('wb') as out:
            out.truncate(asset['bytes'])
        return file

    def test_link_and_unsupported_profiles(self):
        self.assertEqual(normalize_model_page('https://huggingface.co/' + REPO + '/'), REPO)
        for bad in ('http://huggingface.co/' + REPO, 'https://huggingface.co.evil/' + REPO,
                    'https://huggingface.co/' + REPO + '/resolve/main/weight', 'https://huggingface.co/../repo'):
            with self.assertRaises(ValueError):
                normalize_model_page(bad)
        for profile in ({**PROFILE,'convrot_text':False},{**PROFILE,'model_asset_variant':'sft'},
                        {**PROFILE,'official_moss_edit':True},{**PROFILE,'full_base_adafactor':True}):
            self.assertIsNone(asset_plan({'WEIGHTS':REPO},profile))
        self.assertIsNone(asset_plan({'WEIGHTS':'example/arbitrary-repo'},PROFILE))

    def test_reuse_nested_root_and_pinned_cache_preserve_explicit_paths(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            local = self.put(root/'models', FILES['WEIGHTS'])
            hub = root/'cache'/'models--Comfy-Org--MOSS-Image'/'snapshots'
            self.put(hub/'baad0000', FILES['VAE'])
            encoder = self.put(hub/REVISION, FILES['TEXT_ENCODER'])
            plan = asset_plan({'WEIGHTS':REPO, 'VAE':'/explicit/custom-vae.safetensors'}, PROFILE,
                              configured=root/'models', roots=[root/'cache'])
            self.assertEqual(plan[1],[])
            self.assertEqual(plan[0]['WEIGHTS'],str(local))
            self.assertEqual(plan[0]['TEXT_ENCODER'],str(encoder))
            self.assertEqual(plan[0]['VAE'],'/explicit/custom-vae.safetensors')
            pending = asset_plan({'WEIGHTS':REPO}, PROFILE, configured=root/'models', roots=[root/'cache'])
            self.assertEqual([row['knob'] for row in pending[1]], ['VAE'])

    def test_missing_only_requires_consent_and_is_pinned(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            transformer = self.put(root, FILES['WEIGHTS'])
            pending = asset_plan({'WEIGHTS':REPO, 'VAE':'/local/vae.safetensors'}, PROFILE,
                                 configured=root, roots=[])
            self.assertEqual(pending[0]['WEIGHTS'], str(transformer))
            self.assertEqual([a['knob'] for a in pending[1]], ['TEXT_ENCODER'])
            with self.assertRaisesRegex(ValueError, 'Choose Download'):
                download_assets(pending,[])
            calls = []
            def fetch(**kwargs):
                calls.append(kwargs)
                return str(self.put(root, FILES['TEXT_ENCODER']))
            with patch('engines.moss_starter_assets.shutil.disk_usage') as disk:
                disk.return_value.free=20_000_000_000
                with self.assertRaisesRegex(ValueError,'symbolic link'):
                    symlink = root / 'text_encoders'
                    symlink.symlink_to(root, target_is_directory=True)
                    download_assets(pending,[FILES['TEXT_ENCODER']['path']],fetch=fetch)
                symlink.unlink()
                got = download_assets(pending,[FILES['TEXT_ENCODER']['path']],fetch=fetch)
            self.assertEqual(calls, [{'repo_id':REPO,'revision':REVISION,'filename':FILES['TEXT_ENCODER']['path'],
                                      'local_dir':str(root.resolve()),'endpoint':'https://huggingface.co','token':False}])
            self.assertEqual(got['TEXT_ENCODER'],str(root/FILES['TEXT_ENCODER']['path']))
            self.assertEqual(browse_existing(root,'TEXT_ENCODER')[0]['path'],got['TEXT_ENCODER'])


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MossStarterAssetsTests)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise AssertionError('Model setup regression')


if __name__ == '__main__':
    main()
