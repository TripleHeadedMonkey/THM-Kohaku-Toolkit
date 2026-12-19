import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from engines.accelerator_location import visible_worker_device, require_supported_xpu


class WorkerAcceleratorTests(unittest.TestCase):
    def test_existing_cuda_ordinal_is_unchanged(self):
        with patch.dict(os.environ, {'KOHAKU_MOSS_ACCELERATOR': 'cuda'}):
            self.assertEqual(visible_worker_device([1], lambda: 2), ('cuda', 1))
            with self.assertRaisesRegex(ValueError, 'not visible'):
                visible_worker_device([2], lambda: 2)

    def test_xpu_worker_never_falls_back(self):
        xpu = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)
        cuda = SimpleNamespace(is_available=lambda: False)
        with patch.dict(os.environ, {'KOHAKU_MOSS_ACCELERATOR': 'xpu'}):
            with patch.dict(sys.modules, {'torch': SimpleNamespace(cuda=cuda, xpu=xpu)}):
                self.assertEqual(visible_worker_device([0]), ('xpu', 0))
                with self.assertRaisesRegex(ValueError, 'not visible'):
                    visible_worker_device([1])
            with patch.dict(sys.modules, {'torch': SimpleNamespace(cuda=cuda)}):
                with self.assertRaisesRegex(ValueError, 'No Intel'):
                    visible_worker_device([0])
            with patch.dict(sys.modules, {'torch': SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True), xpu=xpu)}):
                with self.assertRaisesRegex(ValueError, 'separate PyTorch XPU'):
                    visible_worker_device([0])

    def test_excludes_unqualified_cuda_profiles(self):
        require_supported_xpu({'ALGO': 'lora'}, {})
        with self.assertRaisesRegex(ValueError, 'Full Model'):
            require_supported_xpu({'ALGO': 'full'}, {})
        with self.assertRaisesRegex(ValueError, 'CUDA transformer'):
            require_supported_xpu({'ALGO': 'lora'}, {'convrot_transformer': True})
