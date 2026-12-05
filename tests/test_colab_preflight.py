"""Transfer integrity and fail-closed diagnostics; these are not CUDA execution tests."""
import argparse
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from common import ROOT, config
sys.path.insert(0, str(ROOT / 'scripts'))
import colab_preflight
import package_colab
from source_transfer import included, source_files, verify_source


class ColabPreflightTests(unittest.TestCase):
    def fixture(self, root):
        path = root / 'src/tinyfault/example.py'
        path.parent.mkdir(parents=True)
        path.write_text('value = 1\n')
        return {'git_sha': 'a'*40, 'git_dirty': True,
                'files': {'src/tinyfault/example.py': {
                    'bytes': path.stat().st_size,
                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}}}

    def test_inventory_excludes_raw_data_results_and_caches(self):
        for path in ('src/tinyfault/a.py','configs/m1.yaml','tests/test_a.py',
                     'requirements/core.txt','.python-version','docs/phase0-spec-v1.md'):
            self.assertTrue(included(path), path)
        for path in ('results/x.json','datasets/raw.wav','checkpoints/m.pt',
                     'src/__pycache__/x.py','src/x.egg-info/a.txt',
                     'src/results/x.json','/src/x.py','src/../../x.py','.venv/x.py'):
            self.assertFalse(included(path), path)

    def test_integrity_detects_modified_missing_and_unexpected_source(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); manifest = self.fixture(root)
            self.assertEqual(verify_source(root, manifest)['status'], 'PASS')
            path = root / 'src/tinyfault/example.py'
            original = path.read_bytes()
            path.write_text('value = 2\n')
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                verify_source(root, manifest)
            path.write_bytes(original)
            extra = root / 'src/tinyfault/extra.py'; extra.write_text('')
            with self.assertRaisesRegex(ValueError, 'Unexpected'):
                verify_source(root, manifest)
            with self.assertRaises(FileNotFoundError):
                verify_source(root, {**manifest, 'files': {'src/missing.py': {'bytes': 0, 'sha256': ''}}})

    def test_integrity_rejects_traversal_and_symlinks(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); manifest = self.fixture(root)
            with self.assertRaisesRegex(ValueError, 'unsafe'):
                verify_source(root, {**manifest, 'files': {'../outside.py': {}}})
            (root/'src/link.py').symlink_to(root/'src/tinyfault/example.py')
            with self.assertRaisesRegex(ValueError, 'symlinks'):
                source_files(root)

    def test_low_disk_aborts_before_creating_output(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); self.fixture(root); dest = root/'results/package'
            usage = argparse.Namespace(free=1)
            with patch.object(package_colab, 'ROOT', root), \
                 patch.object(package_colab.shutil, 'disk_usage', return_value=usage), \
                 patch.object(sys, 'argv', ['package_colab.py','--output',str(dest)]), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(OSError, 'Insufficient space'):
                    package_colab.main()
            self.assertFalse(dest.exists())

    def test_preflight_retains_evidence_on_integrity_failure_and_refuses_rerun(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); out=root/'evidence'
            args = argparse.Namespace(output=out, existing_output=False, raw_root=None, checkpoint_dir=None)
            with patch.object(colab_preflight, 'ROOT', root), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(colab_preflight.run(args), 2)
            for name in ('cuda-preflight.json','cuda-preflight.log','dependency-inventory.txt',
                         'hardware-inventory.txt','source-integrity.json','checkpoint-roundtrip.json'):
                self.assertTrue((out/name).is_file(), name)
            result=json.loads((out/'cuda-preflight.json').read_text())
            self.assertEqual(result['criteria']['source_integrity'], 'FAIL')
            self.assertEqual(result['criteria']['cuda_available'], 'NOT RUN')
            original=(out/'cuda-preflight.json').read_bytes()
            args.existing_output=True
            with self.assertRaises(FileExistsError): colab_preflight.run(args)
            self.assertEqual(original, (out/'cuda-preflight.json').read_bytes())

    def test_probe_rejects_cpu_as_cuda_evidence(self):
        import torch
        from tinyfault.models import build_model
        c=config()
        with self.assertRaisesRegex(ValueError, 'CUDA FP32'):
            colab_preflight.probe(build_model(c),c,torch.zeros(4,3,32,32),torch.zeros(4,dtype=torch.int64))

    def test_notebook_is_unexecuted_and_code_cells_parse(self):
        nb=json.loads((ROOT/'colab/tinyfault_cuda_preflight.ipynb').read_text())
        self.assertEqual(nb['nbformat'],4)
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'],[])
                ast.parse(''.join(cell['source']))


if __name__ == '__main__': unittest.main()
