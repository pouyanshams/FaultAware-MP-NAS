"""Kaggle transfer/export guards; no GPU claims and no full training."""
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
sys.path.insert(0,str(ROOT/'scripts'))
import kaggle_transfer as transfer
import kaggle_export as exports
import kaggle_preflight as preflight


class KaggleTests(unittest.TestCase):
    def fixture(self,root):
        root=Path(root).resolve()
        path=root/'src/tinyfault/a.py';path.parent.mkdir(parents=True);path.write_text('a=1\n')
        return root, {'git_sha':'a'*40,'git_dirty':True,'files':{
            'src/tinyfault/a.py':{'bytes':path.stat().st_size,'sha256':transfer.digest(path)}}}

    def test_source_inventory_includes_kaggle_and_excludes_raw_outputs(self):
        for name in ('kaggle/tinyfault_training.ipynb','kaggle/tinyfault_kaggle_preflight.ipynb',
                     'kaggle/dataset-reference.json','docs/kaggle-migration-report.md',
                     'src/tinyfault/datasets/cifar10.py'):
            self.assertTrue(transfer.allowed(name),name)
        for name in ('kaggle/../x.json','/kaggle/x.json','kaggle/results/x.json',
                     'kaggle/datasets/x.json','results/checkpoint.pt','raw/signal.dat'):
            self.assertFalse(transfer.allowed(name),name)

    def test_source_hash_extra_file_and_symlink_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            root,m=self.fixture(d);self.assertEqual(transfer.verify(root,m)['status'],'PASS')
            (root/'src/tinyfault/a.py').write_text('a=2\n')
            with self.assertRaisesRegex(ValueError,'mismatch'):transfer.verify(root,m)
            (root/'src/tinyfault/a.py').write_text('a=1\n')
            (root/'kaggle').mkdir();(root/'kaggle/x.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'Unexpected'):transfer.verify(root,m)
            (root/'src/link.py').symlink_to(root/'src/tinyfault/a.py')
            with self.assertRaises(ValueError):transfer.inventory(root)

    def test_low_disk_refuses_archive_without_output(self):
        with tempfile.TemporaryDirectory() as d:
            root,m=self.fixture(d);output=root/'package'
            with patch.object(transfer,'ROOT',root),patch.object(transfer,'storage_plan',return_value={'sufficient_space':False}), \
                 patch.object(sys,'argv',['kaggle_transfer.py','--output',str(output)]),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(OSError):transfer.main()
            self.assertFalse(output.exists())

    def test_export_restore_hashes_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve();run=root/'run';run.mkdir()
            (run/'state.json').write_text('{"diagnostic":true}')
            result=exports.export_run(run)
            self.assertEqual(result['status'],'PASS')
            restored=root/'restored';exports.restore_saved_run(run,restored)
            self.assertEqual((restored/'state.json').read_bytes(),(run/'state.json').read_bytes())
            with self.assertRaises(FileExistsError):exports.restore_saved_run(run,restored)
            with self.assertRaises(FileExistsError):exports.export_run(run)
            (run/'state.json').write_text('tampered')
            with self.assertRaisesRegex(ValueError,'mismatch'):exports.restore_saved_run(run,root/'another')
            self.assertFalse((root/'another').exists())

    def test_export_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve()
            for name in ('../outside.pt','/outside.pt','x/../../outside.pt'):
                with self.assertRaises(ValueError):exports.safe_path(root,name)

    def test_native_cpu_is_rejected_by_cuda_probe(self):
        import torch
        from tinyfault.models import build_model
        c=config()
        with self.assertRaisesRegex(ValueError,'actual cuda'):
            preflight.probe(build_model(c),c,torch.zeros(4,3,32,32),torch.zeros(4,dtype=torch.int64))

    def test_failure_retains_evidence_and_prevents_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d).resolve();out=root/'run'
            args=argparse.Namespace(output=out,dataset_roots=root/'roots.json',existing_output=False,resume_tree=None)
            with patch.object(preflight,'ROOT',root):
                self.assertEqual(preflight.run(args),2)
            report=json.loads((out/'kaggle-preflight.json').read_text())
            self.assertEqual(report['criteria']['source_integrity'],'FAIL')
            self.assertEqual(report['criteria']['hardware'],'NOT RUN')
            for name in ('source-integrity.json','checkpoint-roundtrip.json','resume-comparison.json',
                         'dependency-inventory.txt','hardware-inventory.txt','kaggle-preflight.log'):
                self.assertTrue((out/name).exists(),name)
            args.existing_output=True
            with self.assertRaises(FileExistsError):preflight.run(args)

    def test_notebook_cells_unexecuted_and_valid_python(self):
        nb=json.loads((ROOT/'kaggle/tinyfault_kaggle_preflight.ipynb').read_text())
        self.assertEqual(nb['nbformat'],4)
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                self.assertIsNone(cell['execution_count']);self.assertEqual(cell['outputs'],[])
                ast.parse(''.join(cell['source']))

    def test_reference_hashes_match_all_sixteen_existing_manifests(self):
        # Source-only deployment does not carry large split lists; references remain testable if present.
        refs=json.loads((ROOT/'kaggle/dataset-reference.json').read_text())
        self.assertEqual(set(refs),{'M1','M3','M4','M5'})
        self.assertEqual(sum(len(v['files']) for v in refs.values()),16)
        for entry in refs.values():
            for name,info in entry['files'].items():
                path=ROOT/'manifests/phase2'/name
                if path.exists():
                    self.assertEqual(transfer.digest(path),info['sha256'])
                    self.assertEqual(path.stat().st_size,info['bytes'])


if __name__=='__main__':unittest.main()
