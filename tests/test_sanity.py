"""Diagnostic isolation and exact state comparison, without long overfit loops."""
import json
import tempfile
import unittest
from common import config, record, MemoryTracker, synthetic_components, ROOT
from tinyfault.training.engine import TrainingSession
from tinyfault.evaluation.aggregate import aggregate_records


class SanityTests(unittest.TestCase):
    def test_real_diagnostic_is_excluded_from_scientific_aggregation(self):
        row=record();row['is_synthetic']=False
        row['metadata_json']=json.dumps({'identity':{'diagnostic':True}})
        self.assertEqual(aggregate_records([row]),[])

    def test_diagnostic_budget_is_explicit_and_bounded(self):
        with tempfile.TemporaryDirectory() as d:
            for value in (0,-1,201,True):
                with self.assertRaises(ValueError):
                    TrainingSession(config(),synthetic_components(0),repo_root=ROOT,output_root=d,
                        seed=0,device='cpu',tracker=MemoryTracker(),diagnostic_epochs=value)
            s=TrainingSession(config(),synthetic_components(0),repo_root=ROOT,output_root=d,
                seed=0,device='cpu',tracker=MemoryTracker(),diagnostic_epochs=1)
            self.assertTrue(s.identity['diagnostic']);self.assertFalse(s.identity['is_synthetic'])
            self.assertEqual(s.max_epochs,1);self.assertEqual(s.config['training']['epochs'],200)
            result=s.run(stop_after_steps=1,install_signal_handlers=False)
            self.assertEqual(result['status'],'paused')


if __name__=='__main__':unittest.main()
