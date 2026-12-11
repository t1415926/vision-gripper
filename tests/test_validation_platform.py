import os
"""Behavioral tests using the same executor and persisted evidence as real runs."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from vision_arm.validation.runner import run
from vision_arm.validation.adapters import MockAdapter
from vision_arm.validation.backends import InstanceMaskProvider
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]

class PlatformTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.c=json.loads((ROOT/'configs/validation/mock.json').read_text())
    def tearDown(self): self.temp.cleanup()
    def execute(self,**changes):
        c={**self.c,**changes};f=self.root/str(len(list(self.root.iterdir())));f.mkdir()
        return f,run(c,f)
    def test_normal_and_replay(self):
        f,r=self.execute();self.assertEqual(r['reason'],'timeout')
        out=self.root/'replay';out.mkdir();rr=run(self.c,out,replay=f)
        self.assertEqual(rr['replay_check'],dict(mismatch_steps=[],final_evaluation_equal=True))
        self.assertEqual(len(list((f/'observations').glob('*.npz'))),9)
        self.assertTrue((f/'rollout.mp4').stat().st_size>0)
    def test_empty_policies(self):
        f,r=self.execute(mock_empty_at=2,empty_mask_policy='terminate')
        self.assertEqual((r['reason'],r['steps']),('target_lost',2))
        f,r=self.execute(mock_empty_at=2)
        self.assertEqual(r['reason'],'timeout');self.assertEqual(r['empty_queries'],3)
        self.assertEqual(r['max_consecutive_lost'],7)
    def test_error_preserves_evidence(self):
        f,r=self.execute(mock_error_at=3)
        self.assertEqual(r['status'],'error');self.assertEqual(len(list((f/'observations').glob('*.npz'))),3)
        self.assertTrue((f/'result.json').exists());self.assertTrue((f/'rollout.mp4').exists())
    def test_cancel(self):
        f=self.root/'cancel';f.mkdir();(f/'CANCEL').touch();r=run(self.c,f)
        self.assertEqual(r['status'],'cancelled');self.assertFalse(r['success'])
        self.assertEqual(len(list((f/'actions').glob('*'))),0)
    def test_alternative_adapter(self):
        class Alternative(MockAdapter):
            def capabilities(self): return {**super().capabilities(),'chunk_size':7}
            def predict(self,o,seed): return np.zeros((7,7),np.float32),{'end_to_end':0.01}
        f=self.root/'alternative';f.mkdir();r=run(self.c,f,adapter_factory=Alternative)
        self.assertEqual(r['reason'],'timeout')
        with np.load(f/'queries/000000.npz') as q:self.assertEqual(q['raw_chunk'].shape,(7,7))
    def test_nonfinite_raw_retained(self):
        class Broken(MockAdapter):
            def predict(self,o,seed): return np.full((3,7),np.nan),{}
        f=self.root/'broken';f.mkdir();r=run(self.c,f,adapter_factory=Broken)
        self.assertEqual(r['status'],'error');self.assertTrue((f/'queries/000000.npz').exists())
    def test_mask_identity_and_alignment(self):
        p=InstanceMaskProvider();w=SimpleNamespace(rgb=np.zeros((4,5,3),np.uint8),mask=np.ones((4,5),np.uint8),target_identity='a',mask_valid=True)
        f=SimpleNamespace(wrist=w);self.assertEqual(p.extract(f,'a').sum(),20)
        with self.assertRaises(ValueError):p.extract(f,'b')
        w.mask=np.ones((5,4),np.uint8)
        with self.assertRaises(ValueError):p.extract(f,'a')
        w.mask_valid=False
        with self.assertRaises(ValueError):p.extract(f,'a')
    def test_exclusive_lock_and_existing_run(self):
        import fcntl
        with open(os.environ.get('VISION_ARM_VALIDATION_LOCK','/tmp/vision-arm-validation.lock'),'a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            f,r=self.execute();self.assertEqual(r['status'],'error')
            self.assertIn('BlockingIOError',r['error'])
        before=(f/'result.json').read_bytes()
        with self.assertRaises(FileExistsError):run(self.c,f)
        self.assertEqual(before,(f/'result.json').read_bytes())
    def test_cancel_during_prediction(self):
        f=self.root/'cancelquery';f.mkdir()
        class Cancelling(MockAdapter):
            def predict(self,o,seed):
                chunk,timing=super().predict(o,seed);(f/'CANCEL').touch();return chunk,timing
        r=run(self.c,f,adapter_factory=Cancelling)
        self.assertEqual(r['status'],'cancelled');self.assertEqual(r['query_count'],1)
        self.assertEqual(len(list((f/'actions').glob('*'))),0)
    def test_success_wrong_and_slip(self):
        from unittest.mock import patch
        from vision_arm.validation.backends import MockBackend
        for reason in ['success','wrong_target']:
            class Evaluated(MockBackend):
                def evaluate(self):
                    e=super().evaluate();e['slipped']=self.step_index==1
                    if self.step_index==3:
                        e.update(custom_success=reason=='success',wrong_targets=['mock_b'] if reason=='wrong_target' else [])
                    return e
            with patch('vision_arm.validation.runner.MockBackend',Evaluated):
                f,r=self.execute()
            self.assertEqual(r['reason'],reason);self.assertTrue(r['slipped'])
            self.assertEqual(r['actual_grasped_objects'],['mock_a'] if reason=='success' else ['mock_b'])
    def test_replay_detects_modified_input(self):
        f,r=self.execute()
        p=f/'observations/000002.npz'
        with np.load(p) as o:data={k:o[k] for k in o.files}
        data['rgb']=np.full_like(data['rgb'],255);np.savez_compressed(p,**data)
        out=self.root/'replaybad';out.mkdir();rr=run(self.c,out,replay=f)
        self.assertEqual(rr['status'],'error');self.assertEqual(rr['replay_check']['mismatch_steps'],[2])
    def test_invalid_execution_and_empty_support(self):
        f,r=self.execute(execute_steps=4);self.assertEqual(r['status'],'error')
        class NoEmpty(MockAdapter):
            def capabilities(self):return {**super().capabilities(),'empty_mask':False}
        f=self.root/'noempty';f.mkdir();r=run(self.c,f,adapter_factory=NoEmpty)
        self.assertEqual(r['status'],'error')
    def test_clipping_mapping_and_input_allowlist(self):
        class Excess(MockAdapter):
            def predict(self,o,seed):
                self_outer.assertEqual(set(vars(o)),{'rgb','mask','state','instruction','step','sim_time'})
                a=np.full((3,7),2.,np.float32);a[:,6]=-.3
                return a,{'end_to_end':.01}
        self_outer=self
        f=self.root/'clipping';f.mkdir();r=run(self.c,f,adapter_factory=Excess)
        self.assertEqual(r['pose_clipped_elements'],8*6)
        with np.load(f/'actions/000000.npz') as a:
            np.testing.assert_array_equal(a['executed'],[1,1,1,1,1,1,-1])
            self.assertTrue(a['applied'])
    def test_segmentation_failure_is_not_empty_target(self):
        from unittest.mock import patch
        from vision_arm.validation.backends import MockBackend
        class Missing(MockBackend):
            def observe(self):
                if self.step_index==2:raise ValueError('mask_status=unavailable: segmentation unavailable')
                return super().observe()
        with patch('vision_arm.validation.runner.MockBackend',Missing):f,r=self.execute()
        self.assertEqual(r['reason'],'error')
        self.assertIsNone(r['first_lost_step'])
        self.assertIn('mask_failure',(f/'events.jsonl').read_text())

if __name__=='__main__':unittest.main()
