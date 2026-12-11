import copy
import json
import unittest
from pathlib import Path
from vision_arm.data_generation.scene_spec import validate_spec, render_bddl
ROOT=Path(__file__).resolve().parents[1]

class SceneSpecTests(unittest.TestCase):
    def setUp(self):
        self.spec=json.loads((ROOT/'configs/scene_specs/table_blue_mixed.json').read_text())
    def test_deterministic_and_targets(self):
        self.assertEqual(validate_spec(self.spec),['block_red','cylinder_green'])
        self.assertEqual(render_bddl(self.spec),render_bddl(copy.deepcopy(self.spec)))
        self.assertIn('block_red cylinder_green - configured_primitive',render_bddl(self.spec))
    def test_reject_bad_specs(self):
        changes=[
          lambda s:s.update(table_style='unknown'),
          lambda s:s['objects'][0].update(name='../bad'),
          lambda s:s['objects'][1].update(name='block_red'),
          lambda s:s['objects'][0].update(size=[.1,.02,.02]),
          lambda s:s['objects'][0].update(xy=[float('nan'),0]),
          lambda s:s['objects'][1].update(xy=s['objects'][0]['xy']),
          lambda s:s['objects'][2].update(role='target'),
          lambda s:s['splits']['train'].append(0),
          lambda s:s.update(initial_seeds=[5,5]),
          lambda s:s.update(jitter_xy_m=True),
        ]
        for change in changes:
            with self.subTest(change=change):
                spec=copy.deepcopy(self.spec);change(spec)
                with self.assertRaises(ValueError):validate_spec(spec)
    def test_single_target_and_native_assets(self):
        self.spec['objects'][1]['role']='distractor'
        self.assertEqual(validate_spec(self.spec),['block_red'])
        self.assertIn('butter_1 - butter',render_bddl(self.spec))

class RegistrationTests(unittest.TestCase):
    def test_publish_and_refuse_overwrite(self):
        import tempfile
        from unittest.mock import patch
        from scripts.register_scene import register
        spec=json.loads((ROOT/'configs/scene_specs/table_blue_mixed.json').read_text())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'configs/scenes').mkdir(parents=True)
            (root/'configs/data_generation').mkdir()
            registry=root/'configs/scenes/layouts.json';registry.write_text('{}')
            (root/'configs/data_generation/grasp_cube_wrist.yaml').write_text(
                (ROOT/'configs/data_generation/grasp_cube_wrist.yaml').read_text())
            with patch('scripts.register_scene.ROOT',root):
                register(spec)
                self.assertEqual(registry.read_text(),'{}')
                register(spec,True)
                saved=registry.read_bytes()
                with self.assertRaises(ValueError):register(spec,True)
                self.assertEqual(registry.read_bytes(),saved)
                self.assertFalse(registry.with_suffix('.lock').exists())
