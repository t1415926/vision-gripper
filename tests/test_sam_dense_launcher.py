"""Resume must never silently select the older occupancy-linear experiment."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('launcher', Path(__file__).parents[1] / 'scripts/launch_sam_dense_4gpu.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class ResumeTests(unittest.TestCase):
    def test_resume_origin_and_architecture(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'new'
            output.mkdir()
            with self.assertRaisesRegex(ValueError, 'run smoke or train first'):
                launcher.resume_checkpoint(output)
            checkpoint = output / 'checkpoints/step-00000010'
            checkpoint.mkdir(parents=True)
            latest = output / 'latest.json'
            latest.write_text(json.dumps({'checkpoint': str(checkpoint)}))
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                launcher.resume_checkpoint(output)
            (checkpoint / 'COMPLETE').touch()
            config = checkpoint / 'config.json'
            for cfg in ({}, {'mask_fusion_type': 'occupancy_linear'},
                        {'mask_fusion_type': 'sam_dense', 'mask_in_chans': 32}):
                config.write_text(json.dumps(cfg))
                with self.assertRaisesRegex(ValueError, 'previous linear model'):
                    launcher.resume_checkpoint(output)
            config.write_text(json.dumps({'mask_fusion_type': 'sam_dense', 'mask_in_chans': 16}))
            self.assertEqual(launcher.resume_checkpoint(output), checkpoint)
            latest.write_text(json.dumps({'checkpoint': str(Path(directory) / 'old/checkpoints/step-00030000')}))
            with self.assertRaisesRegex(ValueError, 'this experiment'):
                launcher.resume_checkpoint(output)


if __name__ == '__main__':
    unittest.main()
