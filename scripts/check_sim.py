"""Load a benchmark state, step the simulator, and save both camera views."""
import argparse
import importlib
import json
import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--pro', action='store_true')
parser.add_argument('--output', type=Path, help='Fresh output directory; existing files are preserved')
parser.add_argument('--suite', default=None)
parser.add_argument('--task', type=int, default=0)
parser.add_argument('--steps', type=int, default=40)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
config_dir = root / '.local' / ('liberopro' if args.pro else 'libero')
config_dir.mkdir(parents=True, exist_ok=True)
os.environ['LIBERO_CONFIG_PATH'] = str(config_dir)
package = 'liberopro.liberopro' if args.pro else 'libero.libero'
module = importlib.import_module(package)
benchmark = importlib.import_module(package + '.benchmark')
envs = importlib.import_module(package + '.envs')
suites = benchmark.get_benchmark_dict()
suite_name = args.suite or ('libero_object' if not args.pro else 'libero_object_swap')
print('Available suites:', sorted(suites), flush=True)
suite = suites[suite_name]()
task = suite.get_task(args.task)
bddl = Path(module.get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
output = args.output or root / 'outputs' / ('pro' if args.pro else 'libero')
if output.exists() and any(output.iterdir()):
    raise FileExistsError(f'Refusing to overwrite nonempty output directory: {output}')
output.mkdir(parents=True, exist_ok=True)
env = envs.OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
frames = []
try:
    env.seed(0)
    obs = env.reset()
    states = suite.get_task_init_states(args.task)
    obs = env.set_init_state(states[0])
    for step in range(args.steps):
        obs, reward, done, info = env.step(np.zeros(7))
        views = []
        for key in ['agentview_image', 'robot0_eye_in_hand_image']:
            frame = np.ascontiguousarray(obs[key][::-1])
            assert frame.shape == (256, 256, 3), (key, frame.shape)
            assert frame.std() > 1, f'Blank camera: {key}'
            views.append(frame)
        frames.append(np.concatenate(views, axis=1))
    assert np.isfinite(env.sim.get_state().flatten()).all()
    imageio.imwrite(output / 'preview.png', frames[-1])
    imageio.mimwrite(output / 'preview.mp4', frames, fps=20, macro_block_size=16)
    report = {'suite': suite_name, 'task': task.name, 'instruction': task.language,
              'steps': args.steps, 'initial_states': len(states), 'render_backend': os.getenv('MUJOCO_GL'),
              'observation_shapes': {k: list(v.shape) for k, v in obs.items() if hasattr(v, 'shape')},
              'note': 'Zero-action simulation smoke check; not a policy success evaluation.'}
    (output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
finally:
    env.close()
