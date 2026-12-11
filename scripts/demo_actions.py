"""Exercise the local 7-D OSC action interface without a learned policy."""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from vision_arm import Action, LiberoSim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pro', action='store_true')
    parser.add_argument('--output', type=Path, help='Fresh output directory; existing files are preserved')
    parser.add_argument('--task', type=int, default=0)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output or root / 'outputs' / ('actions-pro' if args.pro else 'actions-libero')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty output directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    # Small normalized increments, 20 control steps / simulated second.
    phases = [('settle/open', 25, [0, 0, 0, 0, 0, 0, -1]),
              ('lift +Z', 20, [0, 0, .15, 0, 0, 0, -1]),
              ('move +X', 15, [.15, 0, 0, 0, 0, 0, -1]),
              ('move -X', 15, [-.15, 0, 0, 0, 0, 0, -1]),
              ('move +Y', 15, [0, .15, 0, 0, 0, 0, -1]),
              ('move -Y', 15, [0, -.15, 0, 0, 0, 0, -1]),
              ('close gripper', 25, [0, 0, 0, 0, 0, 0, 1]),
              ('open gripper', 25, [0, 0, 0, 0, 0, 0, -1])]
    env = LiberoSim(pro=args.pro, task_id=args.task, image_size=320)
    summaries = []
    try:
        obs = env.reset(seed=0)
        low, high = np.full(7, -1.), np.full(7, 1.)
        with imageio.get_writer(output / 'demo.mp4', fps=20) as video, (output / 'actions.jsonl').open('w') as log:
            step = 0
            for label, count, values in phases:
                action = Action.delta(*values)
                assert np.isfinite(action).all() and np.all(action >= low) and np.all(action <= high)
                before = obs['robot0_eef_pos'].copy()
                fingers_before = obs['robot0_gripper_qpos'].copy()
                for _ in range(count):
                    result = env.step(action)
                    obs, done = result.observation, result.done
                    frame = np.concatenate([env.camera_rgb(obs, k) for k in ('agentview', 'robot0_eye_in_hand')], axis=1)
                    canvas = Image.new('RGB', (640, 368), 'black')
                    canvas.paste(Image.fromarray(frame), (0, 48))
                    draw = ImageDraw.Draw(canvas)
                    draw.text((8, 5), f'{label} | step={step} | sim={env.sim_time:.2f}s', fill='white')
                    draw.text((8, 25), f'action={values}', fill='white')
                    video.append_data(np.asarray(canvas))
                    log.write(json.dumps({'step': step, 'phase': label, 'action': values,
                                          'sim_time': float(env.sim_time),
                                          'eef_pos_world': obs['robot0_eef_pos'].tolist(),
                                          'gripper_qpos': obs['robot0_gripper_qpos'].tolist(),
                                          'done': bool(done)}) + '\n')
                    step += 1
                    if done:
                        raise RuntimeError('Episode terminated before interface check completed')
                delta = obs['robot0_eef_pos'] - before
                summaries.append({'phase': label, 'eef_delta_world_m': delta.tolist(),
                                  'gripper_before': fingers_before.tolist(),
                                  'gripper_after': obs['robot0_gripper_qpos'].tolist()})
                canvas.save(output / (label.replace(' ', '_').replace('/', '_') + '.png'))
        # Validate actual movement, not merely that env.step accepts a vector.
        for index, axis, sign in [(1, 2, 1), (2, 0, 1), (3, 0, -1), (4, 1, 1), (5, 1, -1)]:
            assert summaries[index]['eef_delta_world_m'][axis] * sign > .005, summaries[index]
        closed = np.linalg.norm(summaries[6]['gripper_after'])
        opened = np.linalg.norm(summaries[7]['gripper_after'])
        assert opened > closed + .01, (closed, opened)
        report = {'suite': env.suite_name, 'task': env.task.name, 'steps': step, 'control_hz': 20,
                  'action_layout': ['dx', 'dy', 'dz', 'drot_x', 'drot_y', 'drot_z', 'gripper'],
                  'action_low': low.tolist(), 'action_high': high.tolist(),
                  'phases': summaries, 'checks_passed': True,
                  'scope': 'Translation and gripper interface check only; rotation and learned policy not tested.'}
        (output / 'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    main()
