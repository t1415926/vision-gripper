"""One bounded standard LIBERO rollout; abort immediately on any remote failure."""
import argparse
import json
from pathlib import Path
import time
import uuid

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from vision_arm import LiberoSim
from vision_arm.remote_client import RemotePolicyClient
from vision_arm.remote_protocol import encode_request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', default='http://192.168.1.100:8001')
    p.add_argument('--suite', default='libero_object')
    p.add_argument('--task', type=int, default=0)
    p.add_argument('--max-steps', type=int, default=280)
    p.add_argument('--execute-steps', type=int, default=5)
    p.add_argument('--timeout', type=float, default=300)
    p.add_argument('--output', type=Path, default=Path('outputs/remote-libero'))
    args = p.parse_args()
    if not 1 <= args.max_steps <= 520 or not 1 <= args.execute_steps <= 10 or not 0 < args.timeout <= 600:
        p.error('Invalid bounded rollout limits')
    # Refuse to overwrite previous evidence.
    args.output.mkdir(parents=True, exist_ok=False)
    client = RemotePolicyClient(args.url, timeout=(5, args.timeout))
    episode = uuid.uuid4().hex
    report = dict(episode_id=episode, suite=args.suite, task_id=args.task, success=False,
                  status='starting', policy_steps=0, real_gpu_end_to_end_passed=False,
                  model=None, simulation_hz=20, inference_pauses_simulation=True)
    start = time.perf_counter()
    with LiberoSim(suite=args.suite, task_id=args.task, image_size=256, horizon=args.max_steps + 11) as sim:
        obs = sim.reset(seed=7, initial_state=0)
        def state():
            return {k: v.tolist() for k, v in sim.proprioception(obs).items()}
        def frame():
            return np.concatenate([sim.camera_rgb(obs, k) for k in ('agentview', 'robot0_eye_in_hand')], axis=1)
        sim_start = sim.sim_time
        report['instruction'] = sim.instruction
        try:
            # Openpi's reference evaluation settles for exactly 10 open-gripper steps.
            with imageio.get_writer(args.output / 'dual-camera.mp4', fps=20) as video, (args.output / 'actions.jsonl').open('w') as log:
                video.append_data(frame())
                for _ in range(10):
                    result = sim.step([0., 0., 0., 0., 0., 0., -1.])
                    obs = result.observation
                    video.append_data(frame())
                    log.write(json.dumps(dict(phase='settle', action=[0]*6+[-1], state=state(), sim_time=sim.sim_time))+'\n')
                    if result.done:
                        raise RuntimeError('Episode terminated during settling')
                Image.fromarray(frame()).save(args.output / 'before.png')
                Image.fromarray(np.concatenate([obs[k][::-1, ::-1] for k in
                    ('agentview_image', 'robot0_eye_in_hand_image')], axis=1)).save(
                        args.output / 'model-input-rotated-before-resize.png')
                report['before_state'] = state()
                report['controller'] = sim.validate_openpi_controller()
                # Persist actual upload inputs even when the service/model is unavailable.
                meta = dict(protocol_version=1, request_id=uuid.uuid4().hex, episode_id=episode,
                            observation_index=0, condition_version=0, instruction=sim.instruction,
                            image_convention='mujoco-raw-rgb-256', num_steps=10,
                            state={'eef_pos': obs['robot0_eef_pos'].tolist(),
                                   'eef_quat_xyzw': obs['robot0_eef_quat'].tolist(),
                                   'gripper_qpos': obs['robot0_gripper_qpos'].tolist()})
                (args.output / 'initial-input.zip').write_bytes(encode_request(meta, {
                    'agentview': obs['agentview_image'], 'wrist': obs['robot0_eye_in_hand_image']}))
                report['health'] = client.health()
                sequence = 0
                while report['policy_steps'] < args.max_steps:
                    actions, reply, payload = client.infer(obs, sim.instruction, episode, sequence,
                        request_path=args.output / f'input-{sequence:04d}.zip')
                    (args.output / f'input-{sequence:04d}.zip').write_bytes(payload)
                    np.save(args.output / f'actions-{sequence:04d}.npy', actions, allow_pickle=False)
                    (args.output / f'reply-{sequence:04d}.json').write_text(json.dumps(reply, indent=2))
                    report['model'] = reply['model']
                    limit = min(args.execute_steps, args.max_steps - report['policy_steps'])
                    for action in actions[:limit]:
                        result = sim.step(action)
                        obs = result.observation
                        report['policy_steps'] += 1
                        report['success'] = result.success
                        video.append_data(frame())
                        log.write(json.dumps(dict(phase='policy', observation_index=sequence,
                            action=action.tolist(), state=state(), sim_time=sim.sim_time,
                            wall_elapsed_s=time.perf_counter()-start, success=result.success, done=result.done))+'\n')
                        log.flush()
                        if result.success or result.done:
                            break
                    if sequence == 0:
                        Image.fromarray(frame()).save(args.output / 'after-first-chunk.png')
                        report['after_first_chunk_state'] = state()
                    sequence += 1
                    if result.success or result.done:
                        break
                report['status'] = 'success' if report['success'] else 'bounded_episode_finished'
                report['real_gpu_end_to_end_passed'] = bool(report['policy_steps'] and report['model'].get('device') == 'cuda'
                    and report['model'].get('id') == 'gs://openpi-assets/checkpoints/pi05_libero')
        except Exception as exc:
            report['status'] = 'paused_error'
            report['error'] = str(exc)
        finally:
            report['after_state'] = state()
            report['sim_elapsed_s'] = sim.sim_time - sim_start
            report['wall_elapsed_s'] = time.perf_counter() - start
            Image.fromarray(frame()).save(args.output / 'after.png')
            (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report['status'] != 'paused_error' else 1


if __name__ == '__main__':
    raise SystemExit(main())
