"""Minimal local action API example; no policy or remote connection required."""
from vision_arm import Action, LiberoSim

with LiberoSim(pro=True) as sim:
    observation = sim.reset(seed=0, initial_state=0)
    sim.repeat(Action.open_gripper(), steps=25)
    result = sim.step(Action.delta(dz=0.15, gripper=-1))
    # Execute only a short prefix of a predicted chunk; request fresh observations next.
    results = sim.execute([Action.delta(dz=0.15, gripper=-1)] * 10, max_steps=5)
    observation = results[-1].observation
    rgb = sim.camera_rgb(observation)
    state = sim.proprioception(observation)
    print(sim.instruction)
    print('RGB:', rgb.shape, 'EEF world position:', state['eef_pos'])
    print('Success:', results[-1].success, 'Done:', results[-1].done)
