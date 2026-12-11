"""Controlled diagnostic actions only; never object pose interventions."""
import json,argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from vision_arm.data_generation.config import load_config
from vision_arm.data_generation.scene import GraspScene
from vision_arm.data_generation.experts.base import read_truth
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
rows=[]
with GraspScene(load_config('configs/data_generation/grasp_cube.yaml'),object_count=1) as s:
 for axis in range(3):
  for sign in (-1,1):
   o=s.reset()
   for _ in range(20):o=s.step([0,0,0,0,0,0,-1]).observation
   t=read_truth(s);r0=Rotation.from_quat(o.proprioception['eef_quat']).as_matrix()@t.control_rotation_offset
   action=np.array([0.,0,0,0,0,0,-1]);action[3+axis]=sign*.1
   frames=[]
   for _ in range(4):
    o=s.step(action).observation
    r=Rotation.from_quat(o.proprioception['eef_quat']).as_matrix()@read_truth(s).control_rotation_offset
    frames.append({'step':o.step_index,'world_left_rotvec':Rotation.from_matrix(r@r0.T).as_rotvec().tolist()})
   rows.append({'axis':axis,'sign':sign,'action':action.tolist(),'frames':frames})
 o=s.reset()
 for _ in range(20):o=s.step([0,0,0,0,0,0,-1]).observation
 e=s.sim._env.env;m=e.sim.model;d=e.sim.data;t=read_truth(s);g=e.robots[0].gripper['right'];c=e.robots[0].part_controllers['right']
 pads=[m.geom_name2id(g.important_geoms[k][-1]) for k in ('left_fingerpad','right_fingerpad')]
 geometry={'base_rotation':t.base_rotation.tolist(),'center_offset_in_control_site':t.center_offset.tolist(),
 'body_to_control_rotation':t.control_rotation_offset.tolist(),'control_ref':c.ref_name,'goal_update_mode':c._goal_update_mode,
 'opened_pad_center_distance':float(np.linalg.norm(d.geom_xpos[pads[0]]-d.geom_xpos[pads[1]])),
 'pad_sizes':[m.geom_size[i].tolist() for i in pads], 'target_mass':float(m.body_mass[s.target.body_id]),
 'target_geoms':[{'name':m.geom_id2name(i),'size':m.geom_size[i].tolist(),'pos':m.geom_pos[i].tolist(),
 'friction':m.geom_friction[i].tolist(),'solref':m.geom_solref[i].tolist(),'solimp':m.geom_solimp[i].tolist(),
 'collision_type':int(m.geom_contype[i]),'group':int(m.geom_group[i])} for i in s.target.geom_ids],
 'target_position':t.position.tolist(),'gripper_qpos':o.proprioception['gripper_qpos'].tolist()}
 (out/'model.xml').write_text(e.model.get_xml())
 (out/'report.json').write_text(json.dumps({'rotations':rows,'geometry':geometry},indent=2))
 print(json.dumps({'rotations':rows,'geometry':geometry},indent=2))
