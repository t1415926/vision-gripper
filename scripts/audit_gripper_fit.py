"""Read-only model geometry plus normal open-gripper settling; not a grasp trial."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from vision_arm.data_generation.scene import GraspScene
from vision_arm.data_generation.config import load_config
from vision_arm.data_generation.experts.base import read_truth

def audit():
    with GraspScene(load_config('configs/data_generation/table_blue_mixed.yaml')) as scene:
        scene.reset()
        for _ in range(20):scene.step([0,0,0,0,0,0,-1])
        e=scene.sim._env.env;m=e.sim.model;d=e.sim.data;r=e.robots[0];g=r.gripper['right'];t=read_truth(scene)
        pads=[m.geom_name2id(g.important_geoms[k][-1]) for k in ('left_fingerpad','right_fingerpad')]
        pad_distance=float(np.linalg.norm(d.geom_xpos[pads[0]]-d.geom_xpos[pads[1]]))
        objects={}
        for name,obj in e.objects_dict.items():
            bid=m.body_name2id(obj.root_body)
            objects[name]=dict(mass_kg=float(m.body_mass[bid]),position_m=d.body_xpos[bid].tolist(),rotation=d.body_xmat[bid].reshape(3,3).tolist(),collision_geoms=obj.contact_geoms)
        site=m.site_name2id(g.important_sites['grip_site'])
        finger=m.geom_name2id(g.naming_prefix+'finger1_collision')
        mesh=m.geom_dataid[finger];address=m.mesh_vertadr[mesh]
        vertices=m.mesh_vert[address:address+m.mesh_vertnum[mesh]]
        transform=d.site_xmat[site].reshape(3,3).T@d.geom_xmat[finger].reshape(3,3)
        finger_extent=np.ptp(vertices@transform.T,axis=0)
        xml=e.model.get_xml()
        return dict(audit_version=1,scene='table_blue_mixed',initial_state=0,settle_steps=20,model_sha256=hashlib.sha256(xml.encode()).hexdigest(),objects=objects,gripper=dict(pad_center_separation_m=pad_distance,net_opening_m=pad_distance-.008,pad_full_size_m=[.016,.008,.016],pad_center_offset_site_m=t.center_offset.tolist(),body_to_control_site_rotation=t.control_rotation_offset.tolist(),finger_collision_length_m=float(finger_extent[2]),finger_collision_extents_site_m=finger_extent.tolist(),finger_length_source='installed compiled finger1_collision mesh projected in control-site coordinates',pad_sizes=[m.geom_size[x].tolist() for x in pads],base_rotation=t.base_rotation.tolist(),max_allowed_target_width_m=.065),workspace_note='Position range alone is not a reachability certificate; measured success is scoped to predeclared configurations.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    with Path(a.output).open('x') as f:json.dump(audit(),f,indent=2)
