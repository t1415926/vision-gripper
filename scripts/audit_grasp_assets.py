"""Read installed native assets; isolated gravity settling is audit, not demonstration."""
import argparse, hashlib, inspect, itertools, json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from libero.libero.envs.base_object import OBJECTS_DICT
from libero.libero import get_libero_path

def audit():
    assets=[]
    for name in ('butter','cream_cheese','chocolate_pudding','alphabet_soup','tomato_sauce'):
        cls=OBJECTS_DICT[name]; obj=cls(name='audit_'+name)
        path=Path(get_libero_path('assets'))/'stable_hope_objects'/name/(name+'.xml')
        root=ET.parse(path).getroot()
        files=[path]+[path.parent/e.attrib['file'] for e in root.findall('./asset/*') if 'file' in e.attrib]
        hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        for e in root.findall('./asset/*'):
            if 'file' in e.attrib:e.set('file',str((path.parent/e.attrib['file']).resolve()))
        wrapper=root.find('./worldbody/body');body=wrapper.find('body');wrapper.remove(body);root.find('worldbody').remove(wrapper);root.find('worldbody').append(body);body.set('pos','0 0 0.15');ET.SubElement(body,'freejoint')
        ET.SubElement(root.find('worldbody'),'geom',type='plane',size='1 1 .1',friction='1 .005 .0001')
        ET.SubElement(root,'compiler',inertiagrouprange='0 0')
        model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        bid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'object')
        geometry=[];bounds={}
        for group in (0,1):
            vertices=[]
            for gid in range(model.ngeom):
                if model.geom_bodyid[gid]!=bid or model.geom_group[gid]!=group:continue
                typ=int(model.geom_type[gid]);pos=model.geom_pos[gid];q=model.geom_quat[gid];mat=np.zeros(9);mujoco.mju_quat2Mat(mat,q);mat=mat.reshape(3,3)
                if typ==int(mujoco.mjtGeom.mjGEOM_BOX):v=np.array(list(itertools.product((-1,1),repeat=3)))*model.geom_size[gid]
                elif typ==int(mujoco.mjtGeom.mjGEOM_MESH):
                    mid=model.geom_dataid[gid];a=model.mesh_vertadr[mid];v=model.mesh_vert[a:a+model.mesh_vertnum[mid]]
                else:raise ValueError('Unreviewed geometry')
                vertices.extend(v@mat.T+pos)
                geometry.append(dict(group=group,type=typ,pos=pos.tolist(),quat_wxyz=q.tolist(),size=model.geom_size[gid].tolist(),contact=bool(model.geom_contype[gid] or model.geom_conaffinity[gid])))
            v=np.array(vertices);bounds[str(group)]=dict(min=v.min(0).tolist(),max=v.max(0).tolist(),size=np.ptp(v,axis=0).tolist(),center=((v.min(0)+v.max(0))/2).tolist())
        for _ in range(1500):mujoco.mj_step(model,data)
        assets.append(dict(asset=name,registered_class=cls.__module__+'.'+cls.__name__,source_file=inspect.getfile(cls),source_sha256=hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest(),files_sha256=hashes,loadable=True,expert_status='candidate_no_strategy',geometry=geometry,bounds_local_m=bounds,mass_kg=float(model.body_mass[bid]),default_rotation=obj.rotation,default_rotation_axis=obj.rotation_axis,stable_isolated_pose=dict(position=data.xpos[bid].tolist(),quat_wxyz=data.xquat[bid].tolist(),velocity_norm=float(np.linalg.norm(data.qvel))),note='Isolated collision-only inertia matching robosuite compiler, gravity settling; not robot acceptance. group 0 collision; group 1 visual.'))
    return dict(audit_version=1,assets=assets)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    with Path(a.output).open('x') as f:json.dump(audit(),f,indent=2)
