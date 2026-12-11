"""Reset-only primitive and real texture variants; never edit a running target."""
from pathlib import Path
import numpy as np

BACKGROUNDS = {
    'original': None,
    'plaster_gray': ('gray_plaster.png', 'gray_floor.png'),
    'wood_light': ('white_wall.png', 'seamless_wood_planks_floor.png'),
    'tile_brown': ('light_grey_plaster.png', 'brown_ceramic_tile.png'),
    'marble_white': ('new_light_gray_plaster.png', 'white_marble_floor.png'),
    'plaster_green': ('dark_green_plaster_wall.png', 'dapper_gray_floor.png'),
}
TARGETS = {
    'box_red': dict(target_asset='box',target_size=[.02,.02,.02],target_rgba=[.85,.15,.1,1.]),
    'box_small_blue': dict(target_asset='box',target_size=[.018,.018,.018],target_rgba=[.1,.3,.85,1.]),
    'box_tall_yellow': dict(target_asset='box',target_size=[.02,.018,.024],target_rgba=[.9,.65,.1,1.]),
    'cylinder_green': dict(target_asset='cylinder',target_size=[.02,.02],target_rgba=[.1,.65,.25,1.]),
    'cylinder_tall_purple': dict(target_asset='cylinder',target_size=[.018,.024],target_rgba=[.6,.2,.8,1.]),
}

def texture_paths(style):
    from vision_arm.sim import ROOT
    names=BACKGROUNDS[style]
    if names is None:return {}
    paths={key:ROOT/'third_party/LIBERO/libero/libero/assets/textures'/name
           for key,name in zip(('tex-wall','texplane'),names)}
    for path in paths.values():
        if not path.is_file():raise ValueError('Missing existing background texture: '+str(path))
    return paths

def configure_model(env,config):
    c=config.suspension;obj=env.objects_dict[config.target]
    names=set(obj.contact_geoms)|set(obj.visual_geoms)
    kind='box' if c.target_asset=='box' else 'cylinder'
    size=' '.join(map(str,c.target_size));rgba=' '.join(map(str,c.target_rgba))
    for tree in (obj.get_obj(),env.model.worldbody):
        for geom in tree.iter('geom'):
            if geom.get('name') in names:
                geom.set('type',kind);geom.set('size',size)
                if geom.get('name') in obj.visual_geoms:geom.set('rgba',rgba)
    if config.spatial is not None:
        from scipy.spatial.transform import Rotation
        eye=np.array([.85,.85,1.95]);focus=np.array([-.34,0.,1.30])
        z=eye-focus;z/=np.linalg.norm(z)
        x=np.cross([0.,0.,1.],z);x/=np.linalg.norm(x)
        y=np.cross(z,x)
        quat=Rotation.from_matrix(np.column_stack([x,y,z])).as_quat()[[3,0,1,2]]
        cam=next(n for n in env.model.worldbody.iter('camera') if n.get('name')=='agentview')
        cam.set('pos',' '.join(map(str,eye)));cam.set('quat',' '.join(map(str,quat)));cam.set('fovy','55')
        variant=TARGETS[config.spatial.distractor_variant];other=env.objects_dict['cube_2']
        for tree in (other.get_obj(),env.model.worldbody):
            for geom in tree.iter('geom'):
                if geom.get('name') in set(other.contact_geoms)|set(other.visual_geoms):
                    geom.set('type',variant['target_asset'])
                    geom.set('size',' '.join(map(str,variant['target_size'])))
                    if geom.get('name') in other.visual_geoms:geom.set('rgba',' '.join(map(str,variant['target_rgba'])))
    # Change actual MuJoCo texture assets before compiling. No image compositing.
    for name,path in texture_paths(c.background_style).items():
        node=next((x for x in env.model.asset.iter('texture') if x.get('name')==name),None)
        if node is None:raise ValueError('Missing scene texture slot: '+name)
        for attr in ('builtin','rgb1','rgb2','width','height'):
            node.attrib.pop(attr,None)
        node.set('file',str(path.resolve()))

def initialize_approach(driver):
    """Place only robot joints at reset using already checked approach IK."""
    env=driver.env;r=env.robots[0];d=driver.sim.data
    checks=driver.path_info['ik_checks']
    chosen=next(x for x in checks if x['approach_m']==.09)
    q=np.asarray(chosen['joint_positions'])
    r.set_robot_joint_positions(q)
    d.qvel[r._ref_joint_vel_indexes]=0
    # Panda's two slide joints share a positive physical opening coordinate.
    for index in r._ref_gripper_joint_pos_indexes['right']:
        d.qpos[index]=.04
    d.qvel[r._ref_gripper_joint_vel_indexes['right']]=0
    driver.sim.forward()
    for controller in r.part_controllers.values():
        controller.update(force=True)
        controller.reset_goal()
    driver.path_info['reset_robot_joint_positions']=q.tolist()
