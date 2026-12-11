"""Name mapping, visibility semantics and shared image geometry."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
from vision_arm.data_generation.target_mask import (TargetResolver, TargetMappingError,
    ObservationAlignmentError, ImageTransform)
from vision_arm.datasets.schema import MaskStatus


def fake_env(order=('other','bowl')):
    model=NS(nbody=4,ngeom=4,body_parentid=np.array([0,0,1,0]),geom_bodyid=np.array([1,2,2,3]),
        body_name2id=lambda name:1,geom_name2id=lambda name:{'part_a':0,'part_b':1}[name])
    obj=NS(root_body='bowl_root',visual_geoms=['part_a','part_b'])
    ids={'bowl':{'geom':[0,1,2]},'other':{'geom':[3]}}
    return NS(objects_dict={'bowl':obj},sim=NS(model=model),model=NS(
        instances_to_ids={name:ids[name] for name in order},geom_ids_to_instances={0:'bowl',1:'bowl',2:'bowl',3:'other'}))


def observation(pixel=2):
    seg=np.zeros((6,8,1),np.int32);seg[1:3,2:5]=pixel
    rgb=np.zeros((6,8,3),np.uint8);rgb[...,0]=(seg[...,0]>0)*255
    return {'agentview_image':rgb,'agentview_segmentation_instance':seg}


def extract(resolver,env,obs,**kwargs):
    return resolver.extract(obs,camera='agentview',env=env,generation=1,**kwargs)


@pytest.mark.parametrize('order,pixel',[(('other','bowl'),2),(('bowl','other'),1)])
def test_dynamic_instance_order_and_parts(order,pixel):
    env=fake_env(order);r=TargetResolver(env,'bowl',1)
    assert r.identity.visual_geom_ids==(0,1) and r.identity.geom_ids==(0,1,2)
    o=extract(r,env,observation(pixel));assert o.mask_valid and o.mask.sum()==6
    np.testing.assert_array_equal(o.rgb[...,0]>0,o.mask)
    assert o.mask_status==MaskStatus.VISIBLE


def test_invisible_missing_and_bad_target_are_distinct():
    env=fake_env();r=TargetResolver(env,'bowl',1)
    obs=observation(0);o=extract(r,env,obs)
    assert o.mask_valid and o.mask_status==MaskStatus.NOT_VISIBLE
    del obs['agentview_segmentation_instance'];o=extract(r,env,obs)
    assert not o.mask_valid and o.mask_status==MaskStatus.UNAVAILABLE and not o.mask.any()
    with pytest.raises(TargetMappingError):TargetResolver(env,'missing',1)


@pytest.mark.parametrize('damage',['missing_visual','wrong_reverse','missing_geom','extra_geom','empty','model','generation','order'])
def test_bad_or_stale_mapping_rejected(damage):
    env=fake_env();r=TargetResolver(env,'bowl',1)
    if damage=='missing_visual':env.objects_dict['bowl'].visual_geoms=['bad']
    elif damage=='wrong_reverse':env.model.geom_ids_to_instances[1]='other'
    elif damage=='missing_geom':env.model.instances_to_ids['bowl']['geom']=[0,2]
    elif damage=='extra_geom':env.model.instances_to_ids['bowl']['geom'].append(3)
    elif damage=='empty':env.objects_dict['bowl'].visual_geoms=[]
    elif damage=='model':env.sim.model=NS()
    elif damage=='order':env.model.instances_to_ids=dict(reversed(list(env.model.instances_to_ids.items())))
    if damage in ('model','generation','order'):
        with pytest.raises(TargetMappingError):r.assert_current(env,2 if damage=='generation' else 1)
    else:
        with pytest.raises(TargetMappingError):TargetResolver(env,'bowl',1)


@pytest.mark.parametrize('damage',['shape','float','negative','unknown_id','missing_rgb','rgb_channels'])
def test_malformed_observation_not_silently_invisible(damage):
    env=fake_env();r=TargetResolver(env,'bowl',1);o=observation()
    if damage=='shape':o['agentview_segmentation_instance']=np.zeros((5,8,1),np.int32)
    elif damage=='float':o['agentview_segmentation_instance']=o['agentview_segmentation_instance'].astype(float)
    elif damage=='negative':o['agentview_segmentation_instance'][0]=-1
    elif damage=='unknown_id':o['agentview_segmentation_instance'][0]=3
    elif damage=='missing_rgb':del o['agentview_image']
    elif damage=='rgb_channels':o['agentview_image']=np.zeros((6,8,4),np.uint8)
    with pytest.raises(ObservationAlignmentError):extract(r,env,o)


def test_flip_crop_resize_and_owned_arrays():
    env=fake_env();r=TargetResolver(env,'bowl',1);source=observation()
    t=ImageTransform(crop=(1,1,6,4),output_size=(8,12))
    result=extract(r,env,source,transform=t)
    import cv2
    expected=source['agentview_segmentation_instance'][::-1, :,0][1:5,1:7]==2
    np.testing.assert_array_equal(result.mask,cv2.resize(expected.astype(np.uint8),(12,8),interpolation=cv2.INTER_NEAREST))
    assert result.rgb.shape==(8,12,3) and set(np.unique(result.mask))=={0,1}
    result.rgb[:]=0;result.mask[:]=0
    assert source['agentview_image'].any() and source['agentview_segmentation_instance'].any()
    # A crop that removes all target pixels is valid but not visible.
    result=extract(r,env,source,transform=ImageTransform(crop=(0,0,1,1)))
    assert result.mask_valid and result.mask_status==MaskStatus.NOT_VISIBLE


@pytest.mark.parametrize('kw',[{'crop':(-1,0,1,1)},{'crop':(0,0,0,1)},{'crop':[0,0,1,1]},
                               {'output_size':(0,1)},{'upright':1}])
def test_bad_transform(kw):
    with pytest.raises(ValueError):ImageTransform(**kw)


def test_out_of_bounds_crop():
    env=fake_env();r=TargetResolver(env,'bowl',1)
    with pytest.raises(ObservationAlignmentError):extract(r,env,observation(),transform=ImageTransform(crop=(0,0,9,9)))
