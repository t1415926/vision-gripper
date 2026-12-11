from dataclasses import replace
import pytest
from vision_arm.data_generation.layouts import get_layout,list_layouts,collection_plan,split_for
from vision_arm.data_generation.config import load_config,config_from_dict

def test_registry_and_configs():
 for item in list_layouts():
  cfg=load_config('configs/data_generation/'+item['scene_id']+'.yaml')
  assert config_from_dict(cfg.to_dict())==cfg
  assert cfg.camera_names==('agentview','robot0_eye_in_hand')
  for t in item['targets']:assert replace(cfg,target=t).target==t
  with pytest.raises(ValueError):replace(cfg,target='missing')
  with pytest.raises(ValueError):replace(cfg,initial_state=len(item['initial_seeds']))
  with pytest.raises(ValueError):replace(cfg,format_version='1.1.0')
 with pytest.raises(ValueError):get_layout('missing')

def test_plan_split_grouping_no_target_leakage():
 groups={}
 for split in ('debug','train','validation','test'):
  plan=collection_plan(split=split)
  assert len({(x['scene_id'],x['initial_state'],x['target']) for x in plan})==len(plan)
  for row in plan:
   group=row['planned_scene_group']
   assert groups.setdefault(group,split)==split
   assert split_for(get_layout(row['scene_id']),row['initial_state'])==split
 for split in ('train','test'):
  expected=sum(len(item['targets'])*len(item['splits'][split]) for item in list_layouts())
  assert len(collection_plan(split=split))==expected
 legacy=['cube_pair_wide','cube_pair_diagonal','cube_triangle','table_blue_mixed','table_warm_clutter']
 assert len(collection_plan(legacy))==132
 assert len(collection_plan(legacy,split='test'))==33

def test_registry_returns_owned_copy():
 one=get_layout('cube_triangle');one['targets'].clear()
 assert len(get_layout('cube_triangle')['targets'])==3

def test_legacy_config_unchanged():
 assert load_config('configs/data_generation/grasp_cube_wrist.yaml').task_name=='cube_tabletop'
 with pytest.raises(ValueError):replace(load_config('configs/data_generation/grasp_cube_wrist.yaml'),target='cube_3')
