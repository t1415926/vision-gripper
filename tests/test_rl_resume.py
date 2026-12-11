import pytest
from vision_arm.rl.resume import validate_resume_config

def test_parallel_resume_preserves_batch_and_rejects_semantic_changes():
    old=dict(workers=8,rollout_decisions=32,gamma=.99,checkpoint='expert',execute_steps=5)
    new=dict(old,workers=16,rollout_decisions=16,expert_replicas_per_gpu=2)
    validate_resume_config(old,new)
    for key,value in [('gamma',.95),('checkpoint','different'),('execute_steps',10),('rollout_decisions',32)]:
        with pytest.raises(ValueError):validate_resume_config(old,dict(new,**{key:value}))
