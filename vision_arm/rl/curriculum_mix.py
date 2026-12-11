"""Explicit, reproducible stage mixture for user-requested curriculum continuation."""
import math

def weights(cfg):
    mix=cfg.get('curriculum_stage_weights')
    if mix is None:return None
    if not isinstance(mix,list) or len(mix)!=4 or any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in mix) or sum(mix)<=0:
        raise ValueError('curriculum_stage_weights requires four nonnegative finite weights')
    total=sum(mix);return [x/total for x in mix]

def sample_stage(cfg,rng,fallback):
    w=weights(cfg)
    return int(rng.choice(4,p=w)) if w is not None else fallback
