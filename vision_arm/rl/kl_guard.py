"""Fixed observation subset, exact conditional executed-action KL diagnostics."""
import torch
from .action_distribution import actor_inputs


def check(policy, batch, indices, microbatch):
    values=[]
    with torch.no_grad():
        for ids in indices.split(microbatch):
            dist, _, _ = policy(batch['feature'][ids], batch['expert'][ids],
                                batch['critic_extra'][ids], actor_observation=actor_inputs(batch, ids))
            values.append(dist.kl_parts(batch['behavior_mean'][ids], batch['behavior_scale'][ids], batch['latent'][ids]))
    parts=torch.cat(values)
    total=parts.sum((-1,-2))
    if not torch.isfinite(parts).all():raise FloatingPointError('Nonfinite exact conditional KL')
    return dict(mean=total.mean().item(),p95=torch.quantile(total,.95).item(),maximum=total.max().item(),
                arm_mean=parts[...,:6].sum((-1,-2)).mean().item(),
                gripper_mean=parts[...,-1].sum(-1).mean().item(),samples=len(total))
