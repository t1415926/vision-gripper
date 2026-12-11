"""Executed-prefix Gaussian arm / absorbing binary gripper likelihood.

The binary probability is induced by the original Gaussian sign, preserving
its open/close distribution without adding or replacing the Flow decoder.
Only commanded-action history determines closure lock; no simulator truth.
"""
import torch
from torch.distributions import Normal

VERSION = 'executed-prefix-binary-gripper-v1'


def actor_inputs(batch, ids):
    return {k[6:]: v[ids] for k, v in batch.items() if k.startswith('actor_')}


class ExecutedActionDistribution:
    def __init__(self, mean, scale, locked, execution_mask=None):
        self.mean, self.scale = mean, scale
        self.normal = Normal(mean, scale)
        self.locked = locked.bool().reshape(-1)
        self.execution_mask = (torch.ones_like(mean[..., 0]) if execution_mask is None
                               else execution_mask.to(mean.dtype))
        if mean.shape[-1] != 7 or self.execution_mask.shape != mean.shape[:-1]:
            raise ValueError('Expected [batch, chunk, 7] and a matching prefix mask')
        if not torch.all((self.execution_mask == 0) | (self.execution_mask == 1)):
            raise ValueError('Execution mask must be binary')
        if torch.any(self.execution_mask[:, 1:] > self.execution_mask[:, :-1]):
            raise ValueError('Execution mask must be a prefix')

    def sample(self):
        return self.normal.sample()

    def _logs(self, mean=None, scale=None):
        mean = self.mean if mean is None else mean
        scale = self.scale if scale is None else scale
        x = mean[..., -1] / scale[..., -1]
        return torch.special.log_ndtr(x), torch.special.log_ndtr(-x)

    def active_gripper(self, latent):
        close = latent[..., -1] > 0
        previous = torch.cat([torch.zeros_like(close[:, :1]), close[:, :-1]], 1)
        return (~self.locked[:, None] & ~previous.cumsum(1).bool()).to(self.mean.dtype) * self.execution_mask

    def actions(self, latent):
        result = latent.tanh().clone()
        closed = self.locked[:, None] | (latent[..., -1] > 0).cumsum(1).bool()
        result[..., -1] = torch.where(closed, 1., -1.)
        return result

    def log_prob(self, latent):
        lc, lo = self._logs()
        grip = torch.where(latent[..., -1] > 0, lc, lo) * self.active_gripper(latent)
        arm = self.normal.log_prob(latent)[..., :6] * self.execution_mask[..., None]
        return torch.cat([arm, grip[..., None]], -1)

    def entropy(self):
        lc, lo = self._logs()
        previous_open = torch.cat([torch.zeros_like(lo[:, :1]), lo[:, :-1]], 1).cumsum(1).exp()
        active = (~self.locked[:, None]).to(lo.dtype) * previous_open * self.execution_mask
        grip = -(lc.exp() * lc + lo.exp() * lo) * active
        return torch.cat([self.normal.entropy()[..., :6] * self.execution_mask[..., None], grip[..., None]], -1)

    def kl_parts(self, old_mean, old_scale, latent):
        # Exact conditional KL, evaluated on the collected executed history.
        arm = (torch.log(self.scale[..., :6] / old_scale[..., :6]) +
               (old_scale[..., :6].square() + (old_mean[..., :6] - self.mean[..., :6]).square()) /
               (2 * self.scale[..., :6].square()) - .5).clamp_min(0)
        lc0, lo0 = self._logs(old_mean, old_scale)
        lc1, lo1 = self._logs()
        grip = (lc0.exp() * (lc0-lc1) + lo0.exp() * (lo0-lo1)).clamp_min(0)
        return torch.cat([arm * self.execution_mask[..., None],
                          (grip * self.active_gripper(latent))[..., None]], -1)
