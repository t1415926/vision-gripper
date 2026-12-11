"""Expert extension point; plugins register factories on import, never in scheduler."""
from typing import Protocol
import importlib

class Expert(Protocol):
    version: str
    phase: int
    stage: str
    def reset(self, target): ...
    def act(self, observation, truth): ...

_FACTORIES = {}
class UnsupportedExpert(ValueError): pass

def register(name, factory):
    if not isinstance(name, str) or not name or name in _FACTORIES:
        raise ValueError('Empty or duplicate expert registration: '+str(name))
    _FACTORIES[name] = factory

def create(name, config, plugins=()):
    for module in plugins:
        importlib.import_module(module)
    if name not in _FACTORIES:
        raise UnsupportedExpert('Unknown expert: '+name)
    expert = _FACTORIES[name](config)
    for attribute in ('version', 'reset', 'act', 'phase', 'stage'):
        if not hasattr(expert, attribute): raise TypeError('Expert missing '+attribute)
    return expert

def describe(expert, target):
    """Optional geometry is diagnostic only, never a policy input."""
    return {'profile': getattr(expert, 'profile', {'name': target}),
            'geometry': expert.geometry.to_dict() if hasattr(expert, 'geometry') else None}

def _geometry(config):
    from .grasp_fsm import GraspFSM
    return GraspFSM(config)

register('geometry-fsm-v4', _geometry)


def _dynamic(config):
    from .dynamic_grasp import DynamicGraspFSM
    return DynamicGraspFSM(config)

register('dynamic-geometry-fsm-v1', _dynamic)


def _suspended(config):
    from .suspended_grasp import SuspendedGraspFSM
    return SuspendedGraspFSM(config)

register('suspended-geometry-fsm-v1',_suspended)

def _spatial(config):
    from .spatial_grasp import SpatialGraspFSM
    return SpatialGraspFSM(config)

register('spatial-multi-expert-v2',_spatial)
