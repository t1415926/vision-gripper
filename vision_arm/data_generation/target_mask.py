"""Name-resolved, visible instance masks for pinned robosuite 1.5.2.

No simulator stepping or rendering occurs here. Geometry IDs are model-local.
"""
from dataclasses import dataclass
import numpy as np
from vision_arm.datasets.schema import MaskStatus


class TargetMappingError(ValueError):
    """Bad target identity, incomplete mapping, or stale model generation."""


class ObservationAlignmentError(ValueError):
    """Missing/malformed RGB or inconsistent RGB / segmentation observations."""


@dataclass(frozen=True)
class TargetIdentity:
    name: str
    root_body: str
    body_id: int
    instance_pixel_ids: tuple
    geom_ids: tuple
    visual_geom_ids: tuple
    visual_geom_names: tuple
    generation: int


class TargetResolver:
    """Bind all target parts to one concrete model and reset generation.

    The pinned sensor enumerates model.instances_to_ids, maps geom IDs through
    geom_ids_to_instances, then adds 1 (background=0). Never persist these IDs
    as portable identities. Rebuild this resolver after *every* reset.
    """
    def __init__(self, env, target, generation):
        if not isinstance(target, str) or not target or target not in env.objects_dict:
            raise TargetMappingError(f'Unknown manipulable target: {target!r}')
        obj = env.objects_dict[target]
        model = env.sim.model
        instances = env.model.instances_to_ids
        reverse = env.model.geom_ids_to_instances
        if target not in instances:
            raise TargetMappingError(f'Target {target!r} has no instance entry')
        try:
            root = model.body_name2id(obj.root_body)
            visual_names = tuple(obj.visual_geoms)
            visual = tuple(model.geom_name2id(name) for name in visual_names)
            geoms = tuple(instances[target]['geom'])
        except (KeyError, ValueError, AttributeError) as exc:
            raise TargetMappingError(f'Cannot resolve target geometry: {target}') from exc
        if root <= 0 or not visual or not geoms or len(set(geoms)) != len(geoms):
            raise TargetMappingError('Target must have a root body and unique nonempty visual geometry')
        if not set(visual).issubset(geoms):
            raise TargetMappingError('Instance mapping omits target visual parts')
        # Root descendants include compound objects; no name-prefix heuristics.
        descendants = set()
        for body in range(model.nbody):
            ancestor = body
            while ancestor > 0 and ancestor != root:
                ancestor = int(model.body_parentid[ancestor])
            if ancestor == root:
                descendants.add(body)
        body_geoms = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in descendants}
        if set(geoms) != body_geoms:
            raise TargetMappingError('Instance geometries do not exactly cover the target body tree')
        for geom in geoms:
            if reverse.get(geom) != target:
                raise TargetMappingError('Forward/reverse instance geometry mappings disagree')
        if any(name == target and geom not in geoms for geom, name in reverse.items()):
            raise TargetMappingError('Reverse mapping contains unlisted target geometry')
        self.identity = TargetIdentity(target, obj.root_body, root,
            (list(instances).index(target) + 1,), geoms, visual, visual_names, generation)
        self._model = model
        self._task_model = env.model
        self._signature = self._mapping_signature(env)
        self._max_pixel_id = len(instances)

    @staticmethod
    def _mapping_signature(env):
        return (tuple((name, tuple(ids['geom'])) for name, ids in env.model.instances_to_ids.items()),
                tuple(sorted(env.model.geom_ids_to_instances.items())))

    def assert_current(self, env, generation):
        if (env.sim.model is not self._model or env.model is not self._task_model
                or generation != self.identity.generation
                or self._signature != self._mapping_signature(env)):
            raise TargetMappingError('Stale target mapping: resolve again after reset/model rebuild')

    def extract(self, observation, *, camera, env, generation, transform=None):
        self.assert_current(env, generation)
        rgb = observation.get(camera + '_image')
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
                or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1):
            raise ObservationAlignmentError(f'Missing or malformed RGB for {camera}')
        seg = observation.get(camera + '_segmentation_instance')
        valid = seg is not None
        if valid:
            if (not isinstance(seg, np.ndarray) or seg.shape != (*rgb.shape[:2], 1)
                    or seg.dtype != np.int32 or np.any(seg < 0) or np.any(seg > self._max_pixel_id)):
                raise ObservationAlignmentError('Instance segmentation shape/type/range disagrees with RGB/model')
            mask = np.isin(seg[..., 0], self.identity.instance_pixel_ids).astype(np.uint8)
        else:
            mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        rgb, mask = (transform or ImageTransform()).apply(rgb, mask)
        status = MaskStatus.UNAVAILABLE if not valid else (
            MaskStatus.VISIBLE if mask.any() else MaskStatus.NOT_VISIBLE)
        return MaskObservation(rgb, mask, valid, status, self.identity.name, camera)


@dataclass(frozen=True)
class ImageTransform:
    """One shared transform: flip, then crop (x,y,width,height), then resize H,W.

    Scene v1 uses the default vertical flip only. Optional transforms are useful
    for aligned previews; saving those needs matching dataset transform metadata.
    """
    upright: bool = True
    crop: tuple | None = None
    output_size: tuple | None = None

    def __post_init__(self):
        if type(self.upright) is not bool:
            raise ValueError('upright must be boolean')
        for value, length, name in ((self.crop,4,'crop'), (self.output_size,2,'output_size')):
            if value is not None and (not isinstance(value, tuple) or len(value) != length
                    or any(type(v) is not int for v in value)):
                raise ValueError(f'{name} must be a tuple of {length} integers')
        if self.crop is not None and (min(self.crop[:2]) < 0 or min(self.crop[2:]) <= 0):
            raise ValueError('Invalid crop rectangle')
        if self.output_size is not None and min(self.output_size) <= 0:
            raise ValueError('Invalid resize shape')

    def apply(self, rgb, mask):
        if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
                or mask.shape != rgb.shape[:2] or mask.dtype != np.uint8 or np.any(mask > 1)):
            raise ObservationAlignmentError('Expected aligned uint8 RGB and binary mask')
        if self.upright:
            rgb, mask = rgb[::-1], mask[::-1]
        if self.crop is not None:
            x,y,w,h = self.crop
            if x+w > rgb.shape[1] or y+h > rgb.shape[0]:
                raise ObservationAlignmentError('Crop extends beyond image')
            rgb, mask = rgb[y:y+h,x:x+w], mask[y:y+h,x:x+w]
        if self.output_size is not None:
            import cv2
            h,w = self.output_size
            rgb = cv2.resize(rgb, (w,h), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (w,h), interpolation=cv2.INTER_NEAREST)
        return np.array(rgb, copy=True, order='C'), np.array(mask, copy=True, order='C')


@dataclass(frozen=True)
class MaskObservation:
    rgb: np.ndarray
    mask: np.ndarray
    mask_valid: bool
    mask_status: MaskStatus
    target_identity: str
    camera: str
