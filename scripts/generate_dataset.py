"""Collect exactly ONE expert trajectory. No batch generation or training."""
import argparse
from dataclasses import replace
import json
from vision_arm.data_generation.config import load_config
from vision_arm.data_generation.collector import collect_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/data_generation/grasp_cube_wrist.yaml')
    parser.add_argument('--output', required=True, help='New unique absolute directory below /aidata/Dts')
    parser.add_argument('--initial-state', type=int)
    parser.add_argument('--target')
    parser.add_argument('--objects', type=int, choices=(1, 2, 3), default=None)
    parser.add_argument('--diagnostic-fault', choices=('after_prepare', 'after_step', 'interrupt', 'expert_failure'),
                        help='Explicit fault injection for storage validation, never a normal demonstration')
    parser.add_argument('--motion-config', help='JSON motion object; dynamic expert must be selected explicitly')
    parser.add_argument('--suspension-config', help='Serializable suspension JSON; select spatial expert explicitly')
    parser.add_argument('--expert', default='geometry-fsm-v4')
    parser.add_argument('--plugin', action='append', default=[])
    parser.add_argument('--no-preview', action='store_true', help='Skip derived videos; raw RGB/masks remain in HDF5')
    parser.add_argument('--scene', help='Registered scene id; selects its dual-view configuration')
    args = parser.parse_args()
    if args.scene:
        from vision_arm.data_generation.layouts import get_layout
        get_layout(args.scene)
        args.config = 'configs/data_generation/'+args.scene+'.yaml'
    config = load_config(args.config)
    updates = {}
    if args.initial_state is not None: updates['initial_state'] = args.initial_state
    if args.target is not None: updates['target'] = args.target
    if args.motion_config:
        from pathlib import Path
        updates['motion']=json.loads(Path(args.motion_config).read_text())
    if args.suspension_config:
        from pathlib import Path
        updates['suspension']=json.loads(Path(args.suspension_config).read_text())
    config = replace(config, **updates)
    result = collect_episode(config, args.output, object_count=args.objects, fault=args.diagnostic_fault, expert_name=args.expert, plugins=args.plugin)
    if not args.no_preview and result.get('path'):
        from scripts.inspect_episode import inspect
        from pathlib import Path
        preview = inspect(result['path'], Path(args.output)/'preview')
        result['preview_status'] = preview['visualization']['status']
        if result['preview_status'] == 'fail':
            raise RuntimeError('Trajectory saved, but preview failed; see preview/quality.json')
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
