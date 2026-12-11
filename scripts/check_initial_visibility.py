"""Reset-only visibility preflight. No expert actions or trajectory collection."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from vision_arm.data_generation.config import load_config
from vision_arm.data_generation.scene import GraspScene
from vision_arm.data_generation.visibility import check_observation


def check(config, states, targets, output):
    cfg=load_config(config)
    with Path(output).open('x') as log:
        for state in states:
            for target in targets:
                row={'config':str(config),'initial_state':state,'target':target}
                try:
                    with GraspScene(replace(cfg,initial_state=state,target=target)) as scene:
                        row.update(check_observation(scene.reset()))
                except Exception as exc:
                    row.update({'pass':False,'error':str(exc)})
                log.write(json.dumps(row)+'\n');log.flush()
                print(json.dumps(row),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--states',type=int,nargs='+',required=True)
    p.add_argument('--targets',nargs='+',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();check(a.config,a.states,a.targets,a.output)
