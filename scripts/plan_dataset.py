"""Export a reviewable collection plan only; never runs simulation."""
import argparse,json
from pathlib import Path
from vision_arm.data_generation.layouts import collection_plan,list_layouts
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene',action='append');p.add_argument('--split',choices=('debug','train','validation','test'),default='train');p.add_argument('--output',required=True);a=p.parse_args()
plan=collection_plan(a.scene,a.split)
with Path(a.output).open('x') as f:json.dump({'registry':list_layouts(),'split':a.split,'count':len(plan),'episodes':plan},f,indent=2)
print(f'{len(plan)} planned target episodes; no collection executed')
