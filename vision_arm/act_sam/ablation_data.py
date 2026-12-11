import json,os
from pathlib import Path
import numpy as np
import torch
from vision_arm.training.wrist_data import WristDataset

class AblationDataset(WristDataset):
    """Decompress one RGB/mask sample for all three experiments."""
    def __init__(self,manifest,split,horizon,max_open_files,absolute_root):
        super().__init__(manifest,split,horizon,max_open_files)
        self.absolute_root=Path(absolute_root)
        self._absolute={}
    def __getstate__(self):
        s=super().__getstate__();s['_absolute']={};return s
    def __getitem__(self,index):
        import bisect
        raw=super().__getitem__(index)
        ep=bisect.bisect_right(self.ends,index);e=self.episodes[ep]
        t=index-(self.ends[ep-1] if ep else 0)
        key=e['episode_id']
        # Bounded mmap cache; OS shares read pages across loader workers.
        if key not in self._absolute:
            if len(self._absolute)>=32:self._absolute.pop(next(iter(self._absolute)))
            self._absolute[key]=np.load(self.absolute_root/(key+'.npy'),mmap_mode='r')
        a=self._absolute[key][t:min(t+self.horizon,e['transitions'])]
        padded=np.zeros((self.horizon,7),np.float32);padded[:len(a)]=a
        raw['absolute_action']=torch.from_numpy(padded)
        return raw
