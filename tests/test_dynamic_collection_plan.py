"""Recollection speed balance and group split invariants without simulator/GPU."""
from scripts.collect_dynamic_dataset import assignments
from collections import Counter

def test_same_scale_balanced_speeds_deterministic():
 rows=[dict(scene=f's{i%60}',split='val' if i%9==0 else 'train',initial_state=i%48,episode_id=f'e{i}') for i in range(13163)]
 a=assignments(rows);assert a==assignments(rows)
 assert set(a)==set(range(len(rows)))
 counts=Counter(a.values());assert set(counts)=={1,3,5}
 assert max(counts.values())-min(counts.values())<=1
 assert len(a)==13163

def test_speed_independent_of_input_order_by_identity():
 rows=[dict(scene='a',split='train',episode_id=f'e{i}') for i in range(12)]
 a=assignments(rows);reverse=list(reversed(rows));b=assignments(reverse)
 assert {r['episode_id']:a[i] for i,r in enumerate(rows)}=={r['episode_id']:b[i] for i,r in enumerate(reverse)}
