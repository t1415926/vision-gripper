"""Physical success reports and conservative promotion; reward never selects best."""
import math
import numpy as np
FAMILIES=('tilted','side','geometry','intercept')
def wilson(s,n):
    if not n:return None
    z=1.96;p=s/n;d=1+z*z/n;c=(p+z*z/(2*n))/d
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [c-h,c+h]
def summarize(rows):
    groups={}
    for f in ('all',)+FAMILIES:
        g=[r for r in rows if f=='all' or r['family']==f];n=len(g);errors=sum('error' in r for r in g);s=sum(r['success'] for r in g);ok=[r for r in g if r['success']]
        reasons={k:sum(r['reason']==k for r in g) for k in sorted({r['reason'] for r in g})}
        groups[f]=dict(n=n,errors=errors,successes=s,rate=s/n if n and not errors else None,wilson95=wilson(s,n) if not errors else None,reasons=reasons,
            success_mean_seconds=float(np.mean([r['sim_seconds'] for r in ok])) if ok else None,
            success_mean_steps=float(np.mean([r['steps'] for r in ok])) if ok else None,
            full_mask_visible_ratio=sum(r['full_mask_visible'] for r in g)/n if n else None,
            tracking_error_m=float(np.mean([r['tracking_error_m'] for r in g if r['tracking_error_m'] is not None])) if any(r['tracking_error_m'] is not None for r in g) else None,
            collisions=sum(r['collisions'] for r in g),
            reward_parts_mean={k:float(np.mean([r['reward_parts'].get(k,0) for r in g])) for k in sorted({k for r in g for k in r['reward_parts']})})
    return dict(groups=groups,physical_audit=bool(rows) and all(r['physical_audit'] for r in rows))
def promote(baselines,candidates,min_per_family=50):
    """Both held-out suites must improve with nonoverlapping overall Wilson CIs.

    Conservative on purpose: no best promotion from tiny smoke samples or returns.
    """
    reasons=[]
    for suite in ('fixed','fresh'):
        if suite not in candidates or suite not in baselines:
            reasons.append(suite+': missing paired expert/candidate suite');continue
        a,b=baselines[suite],candidates[suite]
        if a.get('case_digest')!=b.get('case_digest') or not a.get('case_digest'):
            reasons.append(suite+': unequal case manifests')
        if any(a.get(k)!=b.get(k) or not a.get(k) for k in ('expert_sha256','evaluation_contract')):reasons.append(suite+': expert/evaluation contract mismatch')
        if not b['physical_audit']:reasons.append(suite+': physical audit failed')
        for f in ('all',)+FAMILIES:
            x,y=a['groups'][f],b['groups'][f]
            if x['n']!=y['n'] or y['n']<min_per_family or x['rate'] is None or y['rate'] is None:reasons.append(suite+': insufficient '+f);continue
            if y['rate']<x['rate']:reasons.append(suite+': regression '+f)
            if f=='all' and y['wilson95'][0]<=x['wilson95'][1]:reasons.append(suite+': improvement uncertain')
            # No speed-only promotion at the expense of collisions or dangerous failures.
            if y['collisions']>x['collisions']:reasons.append(suite+': collisions increased '+f)
    return dict(promote=not reasons,reasons=reasons)
def advance(stage,report,minimum=.8,min_cases=20):
    groups=report['groups'];ready=report['physical_audit'] and all(groups[f]['n']>=min_cases and groups[f]['rate'] is not None and groups[f]['rate']>=minimum
        and not any('unsafe' in k or 'wrong_target' in k for k,v in groups[f]['reasons'].items() if v) for f in FAMILIES)
    return min(3,stage+1) if ready else stage
