"""Bounded fixed-expert, episode-disjoint critic comparison; never updates actor."""
import argparse,json,os,sys,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
from vision_arm.rl.history_critic import ObservationHistory,HistoryStackCritic,HistoryGRUCritic,FEATURE_DIM,ROW_DIM
from vision_arm.rl.ppo import ExpertFeatures,value_diagnostics
from scripts.posttrain_spatial_ppo import seed_all,effective_reward,provenance
from vision_arm.rl.workers import Workers

def write(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False))

def collect(args,cfg,root):
    pools=json.loads((Path(args.cases)/'cases.json').read_text())
    families=('tilted','side','geometry','intercept')
    # Each family has distinct complete episodes in training and validation.
    selected=[c for j in range(args.per_family) for f in families for c in [x for x in pools['validation'] if x['family']==f][j:j+1]]
    if len(selected)!=4*args.per_family:raise ValueError('Insufficient balanced cases')
    write(root/'cases.json',selected);provenance(root,cfg)
    expert=ExpertFeatures(cfg['checkpoint'],cfg['device'],cfg['num_steps'],cfg['noise_seed'])
    torch.save(expert.projection.state_dict(),root/'projection.pt')
    rows=[];summaries=[];workers_count=4;pending=list(enumerate(selected));active={};histories={};last={};buffers={}
    try:
        with Workers(workers_count,0) as workers:
            def reset(i):
                if not pending:return
                index,case=pending.pop(0);scene=dict(case['config']);scene['max_steps']=cfg['training_max_steps']
                workers.send(i,'reset',(scene,str(root/f'episode-{index:03d}'),effective_reward(cfg),False,cfg.get('single_grasp')))
                active[i]=(index,case);histories[i]=ObservationHistory(cfg,scene['max_steps']);last[i]=np.zeros(7,np.float32);buffers[i]=[]
            for i in range(workers_count):reset(i)
            observations={i:workers.receive(i) for i in active}
            while active:
                ids=list(active);chunks={}
                for i in ids:
                    o=observations[i];f,base=expert.encode(o,cfg['execute_steps'])
                    h=histories[i].push(o,f,last[i]);chunks[i]=base.cpu().numpy()
                    buffers[i].append(dict(history=h,feature=f.cpu().numpy(),reward=0.,duration=0,
                        visible=bool(o.mask.any()),step=int(o.step)))
                ended={}
                for j in range(cfg['execute_steps']):
                    live=[i for i in ids if i not in ended]
                    for i in live:workers.send(i,'step',chunks[i][j])
                    for i in live:
                        o,r,te,tr,info=workers.receive(i);observations[i]=o;last[i]=np.asarray(info['action'],np.float32)
                        row=buffers[i][-1];row['reward']+=cfg['gamma']**j*r;row['duration']+=1
                        if te or tr:ended[i]=info['episode']
                for i,summary in ended.items():
                    index,case=active[i];target=0.
                    for row in reversed(buffers[i]):
                        target=row['reward']+cfg['gamma']**row['duration']*target
                        row.update(target=target,episode=index,family=families.index(case['family']),
                            validation=(index//4==args.per_family-1),success=summary['success'],
                            near_terminal=summary['steps']-row['step']<=40)
                    rows.extend(buffers[i]);summaries.append(dict(summary,id=case['id'],episode=index))
                    print(json.dumps(dict(episode=index,reason=summary['reason'],steps=summary['steps'])),flush=True)
                    del active[i];del observations[i]
                    reset(i)
                    if i in active:observations[i]=workers.receive(i)
    finally:expert.close()
    np.savez_compressed(root/'dataset.npz',**{k:np.asarray([r[k] for r in rows]) for k in rows[0]})
    write(root/'episodes.json',summaries)

def fit(args,cfg,root):
    data=np.load(root/'dataset.npz');device=cfg['device'];torch.set_num_threads(1)
    hist=torch.from_numpy(data['history']).to(device);length=cfg['critic_history_length']
    raw=hist.reshape(-1,length,ROW_DIM);f=raw[...,:FEATURE_DIM];low=raw[...,FEATURE_DIM:]
    projection=nn.Linear(1024,960).to(device);projection.load_state_dict(torch.load(root/'projection.pt',weights_only=True,map_location=device))
    with torch.no_grad():z=torch.cat([projection(f[...,:1024]),projection(f[...,1024:2048]),f[...,2048:]],-1)
    target=torch.from_numpy(data['target']).float().to(device);train=torch.from_numpy(~data['validation']).to(device);val=~train
    result=dict(scope='Fixed original expert, complete-episode Monte Carlo returns; small validation split, no independent test or actor updates',
        train_episodes=np.unique(data['episode'][~data['validation']]).tolist(),validation_episodes=np.unique(data['episode'][data['validation']]).tolist(),
        train_rows=int(train.sum()),validation_rows=int(val.sum()),models={})
    for name in (('single_frame','history_stack','history_gru') if args.include_gru else ('single_frame','history_stack')):
        seed_all(cfg['seed']);torch.set_num_threads(1)
        net=(nn.Sequential(nn.LayerNorm(1938),nn.Linear(1938,256),nn.Tanh(),nn.Linear(256,256),nn.Tanh(),nn.Linear(256,1)) if name=='single_frame' else (HistoryGRUCritic(cfg) if name=='history_gru' else HistoryStackCritic(cfg))).to(device)
        opt=torch.optim.Adam(net.parameters(),lr=cfg['critic_learning_rate']);best=float('inf');best_state=None
        def predict(ids):
            return net(torch.cat([z[ids,-1],low[ids,-1,:7]],-1)).squeeze(-1) if name=='single_frame' else net(z[ids],low[ids])
        trainids=train.nonzero().flatten();valids=val.nonzero().flatten();log=[]
        for step in range(args.fit_steps):
            ids=trainids[torch.randperm(len(trainids),device=device)[:32]]
            loss=.5*(predict(ids)-target[ids]).square().mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
            if (step+1)%10==0 or step==0:
                with torch.no_grad():pred=predict(valids);rmse=float((pred-target[valids]).square().mean().sqrt())
                log.append(dict(step=step+1,validation_rmse=rmse))
                if rmse<best:best=rmse;best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};best_step=step+1
        net.load_state_dict(best_state)
        with torch.no_grad():pred=predict(torch.arange(len(target),device=device))
        def metrics(mask):
            ids=torch.from_numpy(np.asarray(mask)).to(device)
            if not ids.any():return dict(count=0)
            v=pred[ids];t=target[ids];m=value_diagnostics(v,t);m['bias']=float((v-t).mean());return m
        vm=data['validation'];report=dict(best_step=best_step,parameters=sum(p.numel() for p in net.parameters()),
            validation=metrics(vm),train=metrics(~vm),success_pre=metrics(vm&data['near_terminal']&data['success']),
            failure_pre=metrics(vm&data['near_terminal']&~data['success']),occluded=metrics(vm&~data['visible']))
        torch.save(dict(model=best_state,config=cfg,selection='best validation RMSE; not production candidate'),root/(name+'.pt'))
        write(root/(name+'-fit.json'),log);result['models'][name]=report
    write(root/'comparison.json',result);print(json.dumps(result),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--cases',required=True);p.add_argument('--output',required=True)
    p.add_argument('--per-family',type=int,default=4);p.add_argument('--fit-steps',type=int,default=400);p.add_argument('--fit-only',action='store_true');p.add_argument('--include-gru',action='store_true');a=p.parse_args()
    if a.per_family<2 or a.fit_steps<1:raise ValueError('Need train and validation episodes and positive fit budget')
    cfg=json.loads(Path(a.config).read_text());seed_all(cfg['seed']);root=Path(a.output)
    if not a.fit_only:root.mkdir(parents=True,exist_ok=False);collect(a,cfg,root)
    fit(a,cfg,root)
if __name__=='__main__':main()
