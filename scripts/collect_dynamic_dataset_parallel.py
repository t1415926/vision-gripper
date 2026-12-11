"""Single writer, one isolated collection subprocess per GPU; resume paired plan."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl,json,os,subprocess,sys,time,shutil
from pathlib import Path
from scripts.collect_dynamic_dataset import ROOT,read,save,sha,check,indices,training_manifest


def gpu_memory():
    p=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    return {int(a):int(b) for a,b in (line.split(',') for line in p.stdout.splitlines())}


def dispatch(rows,gpus,execute,complete,stopped,available,active):
    """At most one future per GPU; only caller thread publishes terminal states."""
    pending=iter(rows);busy={};exhausted=False
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        while True:
            if not stopped():
                for gpu in gpus:
                    if gpu in busy.values() or exhausted or not available(gpu):continue
                    row=next(pending,None)
                    if row is None:exhausted=True;break
                    active(gpu,row)
                    busy[pool.submit(execute,gpu,row)]=gpu
            if not busy:
                if exhausted or stopped():return
                raise RuntimeError('No selected GPU has required free memory; no new tasks started')
            done,_=wait(busy,return_when=FIRST_COMPLETED)
            for future in done:
                gpu=busy.pop(future)
                complete(gpu,future.result())


def execute(root,gpu,row):
    out=root/'attempts'/row['id'];started=time.time()
    if out.exists():
        result=read(out/'result.json') if (out/'result.json').exists() else {}
        valid=(out/'dynamic-audit.json').exists()
        return {**row,'status':'success' if valid and result.get('custom_success') else 'interrupted','directory':str(out),'result':result,'error':'Existing attempt preserved; not retried','gpu':gpu}
    env=os.environ.copy();env.pop('LIBGL_ALWAYS_SOFTWARE',None)
    env.update(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',MUJOCO_EGL_DEVICE_ID=str(gpu),__EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/10_nvidia.json')
    with (root/'logs'/(row['id']+'.log')).open('x') as log:
        try:
            code=subprocess.run([sys.executable,str(ROOT/'scripts/collect_dynamic_dataset.py'),'worker','--output',str(root),'--id',row['id']],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800).returncode
        except subprocess.TimeoutExpired:code=124
    result=read(out/'result.json') if (out/'result.json').exists() else {}
    valid=(out/'dynamic-audit.json').exists()
    status='success' if code==0 and valid and result.get('custom_success') else 'failure' if code==0 else 'error'
    error=read(out/'error.json').get('detail') if (out/'error.json').exists() else (None if code==0 else 'worker_exit_'+str(code))
    return {**row,'status':status,'directory':str(out),'result':result,'error':error,'gpu':gpu,'started_at':started,'finished_at':time.time()}


def run(root,gpus,min_free_mib=4096,limit=None):
    if not gpus or len(set(gpus))!=len(gpus):raise ValueError('Unique GPU indices required')
    root=Path(root).resolve()
    with (root/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        m=check(root)
        # Pin scheduler separately, preserving the immutable original dataset plan.
        own=Path(__file__).resolve();pin=root/'parallel-runtime.json'
        runtime=dict(path=str(own),sha256=sha(own),plan_sha256=sha(root/'plan.json'))
        if pin.exists() and read(pin)!=runtime:raise ValueError('Parallel runtime changed; explicit migration required')
        if not pin.exists():save(pin,runtime)
        free=gpu_memory()
        if any(g not in free for g in gpus):raise ValueError('Unknown GPU index')
        rows=[r for r in m['attempts'] if not (root/'states'/(r['id']+'.json')).exists()]
        if limit is not None:rows=rows[:limit]
        active_rows={};completed=0
        (root/'logs').mkdir(exist_ok=True)
        save(root/'parallel-config.json',dict(gpus=gpus,min_free_mib=min_free_mib,pid=os.getpid(),started_at=time.time()))
        def publish_active():save(root/'active.json',dict(mode='parallel',pid=os.getpid(),workers=list(active_rows.values()),updated_at=time.time()))
        def active(gpu,row):
            active_rows[gpu]=dict(id=row['id'],gpu=gpu,split=row['split'],speed_cm_s=row['speed_cm_s'],scene=row['config']['task_name'],target=row['config']['target'],started_at=time.time());publish_active()
        def complete(gpu,state):
            nonlocal completed
            save(root/'states'/(state['id']+'.json'),state)
            active_rows.pop(gpu,None);publish_active()
            completed+=1;s=indices(root,m);print(state['id'],state['status'],'gpu',gpu,s,flush=True)
            if completed%50==0:training_manifest(root,m)
        def available(gpu):return gpu_memory().get(gpu,0)>=min_free_mib
        def stopped():
            if shutil.disk_usage(root).free<500*1024**3:
                save(root/'resource-wait.json',dict(reason='disk below 500 GiB reserve',time=time.time()));return True
            return (root/'STOP').exists()
        try:dispatch(rows,gpus,lambda g,r:execute(root,g,r),complete,stopped,available,active)
        finally:
            s=indices(root,m);training_manifest(root,m);save(root/'last-run.json',s)
            if s['pending']==0:save(root/'finished.json',dict(**s,completion='quota_met' if s['success_shortfall']==0 else 'completed_with_shortfall'))
        return s

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--gpus',type=int,nargs='+',required=True);p.add_argument('--min-free-mib',type=int,default=4096);p.add_argument('--limit',type=int);a=p.parse_args()
    if a.min_free_mib<1024 or (a.limit is not None and a.limit<1):p.error('Require >=1024 MiB memory threshold and positive limit')
    print(json.dumps(run(a.output,a.gpus,a.min_free_mib,a.limit)))
