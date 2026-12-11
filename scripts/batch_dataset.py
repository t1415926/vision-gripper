"""Plan or resume a serial expert dataset batch. No validation whitelist required."""
import argparse
import json
from pathlib import Path
from vision_arm.data_generation.batch import plan, run_batch, collect_worker, process

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('plan');a.add_argument('--config',required=True);a.add_argument('--output',required=True)
    a=sub.add_parser('run');a.add_argument('--output',required=True);a.add_argument('--limit',type=int)
    a.add_argument('--worker-timeout',type=float,default=None)
    a.add_argument('--stop-file')
    a.add_argument('--diagnostic-pause-after-saved',type=float,default=0,help='Explicit interruption test hook, not enabled normally')
    a=sub.add_parser('worker-collect');a.add_argument('root');a.add_argument('attempt_id')
    a=sub.add_parser('worker-process');a.add_argument('run')
    args=p.parse_args()
    if args.command=='plan': result=plan(args.config,args.output);print('Planned',len(result['attempts']),result['batch_id'])
    elif args.command=='run': print(json.dumps(run_batch(args.output,limit=args.limit,pause_after_saved=args.diagnostic_pause_after_saved,worker_timeout=args.worker_timeout,stop_file=args.stop_file)))
    elif args.command=='worker-collect': print(json.dumps(collect_worker(args.root,args.attempt_id)))
    else: print(json.dumps(process(Path(args.run))))
if __name__=='__main__': main()
