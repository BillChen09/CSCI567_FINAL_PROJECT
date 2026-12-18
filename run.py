"""Run from the project folder using the Pytorch environment."""
import argparse
import json
import time
import traceback
import torch

from inputs import ROOT,SPECS,extract,digest,inventory
from experiment import run,aggregate,SHOTS,SEEDS


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--datasets',nargs='+',default=list(SPECS),choices=list(SPECS))
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--wait',type=int,default=0,help='minutes to wait for new files')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    pending=args.datasets.copy()
    results=ROOT/'results'
    results.mkdir(exist_ok=True)
    last=None
    end=time.monotonic()+60*args.wait
    while pending:
        status={ds:inventory(ds) for ds in pending}
        if status!=last:
            print('Missing:',json.dumps(status),flush=True)
            last=status
        if args.check:
            return
        for ds,missing in status.items():
            if missing:
                continue
            try:
                data,key=extract(ds,args.workers)
                run(ds,data,results,key+digest(ROOT/'experiment.py'))
                del data
                torch.cuda.empty_cache()
                pending.remove(ds)
                print('COMPLETED',ds,flush=True)
            except Exception:
                traceback.print_exc()
                raise
        if not pending or time.monotonic()>=end:
            break
        time.sleep(15)
    summary=aggregate(results)
    if pending:
        print('Still waiting for',pending)
        return 2
    for ds in args.datasets:
        rows=[r for r in summary if r['dataset']==ds]
        assert len(rows)==len(SHOTS)*8 and all(r['n']==len(SEEDS) for r in rows)
    from report import report
    report(results)
    print('Verified all requested runs',args.datasets)


if __name__=='__main__':
    raise SystemExit(main())
