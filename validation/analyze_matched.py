from pathlib import Path
import argparse, json
from hrc_studio.experiments.analysis import write_report

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Verified paired outcomes, sensitivity and empirical tail risk')
    p.add_argument('run',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--alpha',type=float,default=.9);p.add_argument('--failure-penalty-s',type=float,default=10.)
    p.add_argument('--incomplete-task-penalty-s',type=float,default=30.)
    args=p.parse_args();r=write_report(args.run,args.output,alpha=args.alpha,failure_penalty_s=args.failure_penalty_s,incomplete_task_penalty_s=args.incomplete_task_penalty_s)
    print(json.dumps({'conditions':r['conditions'],'comparisons':len(r['comparisons'])},indent=2))
