"""Train and evaluate the synthetic masked PPO baseline, save data-only artifact."""
from __future__ import annotations
from pathlib import Path
import argparse,json,hashlib
from time import perf_counter
from hrc_studio.learning.rl_train import train,evaluate,PPOSettings
from hrc_studio.learning.rl_policy import PPOAllocationPolicy

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    started=perf_counter();artifact,log=train(); report=evaluate(artifact)
    p=args.output/'model.json';p.write_text(json.dumps(artifact,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    restored=json.loads(p.read_text(encoding='utf-8'))
    report['reload_exact']=PPOAllocationPolicy.from_artifact(restored)==PPOAllocationPolicy.from_artifact(artifact)
    report['artifact_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    report['wall_s']=perf_counter()-started
    (args.output/'training.json').write_text(json.dumps(log,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (args.output/'evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(report['summary'],indent=2),flush=True)
