from pathlib import Path
import argparse
import json
from hrc_studio.experiments.export import export_run

if __name__ == '__main__':
    p=argparse.ArgumentParser(description='Verify and export a matched synthetic experiment checkpoint')
    p.add_argument('run',type=Path); p.add_argument('output',type=Path)
    p.add_argument('--include-private',action='store_true',help='write separate offline private worker diagnostics')
    args=p.parse_args()
    print(json.dumps(export_run(args.run,args.output,include_private=args.include_private),indent=2))
