"""CPython 3.12 bytecode conditional-jump audit (not source-line coverage.py)."""
from __future__ import annotations
import argparse, dis, hashlib, json, sys, types
from pathlib import Path
from time import perf_counter
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULES = ('authority.py', 'baselines.py', 'lookahead.py', 'risk.py')
TESTS = ('test_adaptive_authority.py', 'test_decision_baselines.py', 'test_decision_risk.py', 'test_retry_lookahead.py', 'test_native_observation_isolation.py', 'test_decision_boundaries.py')

def key(c):
    return (c.co_qualname, c.co_firstlineno, hashlib.sha256(c.co_code).hexdigest())

def branch_map(code):
    """Two possible destinations of each Python conditional and iterator jump."""
    instructions = list(dis.get_instructions(code))
    offsets = {i.offset: n for n,i in enumerate(instructions)}
    for n,i in enumerate(instructions):
        if i.opname.startswith('POP_JUMP_IF_') or i.opname == 'FOR_ITER':
            target = i.argval
            if i.opname == 'FOR_ITER' and instructions[offsets[target]].opname == 'END_FOR':
                target = instructions[offsets[target]+1].offset
            yield key(code), i.offset, i.positions.lineno, {target, instructions[n+1].offset}
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            yield from branch_map(c)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('output',type=Path); args=p.parse_args()
    if sys.version_info[:2] != (3,12):p.error('requires CPython 3.12 monitoring and bytecode')
    if args.output.exists():p.error('choose a new output')
    expected={}; seen={}; unexpected=[]; hashes={}
    for name in MODULES:
        path=ROOT/'src/hrc_studio/decision'/name
        source=path.read_bytes();hashes[name]=hashlib.sha256(source).hexdigest()
        expected[name]={(k,off):(line,targets) for k,off,line,targets in branch_map(compile(source,str(path),'exec'))}
        seen[name]={}
    def record(code,origin,destination):
        name=Path(code.co_filename).name
        if name not in expected or 'hrc_studio' not in code.co_filename or 'decision' not in code.co_filename:return
        item=(key(code),origin)
        if item not in expected[name]:return
        if destination not in expected[name][item][1]:
            row=(name,code.co_qualname,origin,destination)
            if row not in unexpected:unexpected.append(row)
        else:seen[name].setdefault(item,set()).add(destination)
    # Verify both arms of a small conditional and the exit of a for-loop with the runtime event mechanism.
    def probe(x):
        if x: return 1
        for _ in range(2):pass
        return 0
    probe_expected={(k,off):targets for k,off,_,targets in branch_map(probe.__code__)};probe_seen={}
    def callback(c,a,b):
        if c is probe.__code__:probe_seen.setdefault((key(c),a),set()).add(b)
        elif c.co_filename.endswith(tuple(MODULES)):record(c,a,b)
    m=sys.monitoring;tool=4;m.use_tool_id(tool,'hrc conditional branch audit');m.register_callback(tool,m.events.BRANCH,callback);m.set_events(tool,m.events.BRANCH)
    start=perf_counter()
    try:
        assert probe(True)==1 and probe(False)==0 and probe_seen==probe_expected, (probe_seen,probe_expected)
        rc=int(pytest.main(['-q',*(str(ROOT/'tests'/n) for n in TESTS)]))
    finally:
        m.set_events(tool,0);m.register_callback(tool,m.events.BRANCH,None);m.free_tool_id(tool)
    report={};tot=hit=0
    for name,branches in expected.items():
        total=sum(len(v[1]) for v in branches.values());covered=sum(len(s) for s in seen[name].values());tot+=total;hit+=covered
        report[name]={'covered_outcomes':covered,'total_outcomes':total,'percent':100*covered/total if total else None,'missed':[{'function':k[0],'first_line':k[1],'line':line,'jump_offset':off,'missing_destinations':sorted(targets-seen[name].get((k,off),set()))} for (k,off),(line,targets) in branches.items() if targets-seen[name].get((k,off),set())]}
    result={'scope':'Explicit CPython 3.12 POP_JUMP_IF_* and FOR_ITER bytecode outcomes in four decision modules, including uncalled functions; excludes exception edges, implicit generator SEND and other modules. Not standard source-level coverage.py branch coverage.', 'python':sys.version,'source_sha256':hashes,'source_unchanged':all(hashlib.sha256((ROOT/'src/hrc_studio/decision'/n).read_bytes()).hexdigest()==h for n,h in hashes.items()),'test_exit_code':rc,'tests':TESTS,'probe_passed':True,'unexpected_destinations':unexpected,'modules':report,'covered_outcomes':hit,'total_outcomes':tot,'percent':100*hit/tot,'wall_s':perf_counter()-start}
    with args.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print('Conditional bytecode coverage:',hit,'/',tot,'=',round(result['percent'],2),'%', 'unexpected',len(unexpected))
    return rc or int(bool(unexpected) or not result['source_unchanged'])

if __name__=='__main__':raise SystemExit(main())

