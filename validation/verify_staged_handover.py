from pathlib import Path
from dataclasses import asdict
import argparse,hashlib,json,platform,time
import mujoco,numpy
from hrc_studio.physics import MujocoBackend
from hrc_studio.robot.parking import RobotParkingController, is_robot_parked
from hrc_studio.human.execution import HumanTaskController
from hrc_studio.task.safety import SafetySupervisor
from hrc_studio.task.handover import StagedHandover, STAGED_LEFT
from hrc_studio.task.verification import verify_placement
from hrc_studio.task.graph import BASE, LEFT
from hrc_studio.task.workspace import is_human_parked

parser=argparse.ArgumentParser(description="Native staged handover from reset; retain original evidence")
parser.add_argument("--output",type=Path,required=True)
args=parser.parse_args()
if args.output.exists(): parser.error("Output already exists; choose a fresh evidence filename")
files=[Path("validation/verify_staged_handover.py"),*Path("src/hrc_studio").rglob("*.py"),
       *Path("assets/workcells").glob("*.xml")]
def fingerprints():
    return {p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
start_hash=fingerprints()
b=MujocoBackend.from_xml_path(Path('assets/workcells/assembly_handover_v1.xml'),reset_keyframe='panda_home')
b.step(300)
s=SafetySupervisor(b); minsep=.25
p=RobotParkingController(b,seed=42)
while not p.status.terminal:
    r=s.observe(); assert r.permit_motion,r
    p.set_speed_factor(r.speed_limit_factor)
    if p.prepare_tick(): b.step(); p.finish_tick()
    assert b.tick<5000
print('park',p.status,flush=True)
assert p.status.state=='completed' and is_robot_parked(b)
h=HumanTaskController(b,'A1')
while not h.status.terminal:
    r=s.observe(); assert r.permit_motion,r
    h.motion.set_speed_factor(r.speed_limit_factor)
    if h.prepare_tick():
        assert s.observe(refresh_kinematics=True).permit_motion
        b.step(); h.finish_tick()
    assert b.tick<35000
print('A1',h.status,verify_placement(BASE,b.snapshot(),held_parts=frozenset()),flush=True)
assert h.status.state=='completed' and is_human_parked(b)
c=StagedHandover(b,seed=42)
wall=time.perf_counter(); last_phase=''; start=b.tick
while not c.terminal:
    if c.prepare_tick(): b.step(); c.finish_tick()
    phase=(c.phase,c.custody,c._child.status.stage if c._child else '')
    if phase!=last_phase:
        print(b.tick,phase,c.min_distance_m,flush=True); last_phase=phase
    assert b.tick-start<52000
print(c.state,c.reason, c.events,c.min_distance_m,flush=True)
print(c.robot_result,flush=True)
result=dict(state=c.state,reason=c.reason,start_tick=start,end_tick=b.tick,wall_s=time.perf_counter()-wall,dt_ns=b.dt_ns,min_distance_m=c.min_distance_m,events=[asdict(e) for e in c.events],robot_result=asdict(c.robot_result) if c.robot_result else None,final_base=asdict(verify_placement(BASE,b.snapshot(),held_parts=frozenset(c.held_parts))),final_left=asdict(verify_placement(LEFT,b.snapshot(),held_parts=frozenset(c.held_parts))),safety_events=[asdict(e) for e in c.monitor.events],custody=c.custody,reserved=c.reserved)
end_hash=fingerprints()
result.update(seed=42,python=platform.python_version(),mujoco=mujoco.__version__,numpy=numpy.__version__,
              source_hashes=start_hash,source_unchanged=start_hash==end_hash,
              changed_sources=[p for p in files if start_hash[p.as_posix()]!=end_hash[p.as_posix()]])
result["changed_sources"]=[p.as_posix() for p in result["changed_sources"]]
args.output.parent.mkdir(parents=True,exist_ok=True)
with args.output.open("x",encoding="utf8") as stream: json.dump(result,stream,indent=2)
assert c.state=='completed',c.reason

