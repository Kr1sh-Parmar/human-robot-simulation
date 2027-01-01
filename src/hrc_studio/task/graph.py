"""Declarative DAG, explicit nominal process capabilities and assembly targets."""
from __future__ import annotations
from dataclasses import dataclass, replace
from types import MappingProxyType
from ..core.contracts import require_name
from .verification import Placement

HUMAN = "human"
ROBOT = "robot"
AGENTS = (HUMAN,ROBOT)


def _names(items, label, *, required=False):
    result=tuple(items)
    if required and not result:
        raise ValueError(f"{label} must not be empty")
    for item in result:
        require_name(item,label)
    if len(set(result)) != len(result):
        raise ValueError(f"duplicate {label}")
    return result


@dataclass(frozen=True, slots=True)
class TaskSpec:
    id: str
    label: str
    dependencies: tuple[str, ...]
    eligible_agents: tuple[str, ...]
    resources: tuple[str, ...]
    parts: tuple[str, ...]
    completion: tuple[Placement, ...]
    required_before: tuple[Placement, ...] = ()
    intermediate: tuple[Placement, ...] = ()
    inspection_required: bool = False
    required_agents: tuple[str, ...] = ()  # additional simultaneous ownership, not motion

    def __post_init__(self):
        require_name(self.id,"task ID")
        require_name(self.label,"task label")
        for key in ("dependencies","eligible_agents","resources","parts","required_agents"):
            object.__setattr__(self,key,_names(getattr(self,key),key,required=key in ("eligible_agents","resources","parts")))
        if self.id in self.dependencies:
            raise ValueError("self-dependency")
        if not set(self.parts).issubset(self.resources):
            raise ValueError("every manipulated/inspected part must have an exclusive lock")
        if not set(self.eligible_agents).issubset(AGENTS) or not set(self.required_agents).issubset(AGENTS):
            raise ValueError("unknown executor")
        for key in ("completion","required_before","intermediate"):
            values=tuple(getattr(self,key))
            if any(type(value) is not Placement for value in values):
                raise ValueError("placement records required")
            if len({v.part for v in values}) != len(values):
                raise ValueError(f"duplicate part in {key}")
            object.__setattr__(self,key,values)
        if not self.completion:
            raise ValueError("task requires physical completion predicates")
        if type(self.inspection_required) is not bool:
            raise ValueError("inspection_required must be boolean")


class TaskGraph:
    def __init__(self, tasks):
        records=tuple(tasks)
        if not records or any(type(t) is not TaskSpec for t in records):
            raise ValueError("non-empty TaskSpec graph required")
        ids={t.id for t in records}
        if len(ids) != len(records):
            raise ValueError("duplicate task IDs")
        by_id={t.id:t for t in records}
        for task in records:
            if not set(task.dependencies).issubset(ids):
                raise ValueError(f"unknown dependency in {task.id}")
        ordered=[]
        pending=list(records)
        while pending:
            ready=[task for task in pending if set(task.dependencies).issubset(ordered)]
            if not ready:
                raise ValueError("cyclic task graph")
            for task in ready:
                ordered.append(task.id)
                pending.remove(task)
        self.tasks=records
        self.by_id=MappingProxyType(by_id)
        self.topological_ids=tuple(ordered)


# Fixed transforms in assets/workcells/assembly_v1.xml. Positions relative to
# fixture/base BODY frames rather than assuming a stationary world position.
BASE=Placement("base","base_jig",(0.,0.,.014),("base_jig",))
COVER_STAGE=Placement("cover","cover_jig",(0.,0.,.011),("cover_jig",))
LEFT=Placement("left_block","base",(-.052,0.,.029),("base",),position_tolerance_m=.005)
RIGHT=Placement("right_block","base",(.052,0.,.029),("base",),position_tolerance_m=.005)
TAB1=Placement("tab_1","base",(-.055,-.052,.0165),("base",),position_tolerance_m=.004)
TAB2=Placement("tab_2","base",(.055,-.052,.0165),("base",),position_tolerance_m=.004)
I1_STAGE=Placement("insert_1","cover_jig",(-.032,.078,.0125),("cover_jig",),position_tolerance_m=.005)
I2_STAGE=Placement("insert_2","cover_jig",(.032,.078,.0125),("cover_jig",),position_tolerance_m=.005)
I1=Placement("insert_1","base",(-.026,.043,.0165),("base",),position_tolerance_m=.004)
I2=Placement("insert_2","base",(.026,.043,.0165),("base",),position_tolerance_m=.004)
COVER_FINAL=Placement("cover","base",(0.,0.,.055),("left_block","right_block"))
BASE_PARTS=(BASE,LEFT,RIGHT,TAB1,TAB2)
FULL_ASSEMBLY=(*BASE_PARTS,I1,I2,COVER_FINAL)
PART_IDS=tuple(p.part for p in FULL_ASSEMBLY)


def assembly_graph(*, staged_handover: bool = False) -> TaskGraph:
    """Distinct process graph for the support-mediated A3 experiment."""
    if type(staged_handover) is not bool:
        raise ValueError("staged_handover must be boolean")
    tasks = (
        TaskSpec("A1","Place base in jig",(),AGENTS,("base_jig","base"),("base",),(BASE,)),
        TaskSpec("A2","Stage cover in jig",(),AGENTS,("cover_jig","cover"),("cover",),(COVER_STAGE,)),
        TaskSpec("A3","Seat left block",("A1",),AGENTS,("base_jig","left_block"),("left_block",),(BASE,LEFT),(BASE,)),
        TaskSpec("A4","Seat right block",("A1",),AGENTS,("base_jig","right_block"),("right_block",),(BASE,RIGHT),(BASE,)),
        TaskSpec("A5","Stage inserts",("A2",),AGENTS,("cover_jig","insert_1","insert_2"),("insert_1","insert_2"),
                 (COVER_STAGE,I1_STAGE,I2_STAGE),(COVER_STAGE,)),
        TaskSpec("A6","Seat retention tabs",("A3","A4"),(HUMAN,),("base_jig","tab_1","tab_2"),("tab_1","tab_2"),
                 BASE_PARTS,(BASE,LEFT,RIGHT)),
        TaskSpec("A7","Install inserts and fit cover",("A5","A6"),AGENTS,
                 ("base_jig","cover_jig","cover","insert_1","insert_2"),("cover","insert_1","insert_2"),
                 FULL_ASSEMBLY,(*BASE_PARTS,COVER_STAGE,I1_STAGE,I2_STAGE),(*BASE_PARTS,COVER_STAGE,I1,I2)),
        TaskSpec("A8","Inspect assembly",("A7",),(HUMAN,),("base_jig","assembly",*PART_IDS),PART_IDS,
                 FULL_ASSEMBLY,FULL_ASSEMBLY,inspection_required=True),
    )
    if staged_handover:
        tasks = tuple(replace(t, label="Seat left block via staged handover", eligible_agents=(ROBOT,),
                              resources=(*t.resources,"transfer_pad","exclusive_handover"),
                              required_agents=AGENTS) if t.id=="A3" else t for t in tasks)
    return TaskGraph(tasks)
