"""Task graph and postcondition acceptance tests; fixtures do not simulate tasks."""
from dataclasses import replace
import math
from pathlib import Path
from unittest import TestCase
from hrc_studio.core.contracts import BodyState, ContactState, PhysicsSnapshot
from hrc_studio.task import (
    AGENTS,HUMAN,ROBOT,TaskCoordinator,TaskConflict,TaskGraph,TaskSpec,TaskStatus,
    BASE,COVER_STAGE,LEFT,RIGHT,FULL_ASSEMBLY,assembly_graph,verify_placement,
)

ROOT=Path(__file__).resolve().parents[1]
DT=2_000_000
EMPTY=frozenset()
IDENTITY=(1.,0.,0.,0.)

def fixture(tick=0,*,staged=False,held_contact=False):
    b=[
        BodyState("base_jig",(0.,-.18,.905),IDENTITY),
        BodyState("cover_jig",(.02,.05,.905),IDENTITY),
        BodyState("base_source",(-.24,-.18,.905),IDENTITY),
        BodyState("cover_source",(-.24,.03,.905),IDENTITY),
        BodyState("base",(0.,-.18,.919) if staged else (-.24,-.18,.919),IDENTITY),
        BodyState("cover",(.02,.05,.916) if staged else (-.24,.03,.916),IDENTITY),
        BodyState("left_block",(.2,-.09,.93),IDENTITY),
        BodyState("right_block",(.26,-.09,.93),IDENTITY),
        BodyState("tab_1",(.2,0.,.9175),IDENTITY),
        BodyState("tab_2",(.26,0.,.9175),IDENTITY),
        BodyState("insert_1",(.2,.09,.9175),IDENTITY),
        BodyState("insert_2",(.26,.09,.9175),IDENTITY),
        BodyState("part_tray",(.255,0.,.905),IDENTITY),
    ]
    contacts=[
        ContactState("base","base_jig" if staged else "base_source",-1e-5,(0.,0.,0.),1.962),
        ContactState("cover","cover_jig" if staged else "cover_source",-1e-5,(0.,0.,0.),1.1772),
        *(ContactState(part,"part_tray",-1e-5,(0.,0.,0.),.1) for part in
          ("left_block","right_block","tab_1","tab_2","insert_1","insert_2"))
    ]
    if held_contact:
        contacts.append(ContactState("cover","panda_left_finger",-.00001,(0.,0.,0.),.4))
    return PhysicsSnapshot(tick,tick*DT,body_states=tuple(b),contacts=tuple(contacts))

def complete_window(c,attempt,first=1,*,staged=True):
    c.mark_execution_done(attempt.id,fixture(first,staged=staged))
    for tick in range(first,first+c.verification_ns//DT+1):
        result=c.sample(attempt.id,fixture(tick,staged=staged),held_parts=EMPTY)
    return result

class GraphTests(TestCase):
    def test_graph_validation(self):
        graph=assembly_graph()
        self.assertEqual(set(graph.topological_ids),{f"A{i}" for i in range(1,9)})
        for task in graph.tasks:
            self.assertTrue(all(graph.topological_ids.index(dep)<graph.topological_ids.index(task.id) for dep in task.dependencies))
        with self.assertRaisesRegex(ValueError,"duplicate"):
            TaskGraph((graph.tasks[0],graph.tasks[0]))
        with self.assertRaisesRegex(ValueError,"unknown dependency"):
            TaskGraph((graph.tasks[2],))
        with self.assertRaisesRegex(ValueError,"cyclic"):
            TaskGraph((replace(graph.tasks[0],dependencies=("A2",)),replace(graph.tasks[1],dependencies=("A1",))))
        with self.assertRaises(ValueError):
            replace(graph.tasks[0],resources=("base_jig",))

    def test_default_capabilities_conservative_process_rules(self):
        c=TaskCoordinator(assembly_graph())
        self.assertTrue(all(not a.feasible for a in c.candidates(fixture(),held_parts=EMPTY)))
        self.assertIn("physical capability not validated",c.candidates(fixture(),held_parts=EMPTY)[0].rejection_reason)
        with self.assertRaises(ValueError):
            c.set_validated_capabilities((("A6",ROBOT),))
        with self.assertRaises(ValueError):
            c.set_validated_capabilities((("missing",HUMAN),))

    def test_atomic_locks_and_concurrency(self):
        c=TaskCoordinator(assembly_graph(),validated_capabilities=(("A1",HUMAN),("A1",ROBOT),("A2",HUMAN),("A2",ROBOT),("A3",ROBOT)))
        a1=c.dispatch("A1",HUMAN,fixture(),held_parts=EMPTY)
        before=dict(c.reservations)
        for task,agent in (("A1",ROBOT),("A2",HUMAN),("A3",ROBOT)):
            with self.assertRaises(TaskConflict):
                c.dispatch(task,agent,fixture(),held_parts=EMPTY)
            self.assertEqual(dict(c.reservations),before)
        a2=c.dispatch("A2",ROBOT,fixture(),held_parts=EMPTY)
        self.assertEqual(set(c.active_agents),set(AGENTS))
        self.assertEqual(set(c.reservations.values()),{a1.id,a2.id})
        with self.assertRaises(TaskConflict):
            c.set_validated_capabilities(())

    def test_distinct_tasks_contend_for_shared_fixture(self):
        c=TaskCoordinator(assembly_graph(),validated_capabilities=(("A1",HUMAN),("A3",ROBOT),("A4",HUMAN)),verification_ns=DT)
        a=c.dispatch("A1",HUMAN,fixture(),held_parts=EMPTY)
        self.assertTrue(complete_window(c,a).completed)
        a3=c.dispatch("A3",ROBOT,fixture(3,staged=True),held_parts=EMPTY)
        before=dict(c.reservations)
        with self.assertRaisesRegex(TaskConflict,"exclusive resource"):
            c.dispatch("A4",HUMAN,fixture(3,staged=True),held_parts=EMPTY)
        self.assertEqual(dict(c.reservations),before)
        self.assertEqual(set(before.values()),{a3.id})
        self.assertNotIn("right_block",before)

    def test_runtime_and_physical_prerequisites(self):
        c=TaskCoordinator(assembly_graph(),validated_capabilities=(("A1",HUMAN),))
        with self.assertRaisesRegex(TaskConflict,"runtime feasibility"):
            c.dispatch("A1",HUMAN,fixture(),held_parts=EMPTY,runtime_ineligible={("A1",HUMAN):"obstacle"})
        with self.assertRaisesRegex(TaskConflict,"unavailable"):
            c.dispatch("A1",HUMAN,fixture(),held_parts=EMPTY,available_agents=())
        with self.assertRaisesRegex(TaskConflict,"held"):
            c.dispatch("A1",HUMAN,fixture(),held_parts={"base"})
        bad=replace(fixture(),contacts=())
        with self.assertRaisesRegex(TaskConflict,"not safely resting"):
            c.dispatch("A1",HUMAN,bad,held_parts=EMPTY)
        self.assertFalse(c.reservations)

    def test_physical_dependency_recheck(self):
        c=TaskCoordinator(assembly_graph(),validated_capabilities=(("A1",HUMAN),("A3",ROBOT)),verification_ns=DT)
        a=c.dispatch("A1",HUMAN,fixture(),held_parts=EMPTY)
        self.assertTrue(complete_window(c,a).completed)
        with self.assertRaisesRegex(TaskConflict,"physical prerequisite"):
            c.dispatch("A3",ROBOT,fixture(3),held_parts=EMPTY)
        a3=c.dispatch("A3",ROBOT,fixture(3,staged=True),held_parts=EMPTY)
        self.assertEqual(a3.task_id,"A3")

    def test_completion_requires_acknowledgement_and_stable_continuous_window(self):
        c=TaskCoordinator(assembly_graph(),validated_capabilities=(("A2",ROBOT),),verification_ns=3*DT)
        attempt=c.dispatch("A2",ROBOT,fixture(),held_parts=EMPTY)
        self.assertFalse(c.sample(attempt.id,fixture(1,staged=True),held_parts=EMPTY).checks.passed)
        c.mark_execution_done(attempt.id,fixture(1,staged=True))
        self.assertFalse(c.sample(attempt.id,fixture(1,staged=True),held_parts=EMPTY).completed)
        # Repeated samples and skipped ticks cannot back-fill a continuous window.
        for tick in (1,2,5,6):
            self.assertFalse(c.sample(attempt.id,fixture(tick,staged=True),held_parts=EMPTY).completed)
        self.assertFalse(c.sample(attempt.id,fixture(7,staged=True),held_parts={"cover"}).checks.passed)
        for tick in (8,9,10):
            self.assertFalse(c.sample(attempt.id,fixture(tick,staged=True),held_parts=EMPTY).completed)
        result=c.sample(attempt.id,fixture(11,staged=True),held_parts=EMPTY)
        self.assertTrue(result.completed)
        self.assertEqual(result.settled_ns,3*DT)
        self.assertEqual(c.statuses["A2"],TaskStatus.SUCCEEDED)
        self.assertFalse(c.reservations)
        with self.assertRaises(TaskConflict):
            c.sample(attempt.id,fixture(12,staged=True),held_parts=EMPTY)

    def test_recovery_retains_locks_bounds_attempts_and_propagates_failure(self):
        c=TaskCoordinator(assembly_graph(),validated_capabilities=(("A1",HUMAN),),max_attempts=2)
        for n in (1,2):
            attempt=c.dispatch("A1",HUMAN,fixture(n),held_parts=EMPTY)
            self.assertEqual(attempt.number,n)
            c.fail(attempt.id,fixture(n),"grasp slip")
            before=dict(c.reservations)
            with self.assertRaises(TaskConflict):
                c.confirm_safe_release(attempt.id,fixture(n),held_parts={"base"},controllers_safe=True)
            with self.assertRaises(TaskConflict):
                c.confirm_safe_release(attempt.id,fixture(n),held_parts=EMPTY,controllers_safe=False)
            self.assertEqual(dict(c.reservations),before)
            c.confirm_safe_release(attempt.id,fixture(n),held_parts=EMPTY,controllers_safe=True)
            self.assertFalse(c.reservations)
        self.assertEqual(c.statuses["A1"],TaskStatus.FAILED)
        self.assertEqual(c.statuses["A3"],TaskStatus.FAILED)
        self.assertEqual(c.statuses["A7"],TaskStatus.FAILED)
        self.assertEqual(c.statuses["A2"],TaskStatus.PENDING)
        with self.assertRaises(TaskConflict):
            c.dispatch("A1",HUMAN,fixture(3),held_parts=EMPTY)

    def test_episode_expiration_and_stale_snapshot(self):
        c=TaskCoordinator(assembly_graph(),validated_capabilities=(("A1",HUMAN),),episode_limit_ns=2*DT)
        attempt=c.dispatch("A1",HUMAN,fixture(1),held_parts=EMPTY)
        with self.assertRaises(ValueError):
            c.candidates(fixture(0),held_parts=EMPTY)
        c.expire(fixture(2))
        self.assertEqual(c.statuses["A1"],TaskStatus.RECOVERING)
        self.assertFalse(c.terminal)
        c.confirm_safe_release(attempt.id,fixture(2),held_parts=EMPTY,controllers_safe=True)
        self.assertTrue(c.terminal)
        self.assertFalse(c.complete)

    def test_inspection_and_intermediate_gate(self):
        # Isolated A8 test fixture, demonstrating that all-parts completion
        # cannot substitute for the trusted inspection event.
        source=assembly_graph().by_id["A8"]
        isolated=TaskGraph((replace(source,dependencies=(),required_before=(),completion=(BASE,)),))
        c=TaskCoordinator(isolated,validated_capabilities=(("A8",HUMAN),),verification_ns=DT)
        a=c.dispatch("A8",HUMAN,fixture(),held_parts=EMPTY)
        with self.assertRaisesRegex(TaskConflict,"inspection"):
            c.mark_execution_done(a.id,fixture())
        c.mark_inspection_done(a.id,fixture())
        self.assertTrue(complete_window(c,a).completed)
        source=assembly_graph().by_id["A7"]
        isolated=TaskGraph((replace(source,dependencies=(),required_before=(),completion=(BASE,),intermediate=(COVER_STAGE,)),))
        c=TaskCoordinator(isolated,validated_capabilities=(("A7",ROBOT),),verification_ns=DT)
        a=c.dispatch("A7",ROBOT,fixture(),held_parts=EMPTY)
        with self.assertRaisesRegex(TaskConflict,"intermediate"):
            c.mark_execution_done(a.id,fixture())
        self.assertFalse(c.sample_intermediate(a.id,fixture(1,staged=True),held_parts=EMPTY).completed)
        self.assertTrue(c.sample_intermediate(a.id,fixture(2,staged=True),held_parts=EMPTY).completed)
        self.assertTrue(complete_window(c,a,3).completed)

class PhysicalPredicateTests(TestCase):
    def test_reject_bad_pose_orientation_velocity_support_and_hold(self):
        snapshot=fixture(staged=True)
        self.assertTrue(verify_placement(COVER_STAGE,snapshot,held_parts=EMPTY).passed)
        for kwargs in ({"position_m":(.03,.06,.916)},{"orientation_wxyz":(0.,0.,0.,1.)},
                       {"linear_velocity_mps":(.03,0.,0.)},{"angular_velocity_radps":(0.,0.,.2)}):
            altered=replace(snapshot,body_states=tuple(replace(b,**kwargs) if b.body_id=="cover" else b for b in snapshot.body_states))
            self.assertFalse(verify_placement(COVER_STAGE,altered,held_parts=EMPTY).passed)
        self.assertFalse(verify_placement(COVER_STAGE,snapshot,held_parts={"cover"}).passed)
        self.assertFalse(verify_placement(COVER_STAGE,fixture(staged=True,held_contact=True),held_parts=EMPTY).passed)
        bad=replace(snapshot,contacts=tuple(c for c in snapshot.contacts if c.body_a!="cover"))
        self.assertFalse(verify_placement(COVER_STAGE,bad,held_parts=EMPTY).passed)
        deep=replace(snapshot,contacts=tuple(replace(c,distance_m=-.01) if c.body_a=="cover" else c for c in snapshot.contacts))
        self.assertFalse(verify_placement(COVER_STAGE,deep,held_parts=EMPTY).passed)

    def test_relative_reference_rotation(self):
        q=(math.sqrt(.5),0.,0.,math.sqrt(.5))
        snapshot=PhysicsSnapshot(0,0,body_states=(
            BodyState("base",(1.,2.,3.),q),
            BodyState("left_block",(1.,2.-.052,3.+.029),q),
        ),contacts=(ContactState("base","left_block",0.,(1.,2.,3.),.5886),))
        self.assertTrue(verify_placement(LEFT,snapshot,held_parts=EMPTY).passed)

    def test_live_engine_full_verification_window(self):
        # Seed cover into target as a fixture before dispatch. This exercises
        # real state samples and the 0.5-second gate; no physical action is
        # credited as completed by this test fixture's manual initialization.
        import mujoco as mj
        from hrc_studio.physics import MujocoBackend
        backend=MujocoBackend.from_xml_path(ROOT/"assets/workcells/assembly_v1.xml",reset_keyframe="panda_home")
        m,d=backend.model,backend.data
        j=mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,"cover_free")
        site=mj.mj_name2id(m,mj.mjtObj.mjOBJ_SITE,"target_cover_stage")
        a=m.jnt_qposadr[j]
        d.qpos[a:a+7]=[*d.site_xpos[site],1.,0.,0.,0.]
        mj.mj_forward(m,d)
        snapshot=backend.step(300)
        c=TaskCoordinator(assembly_graph(),validated_capabilities=(("A2",ROBOT),))
        attempt=c.dispatch("A2",ROBOT,snapshot,held_parts=EMPTY)
        c.mark_execution_done(attempt.id,snapshot)
        for _ in range(250):
            result=c.sample(attempt.id,snapshot,held_parts=EMPTY)
            self.assertFalse(result.completed)
            snapshot=backend.step()
        result=c.sample(attempt.id,snapshot,held_parts=EMPTY)
        self.assertTrue(result.completed,result.checks.reasons)
        self.assertEqual(result.settled_ns,500_000_000)

    def test_live_engine_targets_and_full_assembly_support(self):
        # Start a real MuJoCo geometry-only reference fixture using the
        # exact target site names. This test verifies predicates, not tasks.
        import mujoco as mj
        from hrc_studio.physics import MujocoBackend
        backend=MujocoBackend.from_xml_path(ROOT/"assets/workcells/assembly_v1.xml",reset_keyframe="panda_home")
        snapshot=backend.step(300)
        self.assertFalse(verify_placement(BASE,snapshot,held_parts=EMPTY).passed)
        self.assertFalse(verify_placement(COVER_STAGE,snapshot,held_parts=EMPTY).passed)
        self.assertTrue(TaskCoordinator(assembly_graph(),validated_capabilities=(("A1",ROBOT),)).candidates(snapshot,held_parts=EMPTY)[1].feasible)
        m,d=backend.model,backend.data
        sites={"base":"target_base","left_block":"target_left_block","right_block":"target_right_block",
               "tab_1":"target_tab_1","tab_2":"target_tab_2","insert_1":"target_insert_1",
               "insert_2":"target_insert_2","cover":"target_cover_final"}
        for part,site in sites.items():
            j=mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,part+"_free")
            s=mj.mj_name2id(m,mj.mjtObj.mjOBJ_SITE,site)
            a=m.jnt_qposadr[j]
            d.qpos[a:a+7]=[*d.site_xpos[s],1.,0.,0.,0.]
            v=m.jnt_dofadr[j]
            d.qvel[v:v+6]=0.
            mj.mj_forward(m,d)
        snapshot=backend.step(500)
        for placement in FULL_ASSEMBLY:
            with self.subTest(part=placement.part):
                result=verify_placement(placement,snapshot,held_parts=EMPTY)
                self.assertTrue(result.passed,result.reasons)

