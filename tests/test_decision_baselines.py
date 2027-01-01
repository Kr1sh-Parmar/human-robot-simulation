import pytest

from hrc_studio.config import ModelSpec
from hrc_studio.core.contracts import (
    ActionCandidate, Belief, Observation, PerformanceBelief, LatentHumanState,
)
from hrc_studio.core.rng import KeyedRNG
from hrc_studio.decision.baselines import (
    ALLOCATION_MODES, BaselinePolicy, FixedAuthorityPolicy, NoAvailableLeaderError,
    register_baselines,
)
from hrc_studio.registry import ModelRegistry


OBSERVATION = Observation(7, 14_000_000)
BELIEF = Belief(7, "fixture_belief", (
    PerformanceBelief("human", "A1", 7., 2., .1),
    PerformanceBelief("robot", "A1", 3., 1., .8),
    PerformanceBelief("robot", "A2", .1, 0., 0.),
))
HUMAN = ActionCandidate("A1:human", "assign", "A1", "human")
ROBOT = ActionCandidate("A1:robot", "assign", "A1", "robot")
BLOCKED = ActionCandidate("A2:robot", "assign", "A2", "robot", False, "collision")
WAIT = ActionCandidate("wait", "wait")
CANDIDATES = (ROBOT, BLOCKED, WAIT, HUMAN)


def evaluations(decision):
    return {entry.candidate.action_id: entry for entry in decision.evaluations}


@pytest.mark.parametrize(("mode", "expected"), [
    ("human_first", HUMAN.action_id),
    ("robot_first", ROBOT.action_id),
    ("fastest", ROBOT.action_id),
    ("expected_loss", HUMAN.action_id),
])
def test_hand_calculated_baselines(mode, expected):
    decision = BaselinePolicy(mode, duration_scale_s=2., failure_penalty_s=10.).choose(
        OBSERVATION, BELIEF, CANDIDATES, "human")
    assert decision.selected_action_id == expected
    by_id = evaluations(decision)
    assert by_id[HUMAN.action_id].expected_loss == 4.
    assert by_id[ROBOT.action_id].expected_loss == 5.5
    if mode == "fastest":
        assert by_id[ROBOT.action_id].score == 1.5
    assert by_id[BLOCKED.action_id].candidate == BLOCKED
    assert by_id[BLOCKED.action_id].expected_loss is None
    assert by_id[BLOCKED.action_id].score is None
    assert all(a.tail_loss is None for a in decision.evaluations)
    # Leader identity is a separate axis and cannot bias allocation.
    robot_led = BaselinePolicy(mode, duration_scale_s=2., failure_penalty_s=10.).choose(
        OBSERVATION, BELIEF, tuple(reversed(CANDIDATES)), "robot")
    assert robot_led.selected_action_id == expected
    assert robot_led.evaluations == decision.evaluations


def test_random_matches_keyed_uniform_fixture_order_independent():
    selected = []
    ids = (HUMAN.action_id, ROBOT.action_id)
    for seed in range(30):
        random = BaselinePolicy("random_feasible", run_seed=seed)
        result = random.choose(OBSERVATION, BELIEF, CANDIDATES, "human")
        reference = KeyedRNG(seed).stream(
            "allocation.baseline.random", OBSERVATION.tick, OBSERVATION.time_ns, *ids)
        assert result.selected_action_id == ids[reference.randrange(2)]
        assert result.selected_action_id == random.choose(
            OBSERVATION, BELIEF, tuple(reversed(CANDIDATES)), "robot").selected_action_id
        selected.append(result.selected_action_id)
    assert set(selected) == set(ids)


def test_score_ties_are_action_id_order():
    equal = Belief(7, "equal", (
        PerformanceBelief("human", "A1", 3., 0., .2),
        PerformanceBelief("robot", "A1", 3., 0., .2),
    ))
    for mode in ["fastest", "expected_loss"]:
        result = BaselinePolicy(mode).choose(OBSERVATION, equal, CANDIDATES, "robot")
        assert result.selected_action_id == HUMAN.action_id


@pytest.mark.parametrize("mode", ALLOCATION_MODES)
def test_all_modes_never_choose_ineligible(mode):
    # No feasible assignments, but explicit wait candidate remains.
    decision = BaselinePolicy(mode).choose(OBSERVATION, BELIEF, (BLOCKED, WAIT), "robot")
    assert decision.selected_action_id == WAIT.action_id
    assert evaluations(decision)[BLOCKED.action_id].candidate.rejection_reason == "collision"
    no_wait = BaselinePolicy(mode).choose(OBSERVATION, BELIEF, (BLOCKED,), "robot")
    assert no_wait.selected_action_id is None
    assert "no_action" in no_wait.reason


def test_human_first_falls_back_to_robot_when_human_masked():
    rejected = ActionCandidate(HUMAN.action_id, HUMAN.kind, "A1", "human", False, "busy")
    decision = BaselinePolicy("human_first").choose(
        OBSERVATION, BELIEF, (rejected, ROBOT), "human")
    assert decision.selected_action_id == ROBOT.action_id
    assert decision.reason == "human_unavailable_for_dispatch"


@pytest.mark.parametrize("mode", ["fastest", "expected_loss"])
def test_missing_forecast_is_never_fabricated_as_zero(mode):
    missing = Belief(7, "missing", (PerformanceBelief("robot", "A1", 3., 0., 0.),))
    result = BaselinePolicy(mode).choose(OBSERVATION, missing, CANDIDATES, "human")
    assert result.selected_action_id == ROBOT.action_id
    assert evaluations(result)[HUMAN.action_id].score is None
    assert "unscored_dispatches=1" in result.reason
    result = BaselinePolicy(mode).choose(
        OBSERVATION, Belief(7, "empty"), CANDIDATES, "human")
    assert result.selected_action_id == WAIT.action_id
    assert result.reason == "no_scored_dispatch;wait"


def test_fixed_authority_and_execution_are_independent():
    belief = BELIEF
    human = FixedAuthorityPolicy("human")
    robot = FixedAuthorityPolicy("robot")
    h = human.select(OBSERVATION, belief, ("robot", "human"), "robot")
    r = robot.select(OBSERVATION, belief, ("human", "robot"), "human")
    assert h.leader_id == "human" and r.leader_id == "robot"
    assert BaselinePolicy("robot_first").choose(
        OBSERVATION, belief, CANDIDATES, h.leader_id).selected_action_id == ROBOT.action_id
    assert BaselinePolicy("human_first").choose(
        OBSERVATION, belief, CANDIDATES, r.leader_id).selected_action_id == HUMAN.action_id
    fallback = human.select(OBSERVATION, belief, ("robot",), "human")
    assert fallback.leader_id == "robot"
    assert fallback.reason == "fixed_preferred_unavailable_fallback"
    assert "keep_incumbent" in human.select(OBSERVATION, belief, ("robot",), "robot").reason
    assert human.select(OBSERVATION, belief, ("human", "robot"), "robot").leader_id == "human"
    with pytest.raises(NoAvailableLeaderError):
        robot.select(OBSERVATION, belief, (), "robot")


def test_rejects_future_or_private_observations():
    with pytest.raises(ValueError, match="future belief"):
        BaselinePolicy("human_first").choose(OBSERVATION, Belief(8, "future"), CANDIDATES, "robot")
    with pytest.raises(ValueError, match="future belief"):
        FixedAuthorityPolicy("robot").select(OBSERVATION, Belief(9, "future"), ("robot",), "human")
    private = LatentHumanState("human", .4, .2, .7, True, .2)
    with pytest.raises(ValueError, match="public Observation"):
        BaselinePolicy("human_first").choose(private, BELIEF, CANDIDATES, "robot")


def test_unknown_action_and_duplicate_ids_never_dispatch():
    unsupported = ActionCandidate("unsupported", "teleport", "A1", "robot")
    result = BaselinePolicy("random_feasible").choose(
        OBSERVATION, BELIEF, (unsupported,), "human")
    assert result.selected_action_id is None
    assert result.evaluations[0].candidate == unsupported
    with pytest.raises(ValueError, match="duplicate"):
        BaselinePolicy("robot_first").choose(OBSERVATION, BELIEF, (ROBOT, ROBOT), "human")


def test_registered_plugins_are_replaceable_with_parameters():
    registry = ModelRegistry()
    register_baselines(registry)
    assert len(registry.descriptions()) == 7
    spec = ModelSpec("expected_loss", "1", '{"failure_penalty_s":0}')
    policy = registry.construct("allocation", spec, available_observations=frozenset())
    assert policy.choose(OBSERVATION, BELIEF, CANDIDATES, "human").selected_action_id == ROBOT.action_id
    authority = registry.construct("authority", ModelSpec("fixed_robot", "1", "{}"),
                                   available_observations=frozenset())
    assert authority.select(OBSERVATION, BELIEF, ("human", "robot"), "human").leader_id == "robot"
    with pytest.raises(ValueError):
        registry.construct("allocation", ModelSpec("fastest", "1", '{"duration_scale_s":0}'),
                           available_observations=frozenset())

def test_shared_task_coordinator_mask_and_explicit_runtime_rejections():
    # Capabilities here are an isolated eligibility test fixture, not a
    # declaration that a robot/human can perform these tasks in production.
    from pathlib import Path
    from hrc_studio.physics import MujocoBackend
    from hrc_studio.task.graph import assembly_graph
    from hrc_studio.task.coordinator import TaskCoordinator

    root = Path(__file__).resolve().parents[1]
    backend = MujocoBackend.from_xml_path(
        root / "assets/workcells/assembly_v1.xml", reset_keyframe="panda_home")
    coordinator = TaskCoordinator(
        assembly_graph(), validated_capabilities=(("A1", "human"), ("A1", "robot"), ("A2", "robot")))
    backend.step(300)
    snapshot = backend.snapshot()
    candidates = coordinator.candidates(
        snapshot, held_parts=(), runtime_ineligible={("A1", "robot"): "blocked approach"})
    visible = Observation(snapshot.tick, snapshot.time_ns)
    forecast = Belief(snapshot.tick, "fixture", (
        PerformanceBelief("human", "A1", 9., 0., 0.),
        PerformanceBelief("robot", "A1", .1, 0., 0.),
        PerformanceBelief("robot", "A2", 2., 0., 0.),
    ))
    feasible = {c.action_id for c in candidates if c.feasible}
    assert feasible == {"A1:human", "A2:robot"}
    reasons = {c.action_id: c.rejection_reason for c in candidates if not c.feasible}
    assert "blocked approach" in reasons["A1:robot"]
    for mode in ALLOCATION_MODES:
        decision = BaselinePolicy(mode).choose(visible, forecast, candidates, "robot")
        assert decision.selected_action_id in feasible
        assert {e.candidate.action_id: e.candidate.rejection_reason for e in decision.evaluations
                if not e.candidate.feasible} == reasons
        assert all(e.score is None for e in decision.evaluations if not e.candidate.feasible)

