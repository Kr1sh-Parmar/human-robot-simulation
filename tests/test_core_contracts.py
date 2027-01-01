"""Engine-independent regression, isolation and serialization tests."""
import dataclasses
import inspect
import json
import random
import unittest

from hrc_studio.core import (
    ActionCandidate, ActionEvaluation, AgentObservation, AllocationPolicy,
    AuthorityPolicy, AuthoritySelection, Belief, BodyState, ContactState,
    Decision, EventLog, FixedStepClock, JointState, KeyedRNG, LatentHumanState,
    Observation, ObservationChannel, ObservationGate, ObservedFeature, PerformanceBelief, PhysicsSnapshot,
    TaskObservation, from_json, to_json,
)


class ClockTests(unittest.TestCase):
    def test_integer_time_no_drift(self):
        initial = FixedStepClock.from_seconds("0.002")
        clock = initial
        for _ in range(1000):
            clock = clock.advance(1000)
        self.assertEqual(clock.tick, 1_000_000)
        self.assertEqual(clock.time_ns, 2_000_000_000_000)
        self.assertEqual(clock.time_s, 2000)
        self.assertEqual(clock, initial.advance(1_000_000))
        self.assertEqual(clock.reset(), initial)
        self.assertEqual(initial.tick, 0)
        self.assertEqual(clock.advance(0), clock)

    def test_bad_ticks_steps_and_dt(self):
        for dt_ns in (False, "2", 0, -1, 0.5):
            with self.subTest(dt_ns=dt_ns), self.assertRaises(ValueError):
                FixedStepClock(dt_ns)
        for dt in ("NaN", "Infinity", "-0.001", "0.0000000001", "abc"):
            with self.subTest(dt=dt), self.assertRaises(ValueError):
                FixedStepClock.from_seconds(dt)
        for steps in (-1, True, 1.2):
            with self.assertRaises(ValueError):
                FixedStepClock().advance(steps)


class KeyedRNGTests(unittest.TestCase):
    def test_repeat_and_domain_isolation(self):
        rng = KeyedRNG(13)
        reference = rng.stream("worker", "task-3", 2).random()
        # Unrelated policy evaluations and other attempts don't perturb this.
        before = random.getstate()
        for index in range(100):
            rng.stream("policy", index).random()
            rng.stream("worker", "task-3", index + 3).random()
        self.assertEqual(reference, rng.stream("worker", "task-3", 2).random())
        self.assertEqual(before, random.getstate())
        self.assertNotEqual(reference, rng.stream("robot", "task-3", 2).random())
        self.assertNotEqual(reference, KeyedRNG(14).stream("worker", "task-3", 2).random())
        self.assertNotEqual(rng.derive_seed("worker", 2), rng.derive_seed("worker", "2"))
        self.assertNotEqual(rng.derive_seed("worker", "ab", "c"),
                            rng.derive_seed("worker", "a", "bc"))

    def test_rng_rejects_bad_keys(self):
        with self.assertRaises(ValueError):
            KeyedRNG(True)
        for domain in (None, "", "  ", 23):
            with self.assertRaises(ValueError):
                KeyedRNG(1).stream(domain)
        for key in (False, 1.0, ["mutable"], None):
            with self.assertRaises(ValueError):
                KeyedRNG(1).stream("worker", key)


class ContractTests(unittest.TestCase):
    def test_inputs_are_copied_and_frozen(self):
        position = [1, 2, 3]
        body = BodyState("fixture", position, [1, 0, 0, 0])
        bodies = [body]
        snapshot = PhysicsSnapshot(0, 0, body_states=bodies)
        position[0] = -100
        bodies.clear()
        self.assertEqual(snapshot.body_states[0].position_m, (1.0, 2.0, 3.0))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            body.body_id = "other"
        features = [ObservedFeature("response-delay", 2.5, 10, "s")]
        obs = Observation(10, 20_000_000, features=features)
        features.clear()
        self.assertEqual(len(obs.features), 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            obs.features[0].value = 999

    def test_snapshot_validates_numbers_and_unique_keys(self):
        with self.assertRaises(ValueError):
            JointState("arm-joint", (float("nan"),), (0.,))
        with self.assertRaises(ValueError):
            BodyState("fixture", (0., 0., 0.), (0., 0., 0., 0.))
        with self.assertRaises(ValueError):
            BodyState("fixture", (0., 0.), (1., 0., 0., 0.))
        joint = JointState("joint", (0.,), (0.,))
        with self.assertRaises(ValueError):
            PhysicsSnapshot(0, 0, joint_states=(joint, joint))

    def test_observation_boundary_and_causality(self):
        private = PhysicsSnapshot(4, 8_000_000)
        latent = LatentHumanState("worker", 0.8, 0.2, 0.9, True, 0.1)
        obs = Observation(4, 8_000_000, agents=(AgentObservation("worker", True),),
                          features=(ObservedFeature("delay", 0.1, 2, "s"),))
        obs_fields = {field.name for field in dataclasses.fields(obs)}
        self.assertEqual(obs_fields, {"tick", "time_ns", "agents", "tasks", "features"})
        for key in ("fatigue", "workload", "skill", "error_probability", "snapshot", "rng"):
            self.assertFalse(hasattr(obs, key))
            self.assertFalse(hasattr(obs.agents[0], key))
            self.assertNotIn(key, to_json(obs))
        self.assertTrue(hasattr(latent, "fatigue"))
        self.assertTrue(hasattr(private, "body_states"))
        with self.assertRaises(ValueError):
            Observation(4, 8_000_000, agents=(latent,))
        with self.assertRaises(ValueError):
            Observation(4, 8_000_000, features=(ObservedFeature("future", 1., 5),))
        with self.assertRaises(ValueError):
            ObservedFeature("private", latent, 4)
        self.assertEqual(
            list(inspect.signature(AllocationPolicy.choose).parameters),
            ["self", "observation", "belief", "candidates", "leader_id"])
        self.assertEqual(
            list(inspect.signature(AuthorityPolicy.select).parameters),
            ["self", "observation", "belief", "available_leaders", "previous_leader_id"])

    def test_rational_decision_audit_contract(self):
        a = ActionCandidate("a", "assign", "task", "robot")
        b = ActionCandidate("b", "assign", "task", "worker", False, "worker absent")
        evaluations = (ActionEvaluation(a, 4.0, 5.0, 5.0), ActionEvaluation(b))
        decision = Decision(3, "baseline-v1", "worker", "a", evaluations, "least loss")
        self.assertEqual(decision.leader_id, "worker")
        self.assertEqual(decision.evaluations[0].candidate.executor_id, "robot")
        for selection in ("b", "nonexistent"):
            with self.assertRaises(ValueError):
                Decision(3, "baseline-v1", "worker", selection, evaluations, "invalid")
        with self.assertRaises(ValueError):
            ActionCandidate("c", "assign", feasible=False)
        with self.assertRaises(ValueError):
            ActionCandidate("c", "assign", rejection_reason="invalid")
        with self.assertRaises(ValueError):
            PerformanceBelief("worker", "task", 1., 1., 1.1)


class EventTests(unittest.TestCase):
    def test_order_copy_and_sequence(self):
        clock = FixedStepClock()
        log = EventLog()
        details = {"z": True, "a": 2}
        first = log.emit(clock, "reset", "kernel", details)
        details["a"] = 9
        second = log.emit(clock, "dispatch", "decision")
        previous_snapshot = log.snapshot()
        third = log.emit(clock.advance(2), "completed", "task")
        self.assertEqual(first.details, (("a", 2), ("z", True)))
        self.assertEqual((first.seq, second.seq, third.seq), (0, 1, 2))
        self.assertEqual(third.time_ns, 4_000_000)
        self.assertEqual(len(previous_snapshot), 2)
        self.assertEqual(len(log), 3)
        with self.assertRaises(ValueError):
            log.emit(clock.advance(1), "invalid", "kernel")
        with self.assertRaises(ValueError):
            log.emit(FixedStepClock(5000, 4), "invalid", "kernel")
        self.assertEqual(len(log), 3)


class ObservationGateTests(unittest.TestCase):
    def setUp(self):
        self.gate = ObservationGate(
            allowed_agent_ids=("human", "robot"),
            allowed_task_ids=("task-1",),
            allowed_agent_fields=("busy", "active_task", "available"),
            channels=(ObservationChannel("response-delay", "s", "operator-report", True, 5),
                      ObservationChannel("distance", "m", "range-sensor", False, 2)),
        )

    def test_permitted_missing_and_delayed_values(self):
        obs = Observation(10, 20_000_000,
                          (AgentObservation("human", True, False),),
                          (TaskObservation("task-1", "ready"),),
                          (ObservedFeature("response-delay", 1.2, 6, "s"),
                           ObservedFeature("distance", None, 1, "m")))
        self.assertIs(self.gate.validate(obs), obs)
        self.assertEqual(self.gate, from_json(to_json(self.gate), ObservationGate))

    def test_reject_invalid_channel_age_units_and_missing(self):
        valid = ObservedFeature("response-delay", 1.2, 6, "s")
        invalid_feature_sets = (
            (),
            (ObservedFeature("response-delay", None, 6, "s"),),
            (ObservedFeature("response-delay", 1.2, 4, "s"),),
            (ObservedFeature("response-delay", 1.2, 6, "ms"),),
            (valid, ObservedFeature("fatigue", 0.8, 10)),
            (valid, ObservedFeature("distance", 0.3, 7, "m")),
        )
        for features in invalid_feature_sets:
            with self.subTest(features=features), self.assertRaises(ValueError):
                self.gate.validate(Observation(10, 20_000_000, features=features))

    def test_reject_unregistered_entities_and_fields(self):
        valid = (ObservedFeature("response-delay", 1.2, 6, "s"),)
        for agent in (AgentObservation("unknown", True),
                      AgentObservation("human", progress=0.3),
                      AgentObservation("human", active_task="secret-task")):
            with self.subTest(agent=agent), self.assertRaises(ValueError):
                self.gate.validate(Observation(10, 20_000_000, agents=(agent,), features=valid))
        with self.assertRaises(ValueError):
            self.gate.validate(Observation(10, 20_000_000, tasks=(TaskObservation("secret", "ready"),),
                                           features=valid))
        with self.assertRaises(ValueError):
            self.gate.validate(PhysicsSnapshot(0, 0))
        with self.assertRaises(ValueError):
            ObservationGate(allowed_agent_fields=("fatigue",))


class SerializationTests(unittest.TestCase):
    def test_canonical_serialization_roundtrip(self):
        clock = FixedStepClock().advance(5)
        snapshot = PhysicsSnapshot(
            clock.tick, clock.time_ns,
            (JointState("joint", (1.,), (0.5,)),),
            (BodyState("part", (1., 2., 3.), (1., 0., 0., 0.)),),
            (ContactState("part", "table", -0.0001, (1., 2., 3.), 2),),
        )
        obs = Observation(
            clock.tick, clock.time_ns,
            (AgentObservation("robot", True, False, None, 1),),
            (TaskObservation("part-a", "complete", 2),),
            (
                ObservedFeature("sample-count", 3, 4),
                ObservedFeature("ready", True, 5),
                ObservedFeature("missing", None, 4),
                ObservedFeature("velocity", 0.2, 5, "m/s"),
                ObservedFeature("name", "sensor1", 0),
            ),
        )
        belief = Belief(5, "predictor-1", (PerformanceBelief("robot", "b", 2, 1, 0),))
        candidate = ActionCandidate("b-robot", "assign", "b", "robot")
        decision = Decision(5, "allocator-1", "human", "b-robot",
                            (ActionEvaluation(candidate, 2, 3, 3),), "lowest score")
        authority = AuthoritySelection(5, "fixed-1", "human", "human", "fixed")
        latent = LatentHumanState("human", 1, 0, 0.8, True, 0.2)
        event = EventLog().emit(clock, "dispatch", "kernel", {"score": 2.2, "ok": True, "n": 3})
        for record in (clock, KeyedRNG(23), snapshot, obs, belief, candidate, decision,
                       authority, latent, event):
            with self.subTest(kind=type(record)):
                payload = to_json(record)
                decoded = from_json(payload, type(record))
                self.assertEqual(record, decoded)
                self.assertEqual(payload, to_json(decoded))

    def test_rejects_unknown_schema_malformed_and_nonfinite(self):
        valid = json.loads(to_json(Observation(0, 0)))
        for name, value in (("version", 2), ("version", True), ("schema", "evil.import"),
                            ("data", {"tick": 1})):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                from_json(json.dumps({**valid, name: value}))
        with self.assertRaises(ValueError):
            from_json(to_json(Observation(0, 0)), PhysicsSnapshot)
        with self.assertRaises(ValueError):
            from_json('{"schema":"clock","schema":"observation","version":1,"data":{}}')
        with self.assertRaises(ValueError):
            from_json('{"schema":"clock","version":1,"data":{"dt_ns":NaN,"tick":0}}')
        with self.assertRaises(ValueError):
            to_json({"arbitrary": "value"})


if __name__ == "__main__":
    unittest.main()
