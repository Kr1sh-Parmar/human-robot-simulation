import json
import unittest
from pathlib import Path
from hrc_studio.config import load_config, ConfigError, parse_config
from hrc_studio.session import PhysicsSession

FIXTURE = Path(__file__).resolve().parents[1] / "configs" / "foundation.json"


class PhysicsSessionTests(unittest.TestCase):
    def test_real_steps_contact_and_reset(self):
        config = load_config(FIXTURE)
        session = PhysicsSession(config)
        initial = session.record()
        mid = session.advance(100)
        self.assertEqual(mid["tick"], 100)
        self.assertAlmostEqual(mid["physics_time_s"], mid["time_s"], places=12)
        self.assertNotEqual(mid["qpos"], initial["qpos"])
        end = session.advance(1000)
        self.assertGreater(end["contacts"], 0)
        self.assertEqual(session.reset(), initial)
        self.assertEqual(session.advance(100), mid)

    def test_batched_and_single_step_parity(self):
        config = load_config(FIXTURE)
        first = PhysicsSession(config)
        second = PhysicsSession(config)
        first.advance(25)
        for _ in range(25):
            second.advance()
        self.assertEqual(first.record(), second.record())

    def test_refuse_unimplemented_models(self):
        raw = load_config(FIXTURE).to_dict()
        raw["models"]["allocation"] = {"id":"greedy","version":"1","parameters":{}}
        with self.assertRaisesRegex(ConfigError, "not|no behavioural"):
            PhysicsSession(parse_config(raw))
