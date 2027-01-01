import unittest
from hrc_studio.config import ConfigError, ModelSpec
from hrc_studio.registry import ModelRegistration, ModelRegistry


class RegistryTests(unittest.TestCase):
    def test_swapping_and_observation_boundary(self):
        registry = ModelRegistry()
        def validate(p):
            if set(p) != {"weight"} or type(p["weight"]) is not int:
                raise ConfigError("integer weight required")
        registry.register(ModelRegistration("allocation", "a", "1", lambda p: p["weight"], validate, ("ready",)))
        registry.register(ModelRegistration("allocation", "b", "1", lambda p: -p["weight"], validate, ("ready",)))
        for name, outcome in [("a", 2), ("b", -2)]:
            spec = ModelSpec(name, "1", '{"weight":2}')
            self.assertEqual(registry.construct("allocation", spec, available_observations=frozenset({"ready"})), outcome)
            with self.assertRaisesRegex(ConfigError, "unavailable"):
                registry.construct("allocation", spec, available_observations=frozenset())
        self.assertEqual(len(registry.descriptions()), 2)

    def test_not_installed_or_invalid(self):
        registry = ModelRegistry()
        entry = ModelRegistration("belief", "test", "1", lambda p: p, lambda p: None)
        registry.register(entry)
        with self.assertRaises(ConfigError):
            registry.register(entry)
        with self.assertRaisesRegex(ConfigError, "not installed"):
            registry.construct("belief", ModelSpec("untrusted.import", "1", "{}"), available_observations=frozenset())
        with self.assertRaisesRegex(ConfigError, "not installed"):
            registry.construct("belief", ModelSpec("test", "2", "{}"), available_observations=frozenset())
