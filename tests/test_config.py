import copy
import json
import tempfile
import unittest
from pathlib import Path
from hrc_studio.config import ConfigError, load_config, parse_config, save_config
from hrc_studio.cli import main

FIXTURE = Path(__file__).resolve().parents[1] / "configs" / "foundation.json"


class ProjectConfigTests(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads(FIXTURE.read_text(encoding="utf-8-sig"))

    def test_roundtrip_fingerprint(self):
        first = parse_config(self.raw)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "project.json"
            save_config(first, path)
            self.assertEqual(first, load_config(path))
            self.assertEqual(first.fingerprint, load_config(path).fingerprint)

    def test_parameters_are_copied(self):
        self.raw["models"]["belief"] = {"id": "bayesian", "version": "1", "parameters": {"sigma": [0.1, 0.2]}}
        config = parse_config(self.raw)
        spec = dict(config.models)["belief"]
        old = config.fingerprint
        spec.parameters["sigma"].append(9)
        self.raw["models"]["belief"]["parameters"]["sigma"].append(8)
        self.assertEqual(spec.parameters["sigma"], [0.1, 0.2])
        self.assertEqual(old, config.fingerprint)

    def test_reject_invalid_configurations(self):
        for value in (True, -1, "1", 2**64):
            altered = copy.deepcopy(self.raw)
            altered["seed"] = value
            with self.subTest(seed=value), self.assertRaises(ConfigError):
                parse_config(altered)
        for version in (True, 0, 2, "1"):
            altered = copy.deepcopy(self.raw)
            altered["schema_version"] = version
            with self.subTest(version=version), self.assertRaises(ConfigError):
                parse_config(altered)
        for value in (float("nan"), float("inf"), {"x": object()}):
            altered = copy.deepcopy(self.raw)
            altered["scene"]["parameters"]["x"] = value
            with self.subTest(value=value), self.assertRaises(ConfigError):
                parse_config(altered)
        altered = copy.deepcopy(self.raw)
        altered["physics"]["timestep_ns"] = False
        with self.assertRaises(ConfigError):
            parse_config(altered)
        altered = copy.deepcopy(self.raw)
        altered["unknown"] = 1
        with self.assertRaises(ConfigError):
            parse_config(altered)

    def test_duplicate_json_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.json"
            path.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "duplicate"):
                load_config(path)

    def test_config_does_not_import_model(self):
        self.raw["models"]["allocation"] = {"id": "thirdparty.uninstalled", "version": "9", "parameters": {}}
        self.assertEqual(dict(parse_config(self.raw).models)["allocation"].id, "thirdparty.uninstalled")
        self.raw["models"]["allocation"]["id"] = "__import__('os')"
        with self.assertRaises(ConfigError):
            parse_config(self.raw)

    def test_fingerprints_change_on_model_version(self):
        self.raw["models"]["authority"] = {"id": "fixed", "version": "1", "parameters": {}}
        previous = parse_config(self.raw)
        self.raw["models"]["authority"]["version"] = "2"
        self.assertNotEqual(previous.fingerprint, parse_config(self.raw).fingerprint)

    def test_cli(self):
        self.assertEqual(main(["validate", str(FIXTURE)]), 0)
        self.assertEqual(main(["validate", str(FIXTURE.with_name("missing.json"))]), 2)


if __name__ == "__main__":
    unittest.main()
