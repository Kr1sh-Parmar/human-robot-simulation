"""Validated native project/configuration editor; creates no opaque model state."""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QPlainTextEdit, QPushButton, QTabWidget,
                               QVBoxLayout, QWidget)

from ..config import ConfigError, _no_duplicates, load_config, parse_config

ROOT = Path(__file__).resolve().parents[3]


def _text(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)


def _object_field(edit, label):
    try:
        value = json.loads(edit.toPlainText(), object_pairs_hook=_no_duplicates)
    except (ValueError, json.JSONDecodeError) as exc:
        raise ConfigError(f"{label}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConfigError(f"{label} must be a JSON object")
    return value


class ProjectEditor(QDialog):
    """Edit a draft, leaving the live session untouched until successful apply."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setObjectName("projectEditor")
        self.setWindowTitle("Project settings")
        self.setMinimumSize(640, 510)
        self.resize(780, 640)
        self._raw = {}
        root = QVBoxLayout(self)
        preset_row = QHBoxLayout()
        self.presets = QComboBox()
        self.presets.setAccessibleName("Scenario preset")
        self.presets.addItem("Select an installed preset…", None)
        for path in sorted((ROOT / "configs").glob("*.json")):
            try:
                cfg = load_config(path)
            except (ConfigError, OSError):
                continue  # Matched experiment designs are not project presets.
            self.presets.addItem(f"{cfg.name}  [{path.name}]", str(path))
        self.load_preset_button = QPushButton("Load into draft")
        self.load_preset_button.clicked.connect(self.load_preset)
        preset_row.addWidget(QLabel("Preset"))
        preset_row.addWidget(self.presets, 1)
        preset_row.addWidget(self.load_preset_button)
        root.addLayout(preset_row)

        form = QFormLayout()
        self.name = QLineEdit()
        self.name.setMaxLength(128)
        self.seed = QLineEdit()
        self.seed.setAccessibleName("Unsigned seed")
        self.max_steps = QLineEdit()
        self.max_steps.setAccessibleName("Maximum physics ticks")
        self.scene_label = QLabel()
        self.scene_label.setTextFormat(Qt.TextFormat.PlainText)
        form.addRow("Project name", self.name)
        form.addRow("Seed", self.seed)
        form.addRow("Step limit", self.max_steps)
        form.addRow("Scene and fixed step", self.scene_label)
        root.addLayout(form)

        tabs = QTabWidget()
        scenario_page, models_page = QWidget(), QWidget()
        scenario_layout, models_layout = QVBoxLayout(scenario_page), QVBoxLayout(models_page)
        self.scenario = QPlainTextEdit()
        self.scenario.setObjectName("scenarioParameters")
        self.scenario.setAccessibleName("Scenario parameters JSON")
        self.models = QPlainTextEdit()
        self.models.setObjectName("modelParameters")
        self.models.setAccessibleName("Versioned model specifications JSON")
        for edit in (self.scenario, self.models):
            edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        scenario_layout.addWidget(QLabel("Scene parameters (validated JSON)"))
        scenario_layout.addWidget(self.scenario)
        allocation_row = QHBoxLayout()
        self.allocation = QComboBox()
        self.allocation.addItem("Default", None)
        from ..decision.baselines import ALLOCATION_MODES
        for model_id in ("risk_sensitive", "retry_lookahead", *ALLOCATION_MODES):
            self.allocation.addItem(model_id.replace("_", " "), model_id)
        self.allocation_button = QPushButton("Set allocator")
        self.allocation_button.clicked.connect(self.set_allocation)
        allocation_row.addWidget(QLabel("Allocation")); allocation_row.addWidget(self.allocation, 1)
        allocation_row.addWidget(self.allocation_button)
        models_layout.addLayout(allocation_row)
        authority_row = QHBoxLayout()
        self.authority = QComboBox()
        for mode in ("adaptive", "shared", "fixed_human", "fixed_robot"):
            self.authority.addItem(mode.replace("_", " "), mode)
        self.authority_button = QPushButton("Set leadership")
        self.authority_button.clicked.connect(self.set_authority)
        authority_row.addWidget(QLabel("Authority")); authority_row.addWidget(self.authority, 1)
        authority_row.addWidget(self.authority_button)
        models_layout.addLayout(authority_row)
        models_layout.addWidget(QLabel("Model specifications (ID, version and parameters; JSON)"))
        models_layout.addWidget(self.models)
        tabs.addTab(scenario_page, "Scenario")
        tabs.addTab(models_page, "Models")
        root.addWidget(tabs, 1)

        self.status = QLabel("Changes are applied to a new reset session; save separately to keep the configuration.")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(self.status)
        buttons = QHBoxLayout()
        hint = QLabel("Apply resets the physical session.")
        buttons.addWidget(hint, 1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self.apply_button = QPushButton("Apply settings")
        self.apply_button.setObjectName("applyProjectSettings")
        self.apply_button.clicked.connect(self.apply)
        buttons.addWidget(cancel); buttons.addWidget(self.apply_button)
        root.addLayout(buttons)
        self.set_draft(window.session.config)

    def set_draft(self, config):
        self._raw = config.to_dict()
        self.name.setText(config.name)
        self.seed.setText(str(config.seed))
        self.max_steps.setText(str(config.max_steps))
        self.scene_label.setText(f"{config.scene_id} · {config.backend} · {config.timestep_ns/1e6:g} ms")
        self.scenario.setPlainText(_text(config.scene_parameters))
        self.models.setPlainText(_text(self._raw["models"]))
        allocation_id = self._raw["models"].get("allocation", {}).get("id")
        self.allocation.setCurrentIndex(max(0, self.allocation.findData(allocation_id)))
        mode = config.scene_parameters.get("authority_mode", "adaptive")
        self.authority.setCurrentIndex(max(0, self.authority.findData(mode)))
        collaboration = config.scene_id == "assembly_collaboration_demo"
        for control in (self.allocation, self.allocation_button, self.authority, self.authority_button):
            control.setEnabled(collaboration)

    def load_preset(self):
        path = self.presets.currentData()
        if path:
            try:
                self.set_draft(load_config(path))
                self.status.setText("Preset loaded into draft; live project unchanged.")
                return True
            except Exception as exc:
                self.status.setText(str(exc))
        return False

    def set_allocation(self):
        try:
            models = _object_field(self.models, "Models")
            model_id = self.allocation.currentData()
            if model_id is None:
                models.pop("allocation", None)
            else:
                existing = models.get("allocation", {})
                if not isinstance(existing, dict) or existing.get("id") != model_id:
                    models["allocation"] = {"id": model_id, "version": "1", "parameters": {}}
            self.models.setPlainText(_text(models))
            self.status.setText("Allocator selection updated in draft.")
            return True
        except ValueError as exc:
            self.status.setText(str(exc)); return False

    def set_authority(self):
        try:
            params = _object_field(self.scenario, "Scene parameters")
            models = _object_field(self.models, "Models")
            # The collaboration registry rejects simultaneous explicit model
            # and scene-mode authority. A deliberate shortcut clears the old
            # model spec; advanced parameters remain available via JSON.
            models.pop("authority", None)
            params["authority_mode"] = self.authority.currentData()
            self.scenario.setPlainText(_text(params))
            self.models.setPlainText(_text(models))
            self.status.setText("Leadership mode updated in draft.")
            return True
        except ValueError as exc:
            self.status.setText(str(exc)); return False

    def configuration(self):
        raw = json.loads(json.dumps(self._raw))
        raw["name"] = self.name.text()
        try:
            raw["seed"] = int(self.seed.text())
            raw["physics"]["max_steps"] = int(self.max_steps.text())
        except ValueError as exc:
            raise ConfigError("Seed and step limit require integers") from exc
        raw["scene"]["parameters"] = _object_field(self.scenario, "Scene parameters")
        raw["models"] = _object_field(self.models, "Models")
        return parse_config(raw)

    def apply(self):
        try:
            config = self.configuration()
            if not self.window.apply_project_configuration(config):
                self.status.setText(self.window.last_error)
                return False
            self.accept()
            return True
        except ValueError as exc:
            self.status.setText(str(exc))
            return False
