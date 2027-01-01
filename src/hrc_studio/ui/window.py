"""Native Qt studio shell for the shared fixed-step physical session."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import platform
import sys
from time import perf_counter

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QComboBox, QInputDialog,
    QMainWindow, QPushButton, QPlainTextEdit, QSplitter, QSizePolicy,
    QVBoxLayout, QWidget,
)

from ..config import load_config, save_config
from ..session import StudioSession, create_session
from .viewport import PhysicsViewport

LOGGER = logging.getLogger(__name__)

_STYLE = """
QMainWindow, QWidget { background: #151c23; color: #e5ebf0; font-size: 12pt; }
QMenuBar, QMenu { background: #202b35; color: #e5ebf0; }
QMenu::item:selected, QMenuBar::item:selected { background: #334a59; }
QLabel#physicsViewport { background: #11171d; color: #9fb5c5; padding: 4px; }
QFrame#controlPanel, QWidget#inspector { background: #202b35; }
QLabel#sceneTitle { color: #f3f6f8; font-size: 17pt; font-weight: 600; }
QLabel#clock { color: #a9e4d8; font-size: 14pt; font-weight: 600; }
QLabel#statusLabel { color: #afc1cc; }
QLabel#collaborationSummary { color: #c6eadf; background: #152b2d; padding: 8px; border: 1px solid #426961; border-radius: 4px; }
QPushButton { border: 1px solid #476075; background: #2b3d4b; padding: 7px 10px; border-radius: 4px; }
QPushButton:hover { background: #3b5362; }
QPushButton:disabled { color: #697d8b; border-color: #303e49; }
QPushButton#runButton { background: #276257; border-color: #3b9681; }
QPushButton#runButton:disabled { background: #273b39; border-color: #334843; }
QPushButton:focus, QPlainTextEdit:focus { border: 2px solid #77b7f2; }
QPlainTextEdit { background: #131b22; border: 1px solid #374957; color: #d5e2eb;
                 font-family: 'Consolas', monospace; font-size: 10pt; }
QSplitter::handle { background: #384954; width: 5px; }
QStatusBar { color: #b7cbd7; background: #202b35; }
"""


class StudioWindow(QMainWindow):
    """One desktop view. All physics state changes go through the selected StudioSession."""

    FRAME_MS = 30
    # Bound work per UI callback. Very small timesteps can make the displayed
    # simulation slower than wall time, without changing per-tick physics.
    MAX_STEPS_PER_FRAME = 250

    def __init__(self, session: StudioSession, project_path: str | Path | None = None):
        super().__init__()
        self.session = session
        self.project_path = Path(project_path) if project_path is not None else None
        self._budget_ns = 0
        self._live_step_cap = 16
        self._live_wall_start = 0.0
        self._live_tick_start = 0
        self.last_error = ""
        self._last_record = {}
        self._disposed = False
        self.setObjectName("studioWindow")
        self.setMinimumSize(900, 560)
        self.resize(1260, 790)
        self.setStyleSheet(_STYLE)

        self.timer = QTimer(self)
        self.timer.setInterval(self.FRAME_MS)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._frame)

        self._build()
        self._load_view()

    @property
    def running(self) -> bool:
        return self.timer.isActive()

    @property
    def last_record(self) -> dict:
        """Latest actual session record shown in the state inspector."""
        return self._last_record

    def _build(self) -> None:
        file_menu = self.menuBar().addMenu("&Project")
        self._add_action(file_menu, "&Open project...", self.choose_open, QKeySequence.StandardKey.Open)
        self._add_action(file_menu, "Project &settings...", self.edit_project)
        self._add_action(file_menu, "&Save project", self.save_current, QKeySequence.StandardKey.Save)
        self._add_action(file_menu, "Save project &as...", self.choose_save_as, QKeySequence.StandardKey.SaveAs)
        file_menu.addSeparator()
        self._add_action(file_menu, "E&xit", self.close, QKeySequence.StandardKey.Quit)

        sim_menu = self.menuBar().addMenu("&Simulation")
        self._add_action(sim_menu, "&Start / pause", self.toggle_running, "Space")
        self._add_action(sim_menu, "Single &step", self.single_step, "F6")
        self._add_action(sim_menu, "&Reset", self.reset, "Ctrl+R")
        research_menu = self.menuBar().addMenu("&Research")
        self._add_action(research_menu, "Matched experiments...", self.open_experiments)
        self._add_action(research_menu, "Recorded experiment replay...", self.open_replay)
        self._add_action(research_menu, "Inject bounded interruption...", self.choose_manual_interruption)
        self._add_action(research_menu, "Save research trace...", self.choose_research_trace)
        view_menu = self.menuBar().addMenu("&View")
        self._add_action(view_menu, "Reset camera", self._reset_camera)
        self._add_action(view_menu, "Retry graphics", self._retry_graphics)

        root = QWidget(self)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        title_row = QHBoxLayout()
        self.scene_title = QLabel()
        self.scene_title.setObjectName("sceneTitle")
        self.scene_title.setTextFormat(Qt.TextFormat.PlainText)
        self.scene_title.setAccessibleName("Project name")
        self.scene_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        title_row.addWidget(self.scene_title, 1)
        self.clock_label = QLabel()
        self.clock_label.setObjectName("clock")
        self.clock_label.setMinimumWidth(300)
        self.clock_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        title_row.addWidget(self.clock_label)
        layout.addLayout(title_row)

        controls = QFrame()
        controls.setObjectName("controlPanel")
        row = QHBoxLayout(controls)
        row.setContentsMargins(8, 6, 8, 6)
        self.start_button = self._button("Start", self.start, "runButton")
        self.pause_button = self._button("Pause", self.pause, "pauseButton")
        self.step_button = self._button("Step once", self.single_step, "stepButton")
        self.reset_button = self._button("Reset", self.reset, "resetButton")
        for button in (self.start_button, self.pause_button, self.step_button, self.reset_button):
            row.addWidget(button)
        self.speed_control=QComboBox()
        self.speed_control.setAccessibleName("Playback speed")
        for speed in (.25,.5,1.,2.,4.): self.speed_control.addItem(f"{speed:g}x",speed)
        self.speed_control.setCurrentIndex(2)
        row.addWidget(QLabel("Speed"));row.addWidget(self.speed_control)
        row.addStretch()
        row.addWidget(self._button("Reset camera", self._reset_camera))
        row.addWidget(self._button("Retry graphics", self._retry_graphics))
        layout.addWidget(controls)

        split = QSplitter(Qt.Orientation.Horizontal)
        self.viewport = PhysicsViewport(split)
        self.viewport.setAccessibleName("3D physical workcell")
        self.viewport.cameraChanged.connect(self._camera_changed)
        self.viewport.renderingFailed.connect(self._report_graphics_error)
        split.addWidget(self.viewport)

        inspector = QWidget()
        inspector.setObjectName("inspector")
        right = QVBoxLayout(inspector)
        right.setContentsMargins(12, 8, 12, 8)
        self.project_label = QLabel()
        self.project_label.setWordWrap(True)
        self.project_label.setTextFormat(Qt.TextFormat.PlainText)
        right.addWidget(self.project_label)
        self.collaboration_summary = QLabel()
        self.collaboration_summary.setObjectName("collaborationSummary")
        self.collaboration_summary.setAccessibleName("Collaboration and decision summary")
        self.collaboration_summary.setWordWrap(True)
        self.collaboration_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.collaboration_summary.hide()
        right.addWidget(self.collaboration_summary)
        right.addWidget(QLabel("Physical state"))
        self.state = QPlainTextEdit(readOnly=True)
        self.state.setObjectName("stateInspector")
        self.state.setAccessibleName("Physical state record")
        self.state.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        right.addWidget(self.state, 4)
        right.addWidget(QLabel("Diagnostics"))
        self.diagnostics = QPlainTextEdit(readOnly=True)
        self.diagnostics.setObjectName("diagnosticsPanel")
        self.diagnostics.setAccessibleName("Runtime diagnostics")
        self.diagnostics.setMaximumBlockCount(200)
        right.addWidget(self.diagnostics, 2)
        split.addWidget(inspector)
        split.setSizes([860, 380])
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        layout.addWidget(split, 1)

        status = QLabel("Drag to orbit • Right-drag to pan • Scroll to zoom")
        status.setObjectName("statusLabel")
        layout.addWidget(status)
        self.setCentralWidget(root)
        self.statusBar().showMessage("Ready")

    def _add_action(self, menu, name, slot, shortcut=None) -> None:
        action = QAction(name, self)
        if shortcut is not None:
            action.setShortcut(QKeySequence(shortcut))
        action.triggered.connect(slot)
        menu.addAction(action)

    @staticmethod
    def _button(label, slot, name=None):
        button = QPushButton(label)
        if name:
            button.setObjectName(name)
        button.clicked.connect(slot)
        return button

    def _load_view(self) -> None:
        cfg = self.session.config
        self.scene_title.setText(cfg.name)
        self.scene_title.setToolTip(cfg.name)
        self.setWindowTitle(f"{cfg.name} · HRC Lab Studio")
        path = str(self.project_path) if self.project_path else "Unsaved configuration"
        self.project_label.setText(
            f"Scene: {cfg.scene_id}\nBackend: {cfg.backend}\nSeed: {cfg.seed}\n{path}"
        )
        self.last_error = ""
        self.diagnostics.clear()
        self._diagnostic(f"Python {platform.python_version()} • fixed dt = {cfg.timestep_ns / 1e6:g} ms")
        self._diagnostic(f"Config SHA-256: {cfg.fingerprint}")
        self._diagnostic("Simulation is paused. The 3D frame and inspected state come from the same session.")
        self.viewport.load_session(self.session)
        self._refresh()

    def _diagnostic(self, message: str) -> None:
        self.diagnostics.appendPlainText(message)

    def _report_graphics_error(self, message: str) -> None:
        self._diagnostic(f"Graphics: {message}")
        self.statusBar().showMessage("Graphics unavailable. Session controls remain active.")

    def _error(self, operation: str, exc: Exception) -> None:
        self.pause()
        self.last_error = f"{operation}: {exc}"
        self._diagnostic(self.last_error)
        self.statusBar().showMessage(self.last_error)
        LOGGER.error("%s", self.last_error)

    def _camera_changed(self) -> None:
        self.viewport.render_frame()

    def _reset_camera(self) -> None:
        self.viewport.reset_camera()

    def _retry_graphics(self) -> None:
        self.viewport.retry_rendering()
        if self.viewport.ready:
            self._diagnostic("Graphics initialized.")
            self.statusBar().showMessage("Graphics ready")

    def _refresh(self, render: bool = True, record=None) -> None:
        self._last_record = self.session.record() if record is None else record
        cfg = self.session.config
        self.clock_label.setText(f"{self.session.time_s:.3f} s   /   tick {self.session.tick:,}")
        self.state.setPlainText(json.dumps(self._last_record, indent=2, ensure_ascii=False, allow_nan=False))
        self._refresh_collaboration_summary()
        if render:
            self.viewport.render_frame()
        finished = self.session.finished
        self.start_button.setEnabled(not self.running and not finished)
        self.pause_button.setEnabled(self.running)
        self.step_button.setEnabled(not self.running and not finished)

    def _refresh_collaboration_summary(self) -> None:
        """Highlight actual orchestration state without changing the record."""
        collaboration = self._last_record.get("collaboration")
        if not isinstance(collaboration, dict):
            self.collaboration_summary.hide()
            return
        lines = [f"Collaboration: {collaboration.get('status', 'unknown')}"]
        if collaboration.get("reason"):
            lines.append(str(collaboration["reason"]))
        tasks = collaboration.get("tasks")
        if isinstance(tasks, dict):
            completed = sum(
                (value.get("state", value.get("status")) if isinstance(value, dict) else value)
                in ("completed", "succeeded")
                for value in tasks.values()
            )
            lines.append(f"Tasks completed: {completed}/{len(tasks)}")
        active = collaboration.get("active")
        if isinstance(active, dict):
            running = []
            for executor, detail in active.items():
                if isinstance(detail, dict):
                    task = detail.get("task_id", detail.get("task", ""))
                    stage = detail.get("stage", detail.get("state", ""))
                    text = " / ".join(str(value) for value in (task, stage) if value)
                else:
                    text = str(detail)
                if text:
                    running.append(f"{executor}: {text}")
            lines.append("Active: " + ("; ".join(running) if running else "none"))
        decision = collaboration.get("latest_decision")
        if isinstance(decision, dict):
            # Some policies expose a combined arbitration+decision record.
            selected = decision.get("decision", decision)
            if isinstance(selected, dict):
                leader = selected.get("leader", selected.get("leader_id"))
                executor = selected.get("executor", selected.get("executor_id"))
                action = selected.get("selected_action_id")
                if action and not executor:
                    for evaluation in selected.get("evaluations", ()):
                        candidate = evaluation.get("candidate", {})
                        if candidate.get("action_id") == action:
                            executor = candidate.get("executor_id")
                            break
                details = [f"Leader {leader}" if leader else "",
                           f"Executor {executor}" if executor else "",
                           f"Action {action}" if action else ""]
                details = [item for item in details if item]
                if details:
                    lines.append("Decision: " + " / ".join(details))
        if isinstance(collaboration.get("overlap_s"), (float, int)):
            lines.append(f"Concurrent motion: {collaboration['overlap_s']:.2f} s")
        if collaboration.get("workspace_guarded"):
            lines.append("Workspace: exclusive guarded access" + (" (robot parking)" if collaboration.get("parking_active") else ""))
            clearance = collaboration.get("minimum_clearance_m")
            if isinstance(clearance, (float, int)):
                display = "≥250" if clearance >= .25 else f"{clearance*1000:.1f}"
                lines.append(f"Minimum monitored separation: {display} mm")
        intrusion = collaboration.get("intrusion")
        if isinstance(intrusion, dict):
            lines.append(f"Obstacle: {intrusion.get('stage', 'unknown')}")
            clearance = collaboration.get("minimum_obstacle_clearance_m")
            if isinstance(clearance, (float, int)):
                display = "≥250" if clearance >= .25 else f"{clearance*1000:.1f}"
                lines.append(f"Minimum obstacle separation: {display} mm")
        safety = collaboration.get("safety")
        if isinstance(safety, dict) and "stopped" in safety:
            lines.append("Protective stop: " + ("active" if safety["stopped"] else "clear"))
            if collaboration.get("workspace_guarded") and "speed_limit_factor" in safety:
                lines.append(f"Motion reference limit: {safety['speed_limit_factor']:.0%}")
            if safety["stopped"] and safety.get("reason"):
                lines.append(str(safety["reason"]))
        self.collaboration_summary.setText("\n".join(lines))
        self.collaboration_summary.show()

    def start(self) -> None:
        if self.session.finished or self.running:
            return
        self._budget_ns = 0
        self._live_step_cap = 16
        self._live_wall_start = perf_counter()
        self._live_tick_start = self.session.tick
        self.last_error = ""
        self.timer.start()
        self.statusBar().showMessage("Running")
        self._refresh(render=False)

    def pause(self) -> None:
        self.timer.stop()
        self._budget_ns = 0
        self.statusBar().showMessage("Paused")
        self._refresh(render=False)

    def toggle_running(self) -> None:
        if self.running:
            self.pause()
        else:
            self.start()

    def _frame(self) -> None:
        if not self.running:
            return
        ns = self.session.config.timestep_ns
        self._budget_ns += int(self.FRAME_MS * 1_000_000 * self.speed_control.currentData())
        steps = min(self._budget_ns // ns, self.MAX_STEPS_PER_FRAME, self._live_step_cap)
        # Drop surplus wall-time budget beyond the per-frame cap. The session
        # advances by exactly the requested physics ticks.
        self._budget_ns %= ns
        if steps:
            frame_started = perf_counter()
            self.advance_steps(int(steps))
            elapsed = perf_counter() - frame_started
            # Adapt physics work per displayed frame, never change physical dt
            # nor skip physical ticks. Slow machines run below requested sim speed.
            if elapsed > .025:
                self._live_step_cap = max(1, min(self._live_step_cap-1, int(steps*.023/elapsed)))
            elif elapsed < .019:
                self._live_step_cap = min(self.MAX_STEPS_PER_FRAME, self._live_step_cap+1)
            wall = perf_counter() - self._live_wall_start
            if self.running and wall > 1:
                actual = (self.session.tick-self._live_tick_start)*ns/1e9/wall
                self.statusBar().showMessage(f"Running — actual {actual:.2f}x simulated/wall time; requested {self.speed_control.currentData():g}x")

    def advance_steps(self, steps: int = 1) -> bool:
        try:
            record = self.session.advance(steps)
            if self.session.finished:
                self.pause()
                reason = getattr(self.session, "completion_reason", None)
                if not reason:
                    reason = record.get("manipulation", {}).get("reason")
                self.statusBar().showMessage(str(reason or "Simulation ended. Reset to run again."))
            self._refresh(record=record)
            return True
        except Exception as exc:
            self._error("Advance failed", exc)
            return False

    def single_step(self) -> None:
        self.pause()
        self.advance_steps()

    def reset(self) -> bool:
        self.pause()
        try:
            self.session.reset()
            self.last_error = ""
            self._refresh()
            self.statusBar().showMessage("Session reset")
            return True
        except Exception as exc:
            self._error("Reset failed", exc)
            return False

    def edit_project(self):
        self.pause()
        from .editor import ProjectEditor
        ProjectEditor(self).exec()

    def choose_manual_interruption(self):
        self.pause()
        if not getattr(self.session, "manual_interruption_available", False):
            self.statusBar().showMessage("Manual stop requires a running-capable guarded sequential scenario after tick 300; one per reset.")
            return
        duration, ok = QInputDialog.getInt(self, "Bounded research interruption",
                                           "Duration in physics ticks (2 ms per tick in standard workcell):",
                                           100, 1, 5000)
        if ok:
            self.inject_manual_interruption(duration)

    def inject_manual_interruption(self, ticks):
        self.pause()
        try:
            self.session.request_manual_interruption(ticks)
        except (AttributeError, ValueError) as exc:
            self._error("Interruption refused", exc)
            return False
        self._refresh(render=False)
        self.statusBar().showMessage("Interruption queued at current tick; resume or step to apply.")
        return True

    def choose_research_trace(self):
        self.pause()
        if not hasattr(self.session, "research_record"):
            self.statusBar().showMessage("Research traces require a collaboration session.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save public research trace", "", "JSON trace (*.json)")
        if path:
            self.save_research_trace(path)

    def save_research_trace(self, path):
        # Live interventions are explicitly recorded, not a matched experiment.
        from ..experiments.matched import atomic_write, provenance
        try:
            destination = Path(path)
            if destination.exists():
                raise FileExistsError("Choose a new trace filename; existing evidence is never overwritten.")
            report = self.session.research_record()
            report.pop("private_worker_trace", None)
            report.pop("private_scenario_trace", None)
            report["recording_kind"] = "interactive_unmatched"
            report["provenance_at_export"] = provenance()
            atomic_write(destination, report)
        except Exception as exc:
            self._error("Trace export failed", exc)
            return False
        self.statusBar().showMessage("Public interactive trace saved")
        return True

    def open_replay(self):
        self.pause()
        from .replay import ReplayDialog
        ReplayDialog(parent=self).exec()

    def open_experiments(self):
        self.pause()
        from .experiments import ExperimentDialog
        ExperimentDialog(self).exec()

    def apply_project_configuration(self, config):
        # Construct before replacing the live session; draft remains unsaved.
        self.pause()
        try:
            replacement=create_session(config)
        except Exception as exc:
            self._error("Apply settings failed",exc);return False
        self.viewport.release();self.session=replacement;self.project_path=None
        self._load_view();self.statusBar().showMessage("Settings applied to new unsaved session");return True

    def choose_open(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open project", "", "Studio project (*.json);;All files (*)")
        if path:
            self.open_project(path)

    def open_project(self, path: str | Path) -> bool:
        self.pause()
        # Validate and construct the new physical session before replacing
        # the existing one. Invalid files therefore leave it inspectable.
        try:
            cfg = load_config(path)
            replacement = create_session(cfg)
        except Exception as exc:
            self._error("Open project failed", exc)
            return False
        self.viewport.release()
        self.session = replacement
        self.project_path = Path(path)
        self._load_view()
        self.statusBar().showMessage("Project opened")
        return True

    def save_current(self) -> None:
        if self.project_path is None:
            self.choose_save_as()
        else:
            self.save_project(self.project_path)

    def choose_save_as(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save project", str(self.project_path or "project.json"), "Studio project (*.json)"
        )
        if path:
            self.save_project(path)

    def save_project(self, path: str | Path) -> bool:
        try:
            save_config(self.session.config, path)
            self.project_path = Path(path)
            cfg = self.session.config
            self.project_label.setText(f"Scene: {cfg.scene_id}\nBackend: {cfg.backend}\nSeed: {cfg.seed}\n{self.project_path}")
            self.statusBar().showMessage(f"Configuration saved: {self.project_path.name}")
            return True
        except Exception as exc:
            self._error("Save project failed", exc)
            return False

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.viewport.release()
        self._disposed = True
        super().closeEvent(event)


def run_application(config_path: str | Path) -> int:
    try:
        session = create_session(load_config(config_path))
        app = QApplication.instance() or QApplication(sys.argv[:1])
        app.setApplicationName("HRC Lab Studio")
        window = StudioWindow(session, config_path)
        window.show()
        return int(app.exec())
    except Exception as exc:
        print(f"Studio launch failed: {exc}", file=sys.stderr)
        LOGGER.debug("Studio launch error", exc_info=True)
        return 2




