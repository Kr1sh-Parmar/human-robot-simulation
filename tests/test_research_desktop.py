from pathlib import Path
import os, time
import pytest
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6.QtWidgets import QApplication
from hrc_studio.config import load_config
from hrc_studio.session import create_session
from hrc_studio.ui.window import StudioWindow
from hrc_studio.ui.editor import ProjectEditor
from hrc_studio.ui.experiments import ExperimentDialog
from hrc_studio.experiments.matched import read, atomic_write
ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def app():return QApplication.instance() or QApplication([])

def test_editor_applies_actual_model_and_preserves_invalid_draft(app):
    w=StudioWindow(create_session(load_config(ROOT/'configs/assembly_collaboration_flexible.json')))
    try:
        w.single_step();old=w.session;editor=ProjectEditor(w);editor.scenario.setPlainText('{invalid')
        assert not editor.apply() and w.session is old and w.session.tick==1
        editor.set_draft(old.config);editor.seed.setText('43');editor.allocation.setCurrentIndex(editor.allocation.findData('robot_first'))
        assert editor.set_allocation();assert editor.apply();assert w.session is not old and w.session.tick==0
        assert w.session.config.seed==43 and w.session.policy.policy_id=='robot_first' and w.project_path is None
    finally:w.close()

def test_qprocess_real_matched_queue_and_verified_results(app,tmp_path):
    d=ExperimentDialog();raw=read(ROOT/'configs/matched_flexible_pilot.json');raw['base']['physics']['max_steps']=302
    design_path=tmp_path/'design.json';atomic_write(design_path,raw)
    run=tmp_path/'run';d.design_path.setText(str(design_path));d.output_path.setText(str(run));d.workers.setValue(2)
    assert d.start()
    end=time.monotonic()+60
    while d._running() and time.monotonic()<end:app.processEvents();time.sleep(.05)
    app.processEvents()
    if d._running():d.pause();d.process.waitForFinished(15000)
    assert not d._running() and d.inspect(),d.log.toPlainText()
    assert d.table.rowCount()==2 and read(run/'summary.json')['complete']
    assert all(d.table.item(i,1).text()=='executed' for i in range(2));d.close()
def test_interactive_stop_uses_native_latch_and_public_trace(app,tmp_path):
    cfg=load_config(ROOT/'configs/assembly_collaboration_guarded.json')
    w=StudioWindow(create_session(cfg))
    try:
        assert not w.inject_manual_interruption(10)
        assert w.advance_steps(301)
        assert w.session.active
        assert w.inject_manual_interruption(100)
        assert w.advance_steps(1)
        assert not w.session.safety.permit_motion
        assert w.advance_steps(250)
        assert w.session.safety.permit_motion
        assert not w.inject_manual_interruption(100)
        dest=tmp_path/'interactive.json'
        assert w.save_research_trace(dest)
        trace=read(dest)
        assert trace['recording_kind']=='interactive_unmatched'
        assert 'private_worker_trace' not in trace and 'private_scenario_trace' not in trace
        manual=[e for e in trace['scenario_events'] if e['kind'].startswith('manual_')]
        assert [(e['kind'],e['tick']) for e in manual]==[
            ('manual_interruption_requested',301),('manual_interruption_started',301),
            ('manual_interruption_request_cleared',401)]
        assert not w.save_research_trace(dest)
        assert w.reset() and w.advance_steps(301)
        assert w.session.manual_interruption_available
    finally:w.close()
