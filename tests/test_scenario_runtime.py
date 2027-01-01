from types import SimpleNamespace
import pytest
from hrc_studio.task.scenarios import GraspFaultSpec, ScenarioRuntime, parse_absences

def test_absence_is_deferred_without_removing_active_human():
    r = ScenarioRuntime(absences=parse_absences([[5, 10]], 20), fault=None, seed=42)
    assert not r.update_attendance(5, human_busy=True) and r.present
    assert not r.update_attendance(6, human_busy=True)
    assert r.update_attendance(7, human_busy=False) and not r.present
    assert r.waiting_for_return(9)
    assert r.update_attendance(10, human_busy=False) and r.present
    assert [e['kind'] for e in r.events] == ['absence_deferred_for_active_work','human_unavailable','human_available']

@pytest.mark.parametrize('windows', [[[0, 5], [4, 10]], [[0, 21]], [[5, 5]], [[True, 2]]])
def test_invalid_absence_rejected(windows):
    with pytest.raises(ValueError):
        parse_absences(windows, 20)

def test_fault_draw_keyed_and_reproducible():
    f = GraspFaultSpec.parse({'tasks':['A2'], 'attempts':[1], 'probability':0.5})
    a = SimpleNamespace(task_id='A2', number=1, executor_id='robot', id='A2:1')
    b = SimpleNamespace(task_id='A2', number=2, executor_id='robot', id='A2:2')
    r, s = (ScenarioRuntime(absences=(), fault=f, seed=42) for _ in range(2))
    r.assign_robot(a)
    s.assign_robot(b)
    s.assign_robot(a)
    assert r.private_draws == s.private_draws
    r.assign_robot(b)
    assert r._fault_attempt is None

@pytest.mark.parametrize('spec', [
    {'tasks':['A1'], 'attempts':[1], 'probability':1},
    {'tasks':['A2'], 'attempts':[1], 'probability':1.1},
    {'tasks':['A2'], 'attempts':[True], 'probability':0},
])
def test_invalid_fault_rejected(spec):
    with pytest.raises(ValueError):
        GraspFaultSpec.parse(spec)
