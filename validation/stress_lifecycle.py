"""Accelerated lifecycle stress, not a substitute for an eight-hour soak."""
from __future__ import annotations
import argparse, ctypes, gc, hashlib, json, math, os, platform, time
from ctypes import wintypes
from pathlib import Path
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QCoreApplication, QEvent
from hrc_studio.config import load_config
from hrc_studio.session import create_session
from hrc_studio.ui.window import StudioWindow
from hrc_studio.experiments.matched import provenance

ROOT=Path(__file__).resolve().parents[1]
PRESETS=('assembly_collaboration_guarded.json','assembly_collaboration_scenario_combined.json','assembly_collaboration_ppo.json')
class MemoryCounters(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage')]

def memory():
    if os.name!='nt':return None
    kernel=ctypes.WinDLL('kernel32',use_last_error=True);ps=ctypes.WinDLL('psapi',use_last_error=True)
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    ps.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(MemoryCounters),wintypes.DWORD];ps.GetProcessMemoryInfo.restype=wintypes.BOOL
    counters=MemoryCounters();counters.cb=ctypes.sizeof(counters)
    if not ps.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb):raise ctypes.WinError(ctypes.get_last_error())
    return {'working_set_bytes':counters.WorkingSetSize,'private_bytes':counters.PrivateUsage,'peak_working_set_bytes':counters.PeakWorkingSetSize}

def check(session, expected_tick):
    record=session.record(); d=session.backend.data
    assert record['tick']==expected_tick and not session.finished
    assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all() and np.isfinite(d.ctrl).all()
    assert math.isfinite(record['time_s'])
    json.dumps(record,allow_nan=False)
    return record['state_sha256']

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--cycles',type=int,default=12);p.add_argument('--ticks',type=int,default=2000);a=p.parse_args()
    if a.output.exists() or a.cycles<3 or not 500<=a.ticks<=10000:p.error('new output, >=3 cycles and 500-10000 ticks required')
    before=provenance();start=time.perf_counter();cpu=time.process_time();rows=[];error=None
    app=QApplication.instance() or QApplication([]);w=None;reference={};initial={}
    try:
        for i in range(a.cycles):
            name=PRESETS[i%len(PRESETS)];path=ROOT/'configs'/name;cfg=load_config(path)
            headless=create_session(cfg);h0=check(headless,0);headless.advance(a.ticks);h1=check(headless,a.ticks)
            assert name not in reference or reference[name]==h1
            reference[name]=h1;initial[name]=h0
            headless.reset();assert check(headless,0)==h0
            del headless
            if w is None:
                w=StudioWindow(create_session(cfg),path);w.show();app.processEvents()
            else:assert w.open_project(path),w.last_error
            assert check(w.session,0)==h0
            frames=0
            for begin in range(0,a.ticks,200):
                w.session.advance(min(200,a.ticks-begin));w._refresh();app.processEvents();frames+=1
                assert w.viewport.ready and not w.viewport.error and not w.last_error
            assert check(w.session,a.ticks)==h1
            assert w.reset() and check(w.session,0)==h0
            if i%3==2:
                w.close();w.deleteLater();QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete);app.processEvents();w=None
            gc.collect()
            rows.append({'cycle':i+1,'preset':name,'native_ticks_total':2*a.ticks,'render_refreshes':frames,'headless_desktop_state_sha256':h1,'reset_sha256':h0,'memory':memory(),'wall_s':time.perf_counter()-start,'cpu_s':time.process_time()-cpu})
            print('cycle',i+1,name,'ticks',2*a.ticks,'wall',round(rows[-1]['wall_s'],2),flush=True)
    except Exception as exc:error=f'{type(exc).__name__}: {exc}'
    finally:
        if w is not None:w.close();w.deleteLater();QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete);app.processEvents();w=None
    elapsed=time.perf_counter()-start;unchanged=before==provenance()
    result={'scope':'Accelerated headless/rendered native state parity and reset/reopen/close cycles. Actual render refresh but not timed Qt live workload, not full assembly nor long-duration stability. Memory readings are diagnostic only, no leak guarantee.','planned_cycles':a.cycles,'completed_cycles':len(rows),'ticks_per_mode_per_cycle':a.ticks,'total_native_ticks':sum(x['native_ticks_total'] for x in rows),'wall_s':elapsed,'cpu_s':time.process_time()-cpu,'qt_platform':app.platformName(),'runtime':{k:v for k,v in before.items() if k!='files'},'source_unchanged':unchanged,'error':error,'rows':rows,'pass':len(rows)==a.cycles and error is None and unchanged}
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
    return 0 if result['pass'] else 1

if __name__=='__main__':raise SystemExit(main())

