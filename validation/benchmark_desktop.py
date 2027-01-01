"""Measure the actual Qt timer, MuJoCo renderer and complete native guarded episode."""
from __future__ import annotations
import argparse, hashlib, json, math, platform, statistics, time
from pathlib import Path
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
import mujoco
from hrc_studio.config import load_config
from hrc_studio.session import create_session
from hrc_studio.ui.window import StudioWindow

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/assembly_collaboration_guarded.json')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sample-seconds',type=float,default=12)
    p.add_argument('--timeout',type=float,default=420)
    p.add_argument('--sample-only',action='store_true')
    a=p.parse_args()
    if a.output.exists(): p.error('choose a new output')
    app=QApplication.instance() or QApplication([])
    w=StudioWindow(create_session(load_config(a.config)),a.config)
    w.show();app.processEvents()
    camera=w.viewport.camera
    if camera is None:raise RuntimeError(w.viewport.error or 'camera initialization failed')
    camera_settings={'azimuth':camera.azimuth,'elevation':camera.elevation,'distance':camera.distance,
                     'lookat':camera.lookat.tolist()}
    model=w.session.backend.model
    resolution=[min(960,int(model.vis.global_.offwidth)),min(720,int(model.vis.global_.offheight))]
    critical=[ROOT/'src/hrc_studio/ui/window.py',ROOT/'src/hrc_studio/ui/viewport.py',ROOT/'src/hrc_studio/collaboration.py']
    hashes=lambda:{f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in critical}
    before=hashes()
    # Rendering-only baseline is distinct from actual live timed simulation.
    n=w.viewport.frame_count;t=time.perf_counter()
    for _ in range(30):
        w.viewport.render_frame();app.processEvents()
    render_elapsed=time.perf_counter()-t
    render_only=(w.viewport.frame_count-n)/render_elapsed
    print('render only fps',round(render_only,2),flush=True)
    start=time.perf_counter();initial_frames=w.viewport.frame_count;initial_tick=w.session.tick
    phase={};last_message=0
    intervals=[];previous_frame_time=start;previous_frame_count=initial_frames
    def frame_timing():
        nonlocal previous_frame_time,previous_frame_count
        if w.viewport.frame_count>previous_frame_count:
            now=time.perf_counter()
            intervals.append(now-previous_frame_time)
            previous_frame_time=now;previous_frame_count=w.viewport.frame_count
    w.timer.timeout.connect(frame_timing)
    def stats(rows):
        if not rows:return {}
        return {'frame_intervals':len(rows),'median_fps':1/statistics.median(rows),
                'p95_frame_interval_ms':1000*sorted(rows)[math.ceil(.95*len(rows))-1],
                'max_frame_interval_ms':1000*max(rows)}
    timer=QTimer();timer.setInterval(200)
    def sample():
        nonlocal last_message
        elapsed=time.perf_counter()-start
        if not phase and (elapsed>=a.sample_seconds or w.session.finished):
            frames=w.viewport.frame_count-initial_frames
            phase.update(wall_s=elapsed,frames=frames,live_fps=frames/elapsed,
                         ticks=w.session.tick-initial_tick,simulated_s=w.session.time_s,
                         speed_requested=1.0, simulated_wall_factor=w.session.time_s/elapsed, **stats(intervals))
            print('1x actual timer',phase,flush=True)
            if a.sample_only:
                w.pause();app.quit();return
            w.speed_control.setCurrentIndex(w.speed_control.findData(4.0))
        if elapsed-last_message>=20:
            last_message=elapsed;print('live progress',w.session.tick,round(elapsed,1),flush=True)
        if w.session.finished or elapsed>=a.timeout or w.last_error or not w.viewport.ready:
            w.pause();app.quit()
    timer.timeout.connect(sample);timer.start()
    w.start();app.exec();timer.stop()
    elapsed=time.perf_counter()-start
    state=w.session.record();collab=state.get('collaboration',{})
    # Separate headless throughput from display FPS, identical start/config.
    headless=create_session(w.session.config); headless_start=time.perf_counter()
    headless.advance(2000)
    headless_elapsed=time.perf_counter()-headless_start
    result={'python':platform.python_version(),'mujoco':mujoco.__version__,
            'qt_platform':app.platformName(),'config':w.session.config.to_dict(),
            'config_sha256':w.session.config.fingerprint,'critical_source_sha256':before,
            'critical_sources_unchanged':before==hashes(),'render_only_fps':render_only,
            'live_1x_sample':phase,'whole_run_wall_s':elapsed,
            'whole_run_frames':w.viewport.frame_count-initial_frames,
            'whole_run_fps':(w.viewport.frame_count-initial_frames)/elapsed,
            'whole_run_simulated_wall_factor':w.session.time_s/elapsed,
            'whole_run_frame_timing':stats(intervals),
            'render_resolution':resolution,'camera':camera_settings,
            'headless_initial_2000_tick_probe':{'ticks':headless.tick,'wall_s':headless_elapsed,
                 'ticks_per_wall_s':headless.tick/headless_elapsed,'simulated_wall_factor':headless.time_s/headless_elapsed},
            'finished':w.session.finished,
            'graphics_error':w.viewport.error,'session_error':w.last_error,'final_record':state,
            'scope':'Actual Qt timer and actual rendered native MuJoCo frames; 1x then 4x. Not a measurement of human interaction latency.'}
    w.close()
    with a.output.open('x',encoding='utf-8') as fp:json.dump(result,fp,indent=2,allow_nan=False)
    print('end',result['finished'],collab.get('tasks'),round(result['whole_run_fps'],2),flush=True)
    return 0 if not result['graphics_error'] and not result['session_error'] and (a.sample_only or result['finished']) else 1
if __name__=='__main__':raise SystemExit(main())
