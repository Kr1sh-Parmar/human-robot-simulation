"""Native Qt replay of verified recorded trajectories; no live simulation steps."""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QSplitter,QLabel,
    QPushButton,QComboBox,QSlider,QFileDialog,QPlainTextEdit,QListWidget,
    QListWidgetItem,QWidget,QMessageBox)

from ..experiments.replay import load_replay,comparison_rows,export_comparison
from .viewport import PhysicsViewport


class ComparisonChart(QWidget):
    """Recorded samples only. No imputed intervals or unpaired seed averages."""
    colors=('#30a6d6','#e69f00')
    def __init__(self,parent=None):
        super().__init__(parent)
        self.rows=[]
        self.setMinimumSize(340,260)

    def set_trials(self,primary,peer):
        self.rows=comparison_rows(primary,peer) if primary else []
        self.update()

    def paintEvent(self,event):
        p=QPainter(self);p.fillRect(self.rect(),QColor('#17202d'))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QColor('#e7eef8'))
        if not self.rows:
            p.drawText(20,25,'Load a recorded trial to plot samples.')
            return
        ids=list(dict.fromkeys(r['trial_id'] for r in self.rows))
        xmax=max(.001,max(r['time_s'] for r in self.rows))
        width=max(10,self.width()-88);height=max(35,(self.height()-116)/2)
        p.setPen(QColor('#bac7da'));p.drawText(8,14,'Recorded samples; not interpolated')
        for i,trial_id in enumerate(ids):
            p.setPen(QColor(self.colors[i]))
            p.drawText(8,30+i*14,trial_id)
        for j,(key,label) in enumerate((('completed_tasks','Tasks completed'),('minimum_clearance_so_far_m','Minimum clearance so far (mm)'))):
            values=[r[key] for r in self.rows if r[key] is not None]
            lower=min([0]+values);upper=max([1 if j==0 else .001]+values);scale=1 if j==0 else 1000
            top=63+j*(height+28);bottom=top+height
            p.setPen(QColor('#bac7da'))
            p.drawText(8,int(top-7),label)
            p.drawLine(59,int(top),59,int(bottom));p.drawLine(59,int(bottom),int(59+width),int(bottom))
            p.drawText(3,int(top+10),f'{upper*scale:g}')
            p.drawText(3,int(bottom),f'{lower*scale:g}')
            p.drawText(59,int(bottom+14),'0 s')
            p.drawText(int(59+width-52),int(bottom+14),f'{xmax:.1f} s')
            for i,trial_id in enumerate(ids):
                p.setPen(QPen(QColor(self.colors[i]),4,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap))
                for row in self.rows:
                    if row['trial_id']==trial_id and row[key] is not None:
                        p.drawPoint(int(59+width*row['time_s']/xmax),int(bottom-height*(row[key]-lower)/(upper-lower)))

    def export_png(self,path):
        if not self.rows:
            raise ValueError('no recorded chart to export')
        # QFileDialog supplies an explicit destination; reject overwrites.
        if Path(path).exists():
            raise FileExistsError(path)
        if not self.grab().save(str(path),'PNG'):
            raise IOError('could not write chart PNG')


class ReplayDialog(QDialog):
    """Seek exact sampled frames, inspect events and compare a matched seed."""
    def __init__(self,parent=None,directory=None):
        super().__init__(parent)
        self.setWindowTitle('Recorded research replay')
        self.resize(1250,810)
        self.run=None;self.primary=None;self.peer=None
        self.pose=None;self.peer_pose=None;self.bookmark_records=[]
        layout=QVBoxLayout(self)
        file_row=QHBoxLayout();layout.addLayout(file_row)
        load=QPushButton('Open recorded run…');load.clicked.connect(self._choose_run);file_row.addWidget(load)
        self.source=QLabel('Select a matched experiment folder containing trajectory samples.')
        self.source.setWordWrap(True);file_row.addWidget(self.source,1)
        selector=QHBoxLayout();layout.addLayout(selector)
        self.trials=QComboBox();self.peers=QComboBox()
        selector.addWidget(QLabel('Primary trial:'));selector.addWidget(self.trials,1)
        selector.addWidget(QLabel('Same-seed comparison:'));selector.addWidget(self.peers,1)
        self.trials.currentIndexChanged.connect(self._choose_primary)
        self.peers.currentIndexChanged.connect(self._choose_peer)
        self.status=QLabel('');self.status.setWordWrap(True);layout.addWidget(self.status)
        split=QSplitter(Qt.Orientation.Horizontal);layout.addWidget(split,3)
        self.primary_panel=QWidget();split.addWidget(self.primary_panel);left=QVBoxLayout(self.primary_panel)
        self.primary_label=QLabel('');left.addWidget(self.primary_label)
        self.viewport=PhysicsViewport();left.addWidget(self.viewport,1)
        self.viewport.cameraChanged.connect(self.viewport.render_frame)
        self.peer_panel=QWidget();split.addWidget(self.peer_panel);right=QVBoxLayout(self.peer_panel)
        self.peer_label=QLabel('');right.addWidget(self.peer_label)
        self.peer_viewport=PhysicsViewport();right.addWidget(self.peer_viewport,1)
        self.peer_viewport.cameraChanged.connect(self.peer_viewport.render_frame)
        self.peer_panel.hide()
        control=QHBoxLayout();layout.addLayout(control)
        self.play_button=QPushButton('Play');self.play_button.clicked.connect(self.toggle_play);control.addWidget(self.play_button)
        previous=QPushButton('◀ Sample');previous.clicked.connect(lambda:self.slider.setValue(self.slider.value()-1));control.addWidget(previous)
        self.slider=QSlider(Qt.Orientation.Horizontal);self.slider.setRange(0,0);control.addWidget(self.slider,1)
        self.slider.valueChanged.connect(self.seek)
        following=QPushButton('Sample ▶');following.clicked.connect(lambda:self.slider.setValue(self.slider.value()+1));control.addWidget(following)
        self.speed=QComboBox()
        for label,number in [('0.5×',.5),('1×',1.),('2×',2.),('5×',5.),('10×',10.)]:
            self.speed.addItem(label,number)
        self.speed.setCurrentIndex(1);control.addWidget(self.speed)
        self.clock=QLabel('No trajectory');layout.addWidget(self.clock)
        bottom=QSplitter(Qt.Orientation.Horizontal);layout.addWidget(bottom,2)
        review=QWidget();bottom.addWidget(review);vl=QVBoxLayout(review)
        vl.addWidget(QLabel('Recorded task state and recent events'))
        self.events=QPlainTextEdit();self.events.setReadOnly(True);vl.addWidget(self.events,1)
        marks=QWidget();bottom.addWidget(marks);ml=QVBoxLayout(marks)
        ml.addWidget(QLabel('Sample bookmarks (double-click to seek)'))
        self.bookmarks=QListWidget();self.bookmarks.itemDoubleClicked.connect(self._jump_bookmark);ml.addWidget(self.bookmarks,1)
        add=QPushButton('Bookmark current sample');add.clicked.connect(self.add_bookmark);ml.addWidget(add)
        save=QPushButton('Export bookmarks…');save.clicked.connect(self._save_bookmarks);ml.addWidget(save)
        restore=QPushButton('Import bookmarks…');restore.clicked.connect(self._load_bookmarks);ml.addWidget(restore)
        pane=QWidget();bottom.addWidget(pane);cl=QVBoxLayout(pane)
        self.legend=QLabel('');self.legend.setWordWrap(True);cl.addWidget(self.legend)
        self.chart=ComparisonChart();cl.addWidget(self.chart,1)
        exports=QHBoxLayout();cl.addLayout(exports)
        csv_button=QPushButton('Export samples CSV…');csv_button.clicked.connect(self._save_csv);exports.addWidget(csv_button)
        png_button=QPushButton('Export chart PNG…');png_button.clicked.connect(self._save_png);exports.addWidget(png_button)
        self.timer=QTimer(self);self.timer.setSingleShot(True);self.timer.timeout.connect(self._play_next)
        if directory is not None:self.load(directory)

    def _choose_run(self):
        chosen=QFileDialog.getExistingDirectory(self,'Open matched experiment output')
        if chosen:self.load(chosen)

    def load(self,directory):
        self.pause()
        try:
            candidate=load_replay(directory)
        except Exception as exc:
            self.status.setText(f'Replay rejected: {exc}')
            return False
        self.run=candidate;self.bookmarks.clear();self.bookmark_records.clear()
        self.source.setText(f'{candidate.directory.name} • manifest {candidate.manifest_sha256[:12]} • '
                            f'{len(candidate.trials)} recorded, {len(candidate.unrecorded)} unavailable')
        self.trials.blockSignals(True);self.trials.clear()
        for t in candidate.trials:self.trials.addItem(f'{t.condition} | seed {t.seed}',t)
        self.trials.blockSignals(False);self._choose_primary()
        return True

    def _prepare_pose(self,trial,viewport):
        viewport.release()
        if trial is None:return None
        if not trial.has_native_pose:
            viewport.setText('Legacy sample: exact mocap orientations not recorded.\n'
                             'Timeline, state, events and chart remain available.')
            return None
        try:
            pose=self.run.open_pose(trial)
            viewport.load_session(pose)
            return pose
        except Exception as exc:
            viewport.setText(f'Native replay refused: {exc}')
            return None

    def _choose_primary(self,*args):
        self.pause()
        self.primary=self.trials.currentData()
        if not self.primary:return
        self.pose=self._prepare_pose(self.primary,self.viewport)
        self.peers.blockSignals(True);self.peers.clear();self.peers.addItem('None',None)
        for peer in self.run.same_seed_peers(self.primary):
            self.peers.addItem(f'{peer.condition} | seed {peer.seed}',peer)
        self.peers.blockSignals(False)
        self.peer=None;self.peer_pose=None;self.peer_viewport.release();self.peer_panel.hide()
        self.slider.blockSignals(True);self.slider.setRange(0,len(self.primary.frames)-1);self.slider.setValue(0);self.slider.blockSignals(False)
        self.seek(0);self._update_chart()

    def _choose_peer(self,*args):
        self.peer=self.peers.currentData()
        self.peer_pose=self._prepare_pose(self.peer,self.peer_viewport)
        self.peer_panel.setVisible(self.peer is not None)
        self.seek(self.slider.value());self._update_chart()

    def _update_chart(self):
        self.chart.set_trials(self.primary,self.peer)
        names=[]
        for i,trial in enumerate(t for t in (self.primary,self.peer) if t is not None):
            names.append(f'<span style="color:{self.chart.colors[i]}">{trial.condition}</span>')
        self.legend.setText('Recorded samples only: '+' · '.join(names))

    def seek(self,index):
        if not self.primary:return
        primary=self.primary.frames[index];tick=primary['tick']
        self.clock.setText(f'Sample {index+1}/{len(self.primary.frames)}  ·  tick {tick}  ·  '
                           f'{primary["time_s"]:.3f} simulated s  ·  no interpolation')
        lines=[]
        for trial,frame,pose,viewport,label in [(self.primary,primary,self.pose,self.viewport,self.primary_label),
            (self.peer,self.peer.at_or_before(tick) if self.peer else None,self.peer_pose,self.peer_viewport,self.peer_label)]:
            if trial is None:continue
            label.setText(f'{trial.condition} • sample tick {frame["tick"]} • leader {frame["leader"] or "none"}')
            if pose is not None:
                try:pose.apply(frame);viewport.render_frame()
                except Exception as exc:
                    viewport.release();viewport.setText(f'Replay state refused: {exc}')
                    if trial is self.primary:self.pose=None
                    else:self.peer_pose=None
                    self.pause()
            lines.append(f'{trial.condition} — tick {frame["tick"]}  state {frame["state_sha256"][:12]}')
            lines.append('Tasks: '+', '.join(f'{k}={v}' for k,v in frame['tasks'].items()))
            clearance=frame["minimum_clearance_m"]
            clearance_text=f"{clearance*1000:.1f} mm" if clearance is not None else "not measured"
            lines.append(f'Contacts {frame["contacts"]}; min clearance so far {clearance_text}')
            for agent,state in frame['active'].items():
                lines.append(f'{agent}: {state.get("task_id","")} {state.get("stage","")}')
            cutoff=min(tick,trial.ticks[-1])
            for e in trial.recent_events(cutoff,limit=7):
                detail=e['detail'];kind=detail.get('kind',detail.get('stage',detail.get('selected_action_id','')))
                if e['group']=='outcome':kind=f'{detail["agent"]} {detail["task"]}: {"success" if detail["success"] else "failure"}'
                lines.append(f'  t={e["tick"]}  {e["group"]}: {kind}')
            lines.append('')
        self.events.setPlainText('\n'.join(lines))
        self.status.setText('Verified trial envelope/checksums. Blue/orange charts are actual recorded samples. '
                            'Events use original ticks; the compared pose is the recorded sample at or before the selected tick.')

    def toggle_play(self):
        if self.timer.isActive():self.pause();return
        if self.primary and self.slider.value()<self.slider.maximum():
            self.play_button.setText('Pause');self._schedule()

    def _schedule(self):
        i=self.slider.value()
        if not self.primary or i>=self.slider.maximum():self.pause();return
        dt=self.primary.frames[i+1]['time_s']-self.primary.frames[i]['time_s']
        self.timer.start(max(1,round(dt*1000/self.speed.currentData())))

    def _play_next(self):
        if self.slider.value()<self.slider.maximum():
            self.slider.setValue(self.slider.value()+1)
        if self.play_button.text()=='Pause':self._schedule()

    def pause(self):
        self.timer.stop();self.play_button.setText('Play')

    def add_bookmark(self):
        if not self.primary:return False
        frame=self.primary.frames[self.slider.value()]
        mark={'trial_id':self.primary.trial_id,'tick':frame['tick'],'state_sha256':frame['state_sha256']}
        if mark in self.bookmark_records:return False
        self.bookmark_records.append(mark)
        self._append_bookmark(mark,frame)
        return True

    def _append_bookmark(self,mark,frame):
        item=QListWidgetItem(f'{mark["trial_id"]} • {frame["time_s"]:.3f}s • tick {mark["tick"]}')
        item.setData(Qt.ItemDataRole.UserRole,mark);self.bookmarks.addItem(item)

    def import_bookmarks(self,path):
        if self.run is None:raise ValueError('no run loaded')
        raw=json.loads(Path(path).read_text(encoding='utf-8-sig'))
        if (raw.get('schema_version')!=1
                or raw.get('source_manifest_sha256')!=self.run.manifest_sha256
                or not isinstance(raw.get('bookmarks'),list)):
            raise ValueError('bookmark source manifest mismatch')
        pending=[]
        by_id={trial.trial_id:trial for trial in self.run.trials}
        for mark in raw['bookmarks']:
            if not isinstance(mark,dict) or set(mark)!={'trial_id','tick','state_sha256'} or type(mark['tick']) is not int:
                raise ValueError('invalid bookmark record')
            trial=by_id.get(mark['trial_id'])
            if trial is None or mark['tick'] not in trial.ticks:
                raise ValueError('bookmark references missing sample')
            frame=trial.at_or_before(mark['tick'])
            if mark['state_sha256']!=frame['state_sha256']:
                raise ValueError('bookmark sample checksum mismatch')
            if mark not in self.bookmark_records and not any(m==mark for m,_ in pending):
                pending.append((mark,frame))
        for mark,frame in pending:
            self.bookmark_records.append(mark);self._append_bookmark(mark,frame)
        return len(pending)

    def _load_bookmarks(self):
        path,_=QFileDialog.getOpenFileName(self,'Import recorded-state bookmarks','','JSON (*.json)')
        if path:
            try:self.status.setText(f'Imported {self.import_bookmarks(path)} new bookmarks')
            except Exception as exc:QMessageBox.warning(self,'Import refused',str(exc))

    def _jump_bookmark(self,item):
        mark=item.data(Qt.ItemDataRole.UserRole)
        for i in range(self.trials.count()):
            if self.trials.itemData(i).trial_id==mark['trial_id']:
                self.trials.setCurrentIndex(i);self.slider.setValue(self.primary.ticks.index(mark['tick']))
                return

    def export_bookmarks(self,path):
        if self.run is None:raise ValueError('no run loaded')
        with Path(path).open('x',encoding='utf-8') as f:
            json.dump({'schema_version':1,'source_manifest_sha256':self.run.manifest_sha256,
                       'bookmarks':self.bookmark_records},f,indent=2)

    def _export(self,title,filter,write):
        if not self.primary:return
        path,_=QFileDialog.getSaveFileName(self,title,'',filter)
        if path:
            try:write(path);self.status.setText(f'Exported {Path(path).name}')
            except Exception as exc:QMessageBox.warning(self,'Export refused',str(exc))

    def _save_csv(self):
        self._export('Export exact recorded samples','CSV (*.csv)',lambda p:export_comparison(p,self.primary,self.peer))

    def _save_png(self):
        self._export('Export sampled-state chart','PNG (*.png)',self.chart.export_png)

    def _save_bookmarks(self):
        self._export('Export recorded-state bookmarks','JSON (*.json)',self.export_bookmarks)

    def done(self,result):
        self.pause();self.viewport.release();self.peer_viewport.release()
        super().done(result)

    def closeEvent(self,event):
        self.pause();self.viewport.release();self.peer_viewport.release()
        super().closeEvent(event)
