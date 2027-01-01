"""Native Qt matched experiment control; uses the real isolated runner."""
from pathlib import Path
import sys
import json
from PySide6.QtCore import QProcess, QTimer
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QLineEdit,QPushButton,QSpinBox,
                               QFileDialog,QTableWidget,QTableWidgetItem,QPlainTextEdit,QHeaderView)
from ..experiments.matched import design, read
from ..experiments.export import verified_trials

ROOT=Path(__file__).resolve().parents[3]

class ExperimentDialog(QDialog):
    def __init__(self,parent=None):
        super().__init__(parent);self.setWindowTitle('Matched research experiments');self.resize(850,620)
        self.process=QProcess(self);self.process.setWorkingDirectory(str(ROOT));self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output);self.process.finished.connect(self.finished);self.process.errorOccurred.connect(self.process_error)
        self.run_directory=None;self._manifest_count=0
        self.timer=QTimer(self);self.timer.setInterval(750);self.timer.timeout.connect(self.refresh)
        layout=QVBoxLayout(self);form=QFormLayout();self.design_path=QLineEdit(str(ROOT/'configs/matched_allocation_pilot.json'));self.output_path=QLineEdit(str(ROOT/'runs'/'new-experiment'))
        for name,edit,cb in [('Experiment design',self.design_path,self.pick_design),('Run directory',self.output_path,self.pick_output)]:
            bar=QHBoxLayout();bar.addWidget(edit,1);b=QPushButton('Browse');b.clicked.connect(cb);bar.addWidget(b);form.addRow(name,bar)
        self.workers=QSpinBox();self.workers.setRange(1,16);self.workers.setValue(2);form.addRow('Native workers',self.workers);layout.addLayout(form)
        bar=QHBoxLayout();self.start_button=QPushButton('Run / resume');self.start_button.clicked.connect(self.start);self.pause_button=QPushButton('Request pause');self.pause_button.clicked.connect(self.pause);self.pause_button.setEnabled(False)
        self.inspect_button=QPushButton('Read saved results');self.inspect_button.clicked.connect(self.inspect);bar.addWidget(self.start_button);bar.addWidget(self.pause_button);bar.addWidget(self.inspect_button);bar.addStretch();layout.addLayout(bar)
        self.status=QLabel('Choose a matched design and a run directory.');self.status.setWordWrap(True);layout.addWidget(self.status)
        self.table=QTableWidget(0,7);self.table.setHorizontalHeaderLabels(['Trial','Status','Tasks','Time (s)','Failures','Stops','Clearance (m)']);self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers);self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch);layout.addWidget(self.table,1)
        self.log=QPlainTextEdit(readOnly=True);self.log.setMaximumBlockCount(500);self.log.setPlaceholderText('Runner output and errors');layout.addWidget(self.log,1)

    def pick_design(self):
        p,_=QFileDialog.getOpenFileName(self,'Experiment design',str(ROOT/'configs'),'JSON (*.json)');
        if p:self.design_path.setText(p)
    def pick_output(self):
        p=QFileDialog.getExistingDirectory(self,'Run directory',str(ROOT/'runs'))
        if p:self.output_path.setText(p)
    def _running(self):return self.process.state()!=QProcess.ProcessState.NotRunning
    def start(self):
        if self._running():return False
        try:
            path=Path(self.design_path.text()).resolve();raw=read(path);trials=design(raw)
            target=Path(self.output_path.text()).resolve()
            if target==ROOT or target in ROOT.parents:raise ValueError('Choose a dedicated run directory')
            if (target/'.run.lock').exists():raise ValueError('Run is locked. Confirm previous process has stopped before removing stale lock.')
            self.run_directory=target;self._manifest_count=len(trials)
            self.log.clear();self.table.setRowCount(0);self.status.setText(f'Starting {len(trials)} declared trials…')
            self.process.setProgram(sys.executable);self.process.setArguments([str(ROOT/'validation/run_matched.py'),str(path),str(target),'--workers',str(self.workers.value()),'--resume'])
            self.start_button.setEnabled(False);self.inspect_button.setEnabled(False);self.pause_button.setEnabled(True);self.process.start();self.timer.start();return True
        except Exception as exc:self.status.setText(str(exc));return False
    def pause(self):
        if self._running() and self.run_directory:
            self.run_directory.mkdir(parents=True,exist_ok=True);(self.run_directory/'pause.request').touch(exist_ok=True);self.status.setText('Pause requested. Waiting for bounded worker chunks; completed trials are retained.');self.pause_button.setEnabled(False)
    def read_output(self):self.log.appendPlainText(bytes(self.process.readAllStandardOutput()).decode('utf-8',errors='replace'))
    def _rows(self,rows,*,running=False):
        self.table.setRowCount(len(rows))
        for i,r in enumerate(rows):
            t=r['trial'];m=r.get('metrics',{});values=[t['id'],r['status'],f"{m['tasks_completed']}/{m['supported_tasks']}" if m else '—',f"{m['simulated_s']:.3f}" if m else '—',str(m.get('failed_attempts','—')),str(m.get('protective_stops','—')),f"{m['minimum_clearance_m']:.3f}" if m.get('minimum_clearance_m') is not None else '—']
            for j,v in enumerate(values):self.table.setItem(i,j,QTableWidgetItem(v))
    def refresh(self):
        if not self.run_directory:return
        f=self.run_directory/'summary.json'
        if f.exists():
            try:
                s=read(f);self._rows(s['rows'],running=True)
                self.status.setText(f"{s['retained_trials']}/{s['expected_trials']} retained trials"+(' • pause requested' if s.get('pause_requested') else ' • running'))
            except (OSError,ValueError,KeyError):pass # atomic checkpoint may be unavailable momentarily
    def inspect(self):
        if self._running():return False
        try:
            _,data=verified_trials(Path(self.output_path.text()).resolve());rows=[]
            for t,p,_ in data:
                rows.append(p if p else {'trial':t,'status':'not_run'})
            self._rows(rows);self.status.setText(f'{sum(p is not None for _,p,_ in data)}/{len(data)} verified retained trials.');return True
        except Exception as exc:self.status.setText(f'Cannot inspect: {exc}');return False
    def process_error(self,error):
        self.log.appendPlainText(self.process.errorString());self.timer.stop();self.start_button.setEnabled(True);self.inspect_button.setEnabled(True);self.pause_button.setEnabled(False);self.status.setText('Runner process error: '+self.process.errorString())
    def finished(self,code,status):
        self.timer.stop();self.read_output();self.start_button.setEnabled(True);self.inspect_button.setEnabled(True);self.pause_button.setEnabled(False)
        if code==0:self.inspect()
        else:self.status.setText(f'Runner exited with code {code}; see logs and retained checkpoint.')
    def reject(self):
        if self._running():self.status.setText('Pause or wait for the runner before closing.');return
        super().reject()
    def closeEvent(self,event):
        if self._running():self.status.setText('Pause or wait for the runner before closing.');event.ignore();return
        super().closeEvent(event)
