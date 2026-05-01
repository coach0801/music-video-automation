"""MainWindow — wires Timeline + SceneEditor to the pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from mvsuite import pipeline
from mvsuite.config import load_config
from mvsuite.gui.scene_panel import SceneEditor
from mvsuite.gui.timeline import TimelineWidget
from mvsuite.gui.workers import JobThread
from mvsuite.project import Project

log = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Music Video Suite")
        self._project: Optional[Project] = None
        self._config: dict = load_config()
        self._worker: Optional[JobThread] = None

        self._build_ui()
        self._build_actions()

    # ------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)

        self.timeline = TimelineWidget()
        layout.addWidget(self.timeline)

        self.editor = SceneEditor()
        layout.addWidget(self.editor, stretch=1)

        self.timeline.sceneSelected.connect(self.editor.select_scene)
        self.editor.sceneSelected.connect(self.timeline.select_scene)
        self.editor.regenerateRequested.connect(self._on_regenerate)
        self.editor.framePromptsChanged.connect(self._save_project_quietly)

        # Status bar with progress.
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status_label = QLabel("Ready")
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(220)
        self.progress.setRange(0, 1000)
        self.progress.setVisible(False)
        self.status.addWidget(self.status_label, stretch=1)
        self.status.addPermanentWidget(self.progress)

    def _build_actions(self) -> None:
        toolbar = QToolBar("main")
        toolbar.setMovable(False)
        self.addToolBar(Qt.TopToolBarArea, toolbar)

        new_action = QAction("New project…", self)
        new_action.setShortcut(QKeySequence.New)
        new_action.triggered.connect(self._on_new_project)

        open_action = QAction("Open project…", self)
        open_action.setShortcut(QKeySequence.Open)
        open_action.triggered.connect(self._on_open_project)

        analyse_action = QAction("Analyse audio", self)
        analyse_action.triggered.connect(lambda: self._spawn(
            pipeline.analyse_project, "Analysing…", project=self._project, config=self._config
        ))

        transcribe_action = QAction("Transcribe", self)
        transcribe_action.triggered.connect(lambda: self._spawn(
            pipeline.transcribe_project, "Transcribing…", project=self._project, config=self._config
        ))

        segment_action = QAction("Segment scenes", self)
        segment_action.triggered.connect(self._on_segment)

        gen_images_action = QAction("Generate images", self)
        gen_images_action.triggered.connect(lambda: self._spawn(
            pipeline.generate_images, "Generating images…",
            project=self._project, config=self._config
        ))

        gen_videos_action = QAction("Generate clips", self)
        gen_videos_action.triggered.connect(lambda: self._spawn(
            pipeline.generate_videos, "Generating clips…",
            project=self._project, config=self._config
        ))

        assemble_action = QAction("Assemble final", self)
        assemble_action.triggered.connect(lambda: self._spawn(
            pipeline.assemble, "Assembling final video…",
            project=self._project, config=self._config
        ))

        run_action = QAction("Run full pipeline", self)
        run_action.triggered.connect(self._on_run_full)

        for a in (new_action, open_action, None, analyse_action, transcribe_action, segment_action,
                  None, gen_images_action, gen_videos_action, assemble_action, None, run_action):
            if a is None:
                toolbar.addSeparator()
            else:
                toolbar.addAction(a)

    # ------------------------------------------------------ project

    def _set_project(self, project: Optional[Project]) -> None:
        self._project = project
        if project is None:
            self.timeline.set_manifest(None)
            self.editor.set_manifest(None, None)
            self.status_label.setText("Ready")
            self.setWindowTitle("Music Video Suite")
            return
        self.timeline.set_manifest(project.manifest)
        self.editor.set_manifest(project.manifest, project.root)
        self.status_label.setText(f"Project: {project.root}")
        self.setWindowTitle(f"Music Video Suite — {project.manifest.name}")

    def _save_project_quietly(self) -> None:
        if self._project is not None:
            self._project.save()

    def _refresh_views(self) -> None:
        if self._project is not None:
            self.timeline.set_manifest(self._project.manifest)
            self.editor.set_manifest(self._project.manifest, self._project.root)

    # ------------------------------------------------------ slots

    def _on_new_project(self) -> None:
        name, ok = QInputDialog.getText(self, "New project", "Project name:")
        if not ok or not name.strip():
            return
        wav, _ = QFileDialog.getOpenFileName(self, "Pick source .wav", "", "WAV files (*.wav)")
        if not wav:
            return
        root_dir = QFileDialog.getExistingDirectory(self, "Projects root directory", "projects")
        if not root_dir:
            root_dir = "projects"
        project = Project.create(Path(root_dir), name)
        project.attach_audio(Path(wav))
        project.save()
        self._set_project(project)

    def _on_open_project(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Open project directory", "projects")
        if not d:
            return
        try:
            project = Project.load(Path(d))
        except Exception as e:
            QMessageBox.critical(self, "Open failed", str(e))
            return
        self._set_project(project)

    def _on_segment(self) -> None:
        if self._project is None:
            return
        vision, ok = QInputDialog.getMultiLineText(
            self, "Master video vision",
            "Describe the look/feel of the whole video. Leave blank for defaults.",
            "",
        )
        if not ok:
            return
        self._spawn(
            pipeline.segment_project, "Segmenting scenes…",
            project=self._project, config=self._config, master_vision=vision,
        )

    def _on_run_full(self) -> None:
        if self._project is None:
            return
        vision, ok = QInputDialog.getMultiLineText(
            self, "Master video vision",
            "Describe the look/feel of the whole video.",
            "",
        )
        if not ok:
            return
        self._spawn(
            pipeline.run_full_pipeline, "Running full pipeline…",
            project=self._project, config=self._config, master_vision=vision,
        )

    def _on_regenerate(self, frame_id: str) -> None:
        if self._project is None:
            return
        self._spawn(
            pipeline.regenerate_frame, f"Remaking frame {frame_id[:8]}…",
            project=self._project, frame_id=frame_id, config=self._config,
        )

    # --------------------------------------------------- worker plumbing

    def _spawn(self, fn, message: str, **kwargs) -> None:
        if self._project is None and "project" in kwargs and kwargs["project"] is None:
            QMessageBox.warning(self, "No project", "Open or create a project first.")
            return
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "Busy", "Another job is still running.")
            return

        worker = JobThread(fn, **kwargs)
        worker.progress.connect(self._on_progress)
        worker.finished_ok.connect(lambda _result, m=message: self._on_job_done(m))
        worker.failed.connect(self._on_job_failed)
        self._worker = worker
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.status_label.setText(message)
        worker.start()

    def _on_progress(self, message: str, fraction: float) -> None:
        self.status_label.setText(message)
        if fraction < 0:
            self.progress.setRange(0, 0)         # Indeterminate.
        else:
            self.progress.setRange(0, 1000)
            self.progress.setValue(int(fraction * 1000))

    def _on_job_done(self, message: str) -> None:
        self.progress.setVisible(False)
        self.status_label.setText(f"{message} done")
        # Reload from disk so we pick up any state mutations from the worker.
        if self._project is not None:
            self._project = Project.load(self._project.root)
        self._refresh_views()

    def _on_job_failed(self, error: str) -> None:
        self.progress.setVisible(False)
        self.status_label.setText("Failed")
        log.error("Job failed: %s", error)
        QMessageBox.critical(self, "Job failed", error)
