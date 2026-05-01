"""Scene + Frame editor.

Layout:
    +---------------------------+--------------------------------------+
    | Scene list                | Frame list (selected scene)          |
    |  - 0 intro                |   * 00 [thumb] [status] prompts...   |
    |  - 1 verse_1              |   * 01 ...                           |
    |  > 2 chorus_1             +--------------------------------------+
    |  - 3 verse_2              | Selected frame editor:               |
    |    ...                    |   image prompt (multiline)           |
    |                           |   motion prompt                      |
    |                           |   negative prompt                    |
    |                           |   seed / status / lock toggle        |
    |                           |   [Remake this frame]  [Lock]        |
    +---------------------------+--------------------------------------+
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from mvsuite.scenes.models import Frame, FrameStatus, ProjectManifest, Scene


class SceneEditor(QWidget):
    sceneSelected = Signal(int)            # scene index
    frameSelected = Signal(str)            # frame id
    regenerateRequested = Signal(str)      # frame id
    framePromptsChanged = Signal()         # caller saves project after this

    def __init__(self) -> None:
        super().__init__()
        self._manifest: Optional[ProjectManifest] = None
        self._project_root: Optional[Path] = None
        self._current_scene: Optional[Scene] = None
        self._current_frame: Optional[Frame] = None

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        splitter = QSplitter(Qt.Horizontal)
        root.addWidget(splitter)

        # ---- left: scene list
        self.scene_list = QListWidget()
        self.scene_list.itemClicked.connect(self._on_scene_clicked)
        scene_box = QGroupBox("Scenes")
        scene_layout = QVBoxLayout(scene_box)
        scene_layout.addWidget(self.scene_list)
        splitter.addWidget(scene_box)

        # ---- middle: frame list
        self.frame_list = QListWidget()
        self.frame_list.itemClicked.connect(self._on_frame_clicked)
        frame_box = QGroupBox("Frames in scene")
        fl = QVBoxLayout(frame_box)
        fl.addWidget(self.frame_list)
        splitter.addWidget(frame_box)

        # ---- right: editor
        self.editor_box = QGroupBox("Frame editor")
        ed = QVBoxLayout(self.editor_box)

        self.thumbnail = QLabel("(no preview)")
        self.thumbnail.setAlignment(Qt.AlignCenter)
        self.thumbnail.setFixedHeight(220)
        self.thumbnail.setFrameShape(QFrame.StyledPanel)
        ed.addWidget(self.thumbnail)

        form = QFormLayout()
        self.image_prompt = QPlainTextEdit()
        self.image_prompt.setPlaceholderText("What to show in this clip...")
        self.image_prompt.setFixedHeight(96)
        self.motion_prompt = QPlainTextEdit()
        self.motion_prompt.setPlaceholderText("How the camera moves / how the scene animates...")
        self.motion_prompt.setFixedHeight(60)
        self.negative_prompt = QPlainTextEdit()
        self.negative_prompt.setPlaceholderText("What to avoid...")
        self.negative_prompt.setFixedHeight(60)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(-1, 2_000_000_000)
        self.seed_spin.setSpecialValueText("auto")
        self.status_label = QLabel("-")

        form.addRow("Image prompt", self.image_prompt)
        form.addRow("Motion prompt", self.motion_prompt)
        form.addRow("Negative", self.negative_prompt)
        form.addRow("Seed", self.seed_spin)
        form.addRow("Status", self.status_label)
        ed.addLayout(form)

        btn_row = QHBoxLayout()
        self.btn_remake = QPushButton("Remake this frame")
        self.btn_remake.clicked.connect(self._on_remake)
        self.btn_lock = QPushButton("Lock / Unlock")
        self.btn_lock.clicked.connect(self._on_toggle_lock)
        btn_row.addWidget(self.btn_remake)
        btn_row.addWidget(self.btn_lock)
        btn_row.addStretch(1)
        ed.addLayout(btn_row)

        splitter.addWidget(self.editor_box)
        splitter.setSizes([220, 280, 800])

        self._set_editor_enabled(False)

    # ------------------------------------------------------------- API

    def set_manifest(self, manifest: Optional[ProjectManifest], project_root: Optional[Path]) -> None:
        self._manifest = manifest
        self._project_root = project_root
        self._current_scene = None
        self._current_frame = None
        self._refresh_scene_list()
        self.frame_list.clear()
        self._set_editor_enabled(False)
        self.thumbnail.setText("(no preview)")
        self.thumbnail.setPixmap(QPixmap())

    def select_scene(self, scene_index: int) -> None:
        for i in range(self.scene_list.count()):
            item = self.scene_list.item(i)
            if item and item.data(Qt.UserRole) == scene_index:
                self.scene_list.setCurrentItem(item)
                self._select_scene_obj(self._scene_by_index(scene_index))
                return

    # ------------------------------------------------------ internals

    def _refresh_scene_list(self) -> None:
        self.scene_list.clear()
        if not self._manifest:
            return
        for s in self._manifest.scenes:
            item = QListWidgetItem(
                f"{s.index:02d}  {s.label}   "
                f"({s.start_time:.2f}–{s.end_time:.2f}s, {len(s.frames)} fr)"
            )
            item.setData(Qt.UserRole, s.index)
            self.scene_list.addItem(item)

    def _scene_by_index(self, idx: int) -> Optional[Scene]:
        if not self._manifest:
            return None
        for s in self._manifest.scenes:
            if s.index == idx:
                return s
        return None

    def _on_scene_clicked(self, item: QListWidgetItem) -> None:
        idx = item.data(Qt.UserRole)
        scene = self._scene_by_index(idx)
        if scene is not None:
            self._select_scene_obj(scene)
            self.sceneSelected.emit(idx)

    def _select_scene_obj(self, scene: Optional[Scene]) -> None:
        self._current_scene = scene
        self.frame_list.clear()
        if not scene:
            return
        for f in scene.frames:
            label = (
                f"{f.index:02d} [{f.status.value}] "
                f"{(f.image_prompt[:60] + '…') if len(f.image_prompt) > 60 else f.image_prompt}"
            )
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, f.id)
            self.frame_list.addItem(item)
        if scene.frames:
            self.frame_list.setCurrentRow(0)
            self._select_frame(scene.frames[0])

    def _on_frame_clicked(self, item: QListWidgetItem) -> None:
        if not self._current_scene:
            return
        fid = item.data(Qt.UserRole)
        for f in self._current_scene.frames:
            if f.id == fid:
                self._select_frame(f)
                self.frameSelected.emit(fid)
                return

    def _select_frame(self, frame: Frame) -> None:
        self._current_frame = frame
        self._set_editor_enabled(True)
        self.image_prompt.setPlainText(frame.image_prompt)
        self.motion_prompt.setPlainText(frame.motion_prompt)
        self.negative_prompt.setPlainText(frame.negative_prompt)
        self.seed_spin.setValue(frame.seed if frame.seed is not None else -1)
        self.status_label.setText(frame.status.value)

        pix = QPixmap()
        if frame.image_path and self._project_root:
            full = self._project_root / frame.image_path
            if full.exists():
                pix = QPixmap(str(full)).scaledToHeight(
                    220, Qt.SmoothTransformation
                )
        if pix.isNull():
            self.thumbnail.setText("(no preview yet — generate to see frame)")
            self.thumbnail.setPixmap(QPixmap())
        else:
            self.thumbnail.setText("")
            self.thumbnail.setPixmap(pix)

    def _set_editor_enabled(self, enabled: bool) -> None:
        for w in (self.image_prompt, self.motion_prompt, self.negative_prompt,
                  self.seed_spin, self.btn_remake, self.btn_lock):
            w.setEnabled(enabled)

    def _commit_edits_to_frame(self) -> None:
        if self._current_frame is None:
            return
        f = self._current_frame
        f.image_prompt = self.image_prompt.toPlainText().strip()
        f.motion_prompt = self.motion_prompt.toPlainText().strip()
        f.negative_prompt = self.negative_prompt.toPlainText().strip()
        seed_val = self.seed_spin.value()
        f.seed = None if seed_val < 0 else seed_val
        self.framePromptsChanged.emit()

    def _on_remake(self) -> None:
        if self._current_frame is None:
            return
        self._commit_edits_to_frame()
        self.regenerateRequested.emit(self._current_frame.id)

    def _on_toggle_lock(self) -> None:
        if self._current_frame is None:
            return
        if self._current_frame.status == FrameStatus.LOCKED:
            self._current_frame.status = FrameStatus.VIDEO_DONE if self._current_frame.clip_path \
                else FrameStatus.IMAGE_DONE if self._current_frame.image_path \
                else FrameStatus.PENDING
        else:
            self._current_frame.status = FrameStatus.LOCKED
        self.status_label.setText(self._current_frame.status.value)
        self.framePromptsChanged.emit()
