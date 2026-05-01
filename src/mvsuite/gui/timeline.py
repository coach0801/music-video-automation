"""Timeline widget.

Top: a horizontal strip showing the song with section bands, beat ticks, and
scene markers. Click on a scene to select it; the SceneEditor below updates.

Implemented from scratch with QPainter so we don't pull in QtMultimedia just
for visualisation. The actual audio playback uses QSoundEffect / QMediaPlayer
in the preview module.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from mvsuite.scenes.models import ProjectManifest


_SECTION_COLORS = {
    "intro":      QColor(80, 110, 160),
    "verse":      QColor(80, 140, 120),
    "pre_chorus": QColor(150, 130, 90),
    "chorus":     QColor(180, 90, 110),
    "post_chorus": QColor(140, 100, 130),
    "bridge":     QColor(120, 90, 160),
    "drop":       QColor(200, 80, 80),
    "breakdown":  QColor(70, 90, 100),
    "outro":      QColor(90, 110, 130),
    "song":       QColor(100, 110, 130),
}


class TimelineWidget(QWidget):
    sceneSelected = Signal(int)          # scene index

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._manifest: Optional[ProjectManifest] = None
        self._selected_scene: int = -1
        self._playhead: float = 0.0

    # ------------------------------------------------------------- API

    def set_manifest(self, manifest: Optional[ProjectManifest]) -> None:
        self._manifest = manifest
        self._selected_scene = -1
        self.update()

    def set_playhead(self, seconds: float) -> None:
        self._playhead = seconds
        self.update()

    def select_scene(self, index: int) -> None:
        self._selected_scene = index
        self.update()

    # -------------------------------------------------------- painting

    def sizeHint(self) -> QSize:
        return QSize(1200, 200)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(28, 30, 34))

        if not self._manifest or not self._manifest.audio:
            painter.setPen(QColor(180, 180, 180))
            painter.drawText(self.rect(), Qt.AlignCenter,
                             "Open or create a project to see the timeline.")
            return

        audio = self._manifest.audio
        w = self.width()
        h = self.height()
        margin_x = 12

        def t_to_x(t: float) -> float:
            return margin_x + (t / audio.duration) * (w - 2 * margin_x)

        # 1. Section bands across the top half.
        sec_top = 28
        sec_bottom = h * 0.55
        for s, e, label in audio.sections:
            band = QRectF(t_to_x(s), sec_top, t_to_x(e) - t_to_x(s), sec_bottom - sec_top)
            color = _SECTION_COLORS.get(label, _SECTION_COLORS["song"])
            painter.fillRect(band, color)
            painter.setPen(QColor(255, 255, 255, 220))
            painter.drawText(
                band.adjusted(4, 2, -4, -2),
                Qt.AlignLeft | Qt.AlignTop,
                label,
            )

        # 2. Beat ticks underneath.
        painter.setPen(QPen(QColor(255, 255, 255, 90), 1))
        for b in audio.beats:
            x = t_to_x(b)
            painter.drawLine(int(x), int(sec_bottom), int(x), int(sec_bottom + 8))

        # 3. Scene markers in the bottom band.
        scene_top = sec_bottom + 14
        scene_bottom = h - 26
        painter.setFont(QFont("Segoe UI", 8))
        for scene in self._manifest.scenes:
            x0 = t_to_x(scene.start_time)
            x1 = t_to_x(scene.end_time)
            rect = QRectF(x0, scene_top, max(2.0, x1 - x0 - 1), scene_bottom - scene_top)
            selected = scene.index == self._selected_scene
            fill = QColor(70, 130, 180, 200) if selected else QColor(70, 80, 95, 200)
            painter.fillRect(rect, fill)
            painter.setPen(QColor(20, 20, 24))
            painter.drawRect(rect)
            painter.setPen(QColor(240, 240, 240))
            painter.drawText(rect.adjusted(3, 1, -3, -1), Qt.AlignLeft | Qt.AlignVCenter,
                             f"{scene.index}")

        # 4. Time axis labels.
        painter.setPen(QColor(180, 180, 180))
        painter.setFont(QFont("Segoe UI", 8))
        for t in range(0, int(audio.duration) + 1, max(1, int(audio.duration // 10))):
            x = t_to_x(t)
            painter.drawText(int(x) - 12, h - 6, f"{t}s")

        # 5. Playhead.
        if 0 <= self._playhead <= audio.duration:
            x = t_to_x(self._playhead)
            painter.setPen(QPen(QColor(240, 200, 50), 2))
            painter.drawLine(int(x), 8, int(x), h - 8)

    def mousePressEvent(self, ev: QMouseEvent) -> None:
        if not self._manifest or not self._manifest.audio:
            return
        audio = self._manifest.audio
        margin_x = 12
        usable = max(1, self.width() - 2 * margin_x)
        t = (ev.position().x() - margin_x) / usable * audio.duration
        for s in self._manifest.scenes:
            if s.start_time <= t <= s.end_time:
                self._selected_scene = s.index
                self.sceneSelected.emit(s.index)
                self.update()
                break
