"""A trusted Qt viewport displaying frames from the actual MuJoCo session."""
from __future__ import annotations

import math
import logging

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy


LOGGER = logging.getLogger(__name__)


class PhysicsViewport(QLabel):
    """Own the graphics context and camera, while the session owns physics."""

    cameraChanged = Signal()
    renderingFailed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("physicsViewport")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)
        self.setWordWrap(True)
        self.setText("Waiting for a physical scene")
        self.renderer = None
        self.camera = None
        self.session = None
        self._original = None
        self._drag = None
        self.frame_count = 0
        self.error = ""

    @property
    def ready(self) -> bool:
        return self.renderer is not None

    def _clear_renderer(self) -> None:
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:
                LOGGER.warning("MuJoCo rendering cleanup failed", exc_info=True)
        self.renderer = None
        self._original = None
        self.clear()

    def release(self) -> None:
        self._clear_renderer()
        self.session = None
        self.camera = None

    def load_session(self, session) -> None:
        self.release()
        self.session = session
        self.frame_count = 0
        self.error = ""
        self.reset_camera()

    def reset_camera(self) -> None:
        if self.session is None:
            return
        try:
            import mujoco

            camera = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(self.session.backend.model, camera)
            self.camera = camera
            self.cameraChanged.emit()
        except Exception as exc:
            self._set_error(exc)

    def retry_rendering(self) -> None:
        self.error = ""
        self._clear_renderer()
        if self.session is not None and self.camera is None:
            self.reset_camera()
        self.render_frame()

    def _set_error(self, exc: Exception) -> None:
        self._clear_renderer()
        self.error = f"{type(exc).__name__}: {exc}"
        self.setText(
            "3D graphics unavailable.\n"
            "The physical session remains usable. Use Retry graphics after fixing the graphics environment.\n\n"
            + self.error
        )
        self.renderingFailed.emit(self.error)
        LOGGER.warning("Physical 3D rendering unavailable: %s", self.error)

    def render_frame(self) -> bool:
        if self.session is None or self.error:
            return False
        try:
            import mujoco

            model = self.session.backend.model
            if self.renderer is None:
                # MuJoCo requires dimensions no larger than the model's
                # configured offscreen framebuffer. Keep rendering independent
                # of arbitrary window size; Qt scales the actual frame.
                width = min(960, int(model.vis.global_.offwidth))
                height = min(720, int(model.vis.global_.offheight))
                if width < 1 or height < 1:
                    raise RuntimeError("The scene has no offscreen framebuffer")
                self.renderer = mujoco.Renderer(model, width=width, height=height)
            self.renderer.update_scene(self.session.backend.data, camera=self.camera)
            rgb = self.renderer.render()
            h, w, channels = rgb.shape
            if channels != 3:
                raise RuntimeError(f"Expected RGB frame, got {rgb.shape}")
            # Copy detaches QImage from the NumPy view, which may be reused by
            # the next rendering call.
            image = QImage(rgb.data, w, h, int(rgb.strides[0]), QImage.Format.Format_RGB888).copy()
            self._original = QPixmap.fromImage(image)
            self.frame_count += 1
            self._present()
            return True
        except Exception as exc:
            self._set_error(exc)
            return False

    def _present(self) -> None:
        if self._original is not None:
            self.setPixmap(self._original.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._present()

    def mousePressEvent(self, event) -> None:
        if self.camera is not None and event.button() in (
            Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton
        ):
            self._drag = event.position()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self.camera is None or self._drag is None:
            return super().mouseMoveEvent(event)
        delta = event.position() - self._drag
        self._drag = event.position()
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.camera.azimuth = (self.camera.azimuth - 0.25 * delta.x()) % 360
            self.camera.elevation = max(-85, min(85, self.camera.elevation - 0.25 * delta.y()))
        elif event.buttons() & (Qt.MouseButton.MiddleButton | Qt.MouseButton.RightButton):
            angle = math.radians(self.camera.azimuth)
            scale = max(self.camera.distance, 0.01) * 0.002
            self.camera.lookat[0] += scale * math.sin(angle) * delta.x()
            self.camera.lookat[1] -= scale * math.cos(angle) * delta.x()
            self.camera.lookat[2] += scale * delta.y()
        else:
            return
        self.cameraChanged.emit()
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self._drag = None
        event.accept()

    def wheelEvent(self, event) -> None:
        if self.camera is None:
            return super().wheelEvent(event)
        self.camera.distance = max(0.05, min(100.0, self.camera.distance * math.exp(
            -0.001 * max(-1200, min(1200, event.angleDelta().y()))
        )))
        self.cameraChanged.emit()
        event.accept()
