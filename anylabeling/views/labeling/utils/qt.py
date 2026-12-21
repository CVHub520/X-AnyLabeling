import natsort
import os
import os.path as osp
import subprocess
from collections.abc import Sequence
from math import hypot, sqrt

from PyQt6.QtCore import Qt
from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtSvg import QSvgRenderer

from .theme import get_theme

from anylabeling.views.labeling.logger import logger
from .image import get_supported_image_extensions


def apply_application_font(font_family):
    app = QtWidgets.QApplication.instance()
    if app is None:
        return
    default_font = getattr(app, "_xanylabeling_default_font", None)
    if default_font is None:
        default_font = QtGui.QFont(app.font())
        app._xanylabeling_default_font = default_font
    app_font = QtGui.QFont(default_font)
    if font_family:
        app_font.setFamily(font_family)
    scale = getattr(app, "_xanylabeling_ui_scale", 1.0)
    if app_font.pointSizeF() > 0:
        app_font.setPointSizeF(app_font.pointSizeF() * scale)
    else:
        app_font.setPixelSize(round(app_font.pixelSize() * scale))
    app.setFont(app_font)


def scan_all_images(folder_path):
    try:
        extensions = get_supported_image_extensions()

        images = []
        folder_path = osp.normpath(osp.abspath(folder_path))

        for root, _, files in os.walk(folder_path):
            for file in files:
                if file.lower().endswith(tuple(extensions)):
                    relative_path = osp.normpath(osp.join(root, file))
                    relative_path = str(relative_path)
                    images.append(relative_path)

        try:
            return natsort.natsorted(images)
        except (OSError, ValueError) as e:
            logger.warning(
                f"Warning: Natural sort failed, falling back to regular sort: {e}"
            )
            return sorted(images)
    except Exception as e:
        logger.error(f"Error scanning images: {e}")
        return []


def new_icon(icon, ext="png"):
    svg_file = QtCore.QFile(f":/images/images/toolbar/{icon}.svg")
    if ext in ("png", "svg") and svg_file.open(
        QtCore.QIODevice.OpenModeFlag.ReadOnly
    ):
        data = bytes(svg_file.readAll()).replace(
            b"currentColor", get_theme()["text"].encode()
        )
        svg_file.close()
        pixmap = QtGui.QPixmap(96, 96)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(pixmap)
        QSvgRenderer(QtCore.QByteArray(data)).render(painter)
        painter.end()
        return QtGui.QIcon(pixmap)
    return QtGui.QIcon(osp.join(f":/images/images/{icon}.{ext}"))


def new_icon_path(icon, ext="png"):
    """Returns the resource path string for an icon."""
    return f":/images/images/{icon}.{ext}"


def new_provider_icon(icon, ext="png", size=24):
    scale = 2
    pixmap = QtGui.QPixmap(size * scale, size * scale)
    pixmap.setDevicePixelRatio(scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
    painter.setPen(QtGui.QPen(QtGui.QColor(get_theme()["border"]), 1))
    painter.setBrush(QtGui.QColor("#ffffff"))
    painter.drawEllipse(QtCore.QRectF(0.5, 0.5, size - 1, size - 1))
    bounds = QtCore.QRectF(3, 3, size - 6, size - 6)
    clip = QtGui.QPainterPath()
    clip.addEllipse(bounds)
    painter.setClipPath(clip)
    source = new_icon(icon, ext).pixmap(
        QtCore.QSize((size - 6) * scale, (size - 6) * scale)
    )
    target = QtCore.QRectF(
        0, 0, source.width() / scale, source.height() / scale
    )
    target.moveCenter(bounds.center())
    painter.drawPixmap(target, source, QtCore.QRectF(source.rect()))
    painter.end()
    return pixmap


def new_button(text, icon=None, slot=None):
    b = QtWidgets.QPushButton(text)
    if icon is not None:
        b.setIcon(new_icon(icon))
    if slot is not None:
        b.clicked.connect(slot)
    return b


def new_action(
    parent,
    text,
    slot=None,
    shortcut=None,
    icon=None,
    tip=None,
    checkable=False,
    enabled=True,
    checked=False,
    auto_trigger=False,
):
    """Create a new action and assign callbacks, shortcuts, etc."""
    action = QtGui.QAction(text, parent)
    if icon is not None:
        action.setIconText(text.replace(" ", "\n"))
        action.setIcon(new_icon(icon))
    if shortcut is not None:
        if isinstance(shortcut, (list, tuple)):
            action.setShortcuts(shortcut)
        else:
            action.setShortcut(shortcut)
    if tip is not None:
        action.setToolTip(tip)
        action.setStatusTip(tip)
    if slot is not None:
        action.triggered.connect(slot)
    if checkable:
        action.setCheckable(True)
    action.setEnabled(enabled)
    action.setChecked(checked)
    if auto_trigger:
        action.triggered.emit(checked)
    return action


class StayOpenMenuFilter(QtCore.QObject):
    """Event filter that keeps a QMenu open when a checkable action is clicked."""

    def eventFilter(self, obj, event):
        if (
            event.type() == QtCore.QEvent.Type.MouseButtonRelease
            and isinstance(obj, QtWidgets.QMenu)
        ):
            action = obj.activeAction()
            if action and action.isCheckable():
                action.trigger()
                return True
        return super().eventFilter(obj, event)


def add_actions(widget, actions):
    for action in actions:
        if action is None:
            widget.addSeparator()
        elif isinstance(action, QtWidgets.QMenu):
            widget.addMenu(action)
        else:
            widget.addAction(action)


def label_validator():
    return QtGui.QRegularExpressionValidator(
        QtCore.QRegularExpression(r"^[^ \t].+"), None
    )


class Struct:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def distance(p):
    return sqrt(p.x() * p.x() + p.y() * p.y())


def distance_to_line(
    point: QtCore.QPointF, line: Sequence[QtCore.QPointF]
) -> float:
    """Compute the shortest distance from a point to a segment.

    Args:
        point: Query point.
        line: Two endpoints defining the segment.

    Returns:
        Distance in the same units as the coordinates.
    """
    start, end = line
    dx = end.x() - start.x()
    dy = end.y() - start.y()
    x = point.x() - start.x()
    y = point.y() - start.y()
    projection = x * dx + y * dy
    if projection <= 0:
        return hypot(x, y)
    length_squared = dx * dx + dy * dy
    if projection >= length_squared:
        return hypot(point.x() - end.x(), point.y() - end.y())
    return abs(dx * y - dy * x) / sqrt(length_squared)


def fmt_shortcut(text):
    mod, key = text.split("+", 1)
    return f"<b>{mod}</b>+<b>{key}</b>"


def open_image_file(path):
    if os.environ.get("WSL_DISTRO_NAME"):
        try:
            windows_path = subprocess.check_output(
                ["wslpath", "-w", path], text=True
            ).strip()
            started, _ = QtCore.QProcess.startDetached(
                "explorer.exe", [windows_path]
            )
            if started:
                return
        except (OSError, subprocess.CalledProcessError) as exc:
            logger.warning(f"Failed to open image via Windows: {exc}")
    if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path)):
        logger.warning(f"Failed to open image: {path}")


def on_thumbnail_click(widget):
    def _on_click(event):
        if widget.thumbnail_pixmap and not widget.thumbnail_pixmap.isNull():
            dialog = QtWidgets.QDialog(widget)
            dialog.setWindowTitle(
                widget.tr("Thumbnail - Click anywhere to close")
            )
            dialog.setModal(True)

            main_layout = QtWidgets.QVBoxLayout()
            main_layout.setContentsMargins(0, 0, 0, 0)

            h_layout = QtWidgets.QHBoxLayout()
            h_layout.setContentsMargins(5, 5, 5, 5)
            h_layout.setSpacing(0)

            label = QtWidgets.QLabel()

            screen = QtWidgets.QApplication.primaryScreen()
            screen_size = screen.availableGeometry()
            screen_ratio = 0.35

            pixmap_width = widget.thumbnail_pixmap.width()
            pixmap_height = widget.thumbnail_pixmap.height()

            max_width = int(screen_size.width() * screen_ratio)
            max_height = int(screen_size.height() * screen_ratio)

            width_ratio = max_width / pixmap_width
            height_ratio = max_height / pixmap_height
            scale_ratio = min(width_ratio, height_ratio)

            display_width = int(pixmap_width * scale_ratio)
            display_height = int(pixmap_height * scale_ratio)

            scaled_pixmap = widget.thumbnail_pixmap.scaled(
                display_width,
                display_height,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )

            label.setPixmap(scaled_pixmap)
            label.setFixedSize(display_width, display_height)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)

            h_layout.addStretch(1)
            h_layout.addWidget(label)
            h_layout.addStretch(1)

            main_layout.addStretch(1)
            main_layout.addLayout(h_layout)
            main_layout.addStretch(1)

            label.mousePressEvent = lambda e: dialog.accept()
            dialog.mousePressEvent = lambda e: dialog.accept()

            dialog.setLayout(main_layout)

            total_width = display_width + 50
            total_height = display_height + 70
            dialog.setFixedSize(total_width, total_height)

            dialog.move(
                (screen_size.width() - total_width) // 2,
                (screen_size.height() - total_height) // 2,
            )
            dialog.exec()

    return _on_click
