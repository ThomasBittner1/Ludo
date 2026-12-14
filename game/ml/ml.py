"""Browse first training images with an independent copy of piece calibration.

Run from the workspace root: game/.venv/bin/python game/ml/ml.py
An optional positional argument selects another training-image directory.
"""

import argparse
import json
import math
import os
import pathlib
import sys

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

import board_detection
import camera_mapping
import piece_detection
from helpers import has_value


APP_DIRECTORY = pathlib.Path(__file__).resolve().parent
IMAGE_DIRECTORY = APP_DIRECTORY.parent / "clear_board_images"
PREVIEW_SETTINGS_PATH = APP_DIRECTORY / "_game_preview.json"
PIECE_SETTINGS_PATH = APP_DIRECTORY / "pieces_colors.json"
BOARD_CONFIGURATION_PATH = APP_DIRECTORY / "board.yaml"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def image_sequence_sort_key(image_path):
    frame_suffix = image_path.stem.rsplit("_", 1)[-1]
    if frame_suffix.isdigit():
        sort_key = (0, int(frame_suffix), image_path.name)
    else:  # Older or manually supplied image names use filename order.
        sort_key = (1, 0, image_path.name)
    return sort_key


def discover_first_images(image_directory):
    image_paths = []
    image_directory = pathlib.Path(image_directory)
    if image_directory.is_dir():
        for recording_directory in sorted(path for path in image_directory.iterdir() if path.is_dir()):
            first_image_path = recording_directory / f"{recording_directory.name}_0.png"
            if first_image_path.is_file():
                image_paths.append(first_image_path)
            else:  # A sequence without frame zero still exposes its earliest available image.
                candidates = [path for path in recording_directory.iterdir()
                              if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file()]
                if candidates:
                    image_paths.append(min(candidates, key=image_sequence_sort_key))
    return image_paths


def create_application():
    if not os.path.isdir(os.environ.get("QT_QPA_FONTDIR", "")) and os.path.isdir("/usr/share/fonts/truetype/dejavu"):
        os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"
    # OpenCV wheels may select a Qt plugin incompatible with PyQt's own build.
    plugin_path = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QtCore.QLibraryInfo.location(QtCore.QLibraryInfo.PluginsPath)
    try:
        application = QtWidgets.QApplication([])
    finally:
        if plugin_path is None:
            os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
        else:  # Restore the environment after Qt has selected its platform plugin.
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = plugin_path
    return application


class KeyImageSlider(QtWidgets.QSlider):
    def __init__(self, parent=None):
        super().__init__(QtCore.Qt.Horizontal, parent)
        self.key_image_indices = []

    def set_key_image_indices(self, key_image_indices):
        self.key_image_indices = sorted(set(key_image_indices))
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        slider_style_option = QtWidgets.QStyleOptionSlider()
        self.initStyleOption(slider_style_option)
        painter = QtGui.QPainter(self)
        painter.setPen(QtGui.QPen(QtGui.QColor("red"), 2))
        for key_image_index in self.key_image_indices:
            slider_style_option.sliderPosition = key_image_index
            slider_style_option.sliderValue = key_image_index
            handle_rectangle_px = self.style().subControlRect(
                QtWidgets.QStyle.CC_Slider, slider_style_option, QtWidgets.QStyle.SC_SliderHandle, self)
            marker_center_px = handle_rectangle_px.center()
            painter.drawLine(marker_center_px.x(), marker_center_px.y() - 6,
                             marker_center_px.x(), marker_center_px.y() + 6)
        painter.end()


class MLWindow(QtWidgets.QMainWindow):
    def __init__(self, image_directory=IMAGE_DIRECTORY, *, piece_settings_path=PIECE_SETTINGS_PATH,
                 preview_settings_path=PREVIEW_SETTINGS_PATH, board_configuration_path=BOARD_CONFIGURATION_PATH):
        super().__init__()
        self.setWindowTitle("ML — Piece calibration")
        self.image_directory = pathlib.Path(image_directory).expanduser().resolve()
        self.piece_settings_path = pathlib.Path(piece_settings_path)
        self.preview_settings_path = pathlib.Path(preview_settings_path)
        self.image_paths = []
        self.selected_image_path = None
        self.frame = None
        self.board_mapping = None
        self.matches = []
        self.detection_region = None
        self.preview_pixmap = None
        self.detected_pieces = []
        self.saved_preview_settings = {}
        settings_message = "Loaded local piece calibration."
        try:
            self.saved_preview_settings = json.loads(self.preview_settings_path.read_text(encoding="utf-8"))
            if not isinstance(self.saved_preview_settings, dict):
                raise ValueError("Expected preview settings in a JSON object.")
        except (OSError, ValueError) as error:
            self.saved_preview_settings = {}
            settings_message = f"Using default display settings: {error}"
        saved_key_image_paths = self.saved_preview_settings.get("key_image_paths", [])
        self.key_image_paths = set()
        if isinstance(saved_key_image_paths, list):
            self.key_image_paths = {pathlib.Path(image_path) for image_path in saved_key_image_paths
                                    if isinstance(image_path, str)}
        try:
            piece_settings = piece_detection.load_settings(self.piece_settings_path)
        except (OSError, ValueError) as error:
            piece_settings = piece_detection.default_settings()
            settings_message = f"Using default piece settings: {error}"
        self.mapper = camera_mapping.BoardMapping(board_configuration_path)
        self.detectors = board_detection.load_detectors(board_configuration_path)
        display_settings = self.saved_preview_settings.get("display_state", {})
        if not isinstance(display_settings, dict):
            display_settings = {}
        self.saved_preview_settings["display_state"] = display_settings
        self.saved_zoom_scale = None
        self.pending_scroll_position_px = [0, 0]
        window_size = self.load_view_settings()

        self.scroll_restore_timer = QtCore.QTimer(self)
        self.scroll_restore_timer.setSingleShot(True)
        self.scroll_restore_timer.timeout.connect(self.restore_scroll_position)
        self.image_load_timer = QtCore.QTimer(self)
        self.image_load_timer.setSingleShot(True)
        self.image_load_timer.setInterval(70)
        self.image_load_timer.timeout.connect(self.load_selected_image)
        self.render_timer = QtCore.QTimer(self)
        self.render_timer.setSingleShot(True)
        self.render_timer.setInterval(70)
        self.render_timer.timeout.connect(self.render_preview)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.preview_splitter = splitter
        self.setCentralWidget(splitter)
        image_panel = QtWidgets.QWidget()
        image_layout = QtWidgets.QVBoxLayout(image_panel)
        navigation_layout = QtWidgets.QHBoxLayout()
        self.previous_key_button = QtWidgets.QPushButton("<<")
        self.previous_key_button.setToolTip("Jump to the previous key or the beginning of the sequence")
        self.previous_key_button.clicked.connect(lambda: self.jump_to_key(-1))
        navigation_layout.addWidget(self.previous_key_button)
        self.previous_button = QtWidgets.QPushButton("<")
        self.previous_button.setToolTip("Previous image")
        self.previous_button.clicked.connect(lambda: self.image_slider.setValue(self.image_slider.value() - 1))
        navigation_layout.addWidget(self.previous_button)
        self.image_slider = KeyImageSlider()
        self.image_slider.valueChanged.connect(self.queue_image_load)
        self.image_slider.sliderPressed.connect(self.begin_image_browse)
        self.image_slider.sliderReleased.connect(self.finish_image_browse)
        navigation_layout.addWidget(self.image_slider, 1)
        self.next_button = QtWidgets.QPushButton(">")
        self.next_button.setToolTip("Next image")
        self.next_button.clicked.connect(lambda: self.image_slider.setValue(self.image_slider.value() + 1))
        navigation_layout.addWidget(self.next_button)
        self.set_key_button = QtWidgets.QPushButton("Set key")
        self.set_key_button.setToolTip("Mark the current image with a red line on the slider")
        self.set_key_button.clicked.connect(self.set_current_image_key)
        navigation_layout.addWidget(self.set_key_button)
        self.next_key_button = QtWidgets.QPushButton(">>")
        self.next_key_button.setToolTip("Jump to the next key or the end of the sequence")
        self.next_key_button.clicked.connect(lambda: self.jump_to_key(1))
        navigation_layout.addWidget(self.next_key_button)
        for navigation_button in (self.previous_key_button, self.previous_button,
                                  self.next_button, self.next_key_button):
            navigation_button.setFixedWidth(32)
        self.image_counter_label = QtWidgets.QLabel("0 / 0")
        navigation_layout.addWidget(self.image_counter_label)
        self.refresh_button = QtWidgets.QPushButton("Refresh folders")
        self.refresh_button.clicked.connect(self.refresh_images)
        navigation_layout.addWidget(self.refresh_button)
        image_layout.addLayout(navigation_layout)
        self.image_path_label = QtWidgets.QLabel()
        self.image_path_label.setWordWrap(True)
        self.image_path_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        image_layout.addWidget(self.image_path_label)

        display_layout = QtWidgets.QHBoxLayout()
        self.zoom_combo = QtWidgets.QComboBox()
        self.custom_zoom_index = None
        for label, scale in (("Fit to window", None), ("25%", .25), ("50%", .5), ("100%", 1.0), ("200%", 2.0)):
            self.zoom_combo.addItem(label, scale)
        self.zoom_combo.currentIndexChanged.connect(self.update_display_image)
        display_layout.addWidget(self.zoom_combo)
        self.board_mask_checkbox = QtWidgets.QCheckBox("Board mask")
        self.board_mask_checkbox.setChecked(display_settings.get("mask_enabled") is True)
        self.board_mask_checkbox.toggled.connect(self.queue_render)
        display_layout.addWidget(self.board_mask_checkbox)
        display_layout.addStretch()
        image_layout.addLayout(display_layout)
        self.image_scroll = QtWidgets.QScrollArea()
        self.image_scroll.setAlignment(QtCore.Qt.AlignCenter)
        self.image_scroll.setWidgetResizable(True)
        self.image_label = QtWidgets.QLabel("No image selected")
        self.image_label.setAlignment(QtCore.Qt.AlignCenter)
        self.image_label.setWordWrap(True)
        self.image_label.setMinimumSize(1, 1)
        self.image_label.setStyleSheet("background: #202020; color: white;")
        self.image_scroll.setWidget(self.image_label)
        self.image_scroll.viewport().installEventFilter(self)
        image_layout.addWidget(self.image_scroll, 1)
        self.preview_status_label = QtWidgets.QLabel()
        self.preview_status_label.setWordWrap(True)
        image_layout.addWidget(self.preview_status_label)
        splitter.addWidget(image_panel)

        calibration_panel = QtWidgets.QWidget()
        calibration_panel.setMinimumWidth(420)
        calibration_layout = QtWidgets.QVBoxLayout(calibration_panel)
        calibration_note = QtWidgets.QLabel(
            "Offline piece calibration. These settings are separate from the robot calibration.\n"
            "Each image starts with fresh detections; disappearance tracking has no history here.")
        calibration_note.setWordWrap(True)
        calibration_layout.addWidget(calibration_note)
        self.piece_controls = piece_detection.ControlsDialog(
            piece_settings, self.piece_settings_path, parent=calibration_panel, display_settings=display_settings)
        self.piece_controls.status.setText(settings_message)
        self.piece_controls.settings_changed.connect(self.queue_render)
        self.piece_controls.save_requested.connect(self.save_piece_settings)
        self.piece_controls.reload_requested.connect(self.reload_piece_settings)
        calibration_layout.addWidget(self.piece_controls, 1)
        splitter.addWidget(calibration_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([1000, 480])
        self.shortcuts = []
        for key, callback in (("S", self.save_piece_settings), ("R", self.reload_piece_settings),
                              ("Q", self.close), ("Left", lambda: self.jump_to_key(-1)),
                              ("Right", lambda: self.jump_to_key(1))):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(callback)
            self.shortcuts.append(shortcut)
        for key, factor in (("Ctrl++", 1.1), ("Ctrl+=", 1.1), ("Ctrl+-", 1 / 1.1)):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.activated.connect(lambda factor=factor: self.zoom_image(factor))
            self.shortcuts.append(shortcut)
        self.resize(*window_size)
        for key, restore in (("window_geometry", self.restoreGeometry),
                             ("splitter_state", self.preview_splitter.restoreState)):
            saved_geometry = self.saved_preview_settings.get(key)
            if isinstance(saved_geometry, str):
                try:
                    restore(QtCore.QByteArray.fromBase64(saved_geometry.encode("ascii")))
                except UnicodeError:
                    print(f"Cannot restore {key} from {self.preview_settings_path}", file=sys.stderr)
        self.set_zoom_scale(self.saved_zoom_scale)
        self.refresh_images()

    def load_view_settings(self):
        window_size = [1500, 950]
        try:
            zoom_scale = self.saved_preview_settings.get("zoom_scale", self.saved_preview_settings.get("image_scale"))
            if zoom_scale is not None:
                zoom_scale = float(zoom_scale)
                if not math.isfinite(zoom_scale) or not 0.1 <= zoom_scale <= 4.0:
                    raise ValueError("Invalid image scale")
            scroll_position_px = [max(0, int(position)) for position in self.saved_preview_settings.get("scroll_position", [0, 0])]
            saved_window_size = [int(size) for size in self.saved_preview_settings.get("window_size", window_size)]
            if len(scroll_position_px) != 2 or len(saved_window_size) != 2 or min(saved_window_size) <= 0:
                raise ValueError("Invalid scroll position or window size")
            self.saved_zoom_scale = zoom_scale
            self.pending_scroll_position_px = scroll_position_px
            window_size = saved_window_size
        except (ValueError, TypeError, OverflowError) as error:
            print(f"Cannot restore ML view settings: {error}", file=sys.stderr)
        return window_size

    def showEvent(self, event):
        super().showEvent(event)
        self.update_display_image()

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.Resize and watched is self.image_scroll.viewport():
            self.update_display_image()
        return super().eventFilter(watched, event)

    def refresh_images(self):
        self.image_load_timer.stop()
        self.render_timer.stop()
        try:
            image_paths = discover_first_images(self.image_directory)
        except OSError as error:
            self.statusBar().showMessage(f"Cannot scan training folders: {error}")
        else:  # Reuse the selected folder when new recordings are discovered.
            self.image_paths = image_paths
            selected_index = image_paths.index(self.selected_image_path) if self.selected_image_path in image_paths else 0
            self.image_slider.blockSignals(True)
            self.image_slider.setRange(0, max(0, len(image_paths) - 1))
            self.image_slider.setValue(selected_index)
            self.image_slider.setEnabled(bool(image_paths))
            self.image_slider.blockSignals(False)
            self.update_key_markers()
            self.load_selected_image()

    def update_key_markers(self):
        self.image_slider.set_key_image_indices(
            image_index for image_index, image_path in enumerate(self.image_paths)
            if image_path in self.key_image_paths)

    def set_current_image_key(self):
        if self.image_paths:
            self.key_image_paths.add(self.image_paths[self.image_slider.value()])
            self.update_key_markers()

    def jump_to_key(self, direction):
        if self.image_paths:
            selected_index = self.image_slider.value()
            if direction > 0:
                next_key_indices = [image_index for image_index in self.image_slider.key_image_indices
                                    if image_index > selected_index]
                destination_index = min(next_key_indices, default=len(self.image_paths) - 1)
            else:  # Backward navigation skips the current key and falls back to the first image.
                previous_key_indices = [image_index for image_index in self.image_slider.key_image_indices
                                        if image_index < selected_index]
                destination_index = max(previous_key_indices, default=0)
            self.image_slider.setValue(destination_index)

    def update_navigation_controls(self):
        selected_index = self.image_slider.value()
        can_select_previous_image = bool(self.image_paths) and selected_index > 0
        can_select_next_image = bool(self.image_paths) and selected_index + 1 < len(self.image_paths)
        self.previous_button.setEnabled(can_select_previous_image)
        self.previous_key_button.setEnabled(can_select_previous_image)
        self.next_button.setEnabled(can_select_next_image)
        self.next_key_button.setEnabled(can_select_next_image)
        self.set_key_button.setEnabled(bool(self.image_paths))

    def queue_image_load(self):
        self.update_navigation_controls()
        self.render_timer.stop()
        if self.image_slider.isSliderDown():
            if not self.image_load_timer.isActive():
                self.image_load_timer.start(0)
        else:  # Buttons and keyboard navigation retain the calibrated preview.
            self.image_load_timer.start(70)

    def begin_image_browse(self):
        self.image_load_timer.stop()
        self.render_timer.stop()
        self.load_selected_image()

    def finish_image_browse(self):
        self.image_load_timer.stop()
        self.render_timer.stop()
        self.load_selected_image()

    def queue_render(self):
        if not self.image_slider.isSliderDown():
            self.render_timer.start()

    def load_selected_image(self):
        self.render_timer.stop()
        self.remember_scroll_position()
        self.frame = None
        self.board_mapping = None
        self.detection_region = None
        self.matches = []
        self.detected_pieces = []
        self.preview_pixmap = None
        self.image_label.clear()
        selected_index = self.image_slider.value()
        self.update_navigation_controls()
        self.image_counter_label.setText(f"{selected_index + 1 if self.image_paths else 0} / {len(self.image_paths)}")
        if self.image_paths:
            self.selected_image_path = self.image_paths[selected_index]
            self.image_path_label.setText(str(self.selected_image_path))
            try:
                self.frame = cv2.imread(str(self.selected_image_path), cv2.IMREAD_COLOR)
                if self.frame is None:
                    raise ValueError(f"Cannot decode image: {self.selected_image_path}")
                if self.image_slider.isSliderDown():
                    self.show_raw_preview()
                else:  # Board mapping and piece calibration run after browsing finishes.
                    self.matches = board_detection.detect_markers(self.frame, self.detectors)
                    self.board_mapping = self.mapper.map_to_frame(self.matches)
                    if has_value(self.board_mapping):
                        self.detection_region = numpy.zeros(self.frame.shape[:2], dtype=numpy.uint8)
                        cv2.fillConvexPoly(self.detection_region, numpy.asarray(self.board_mapping[1]).round().astype(numpy.int32), 255)
                        for _name, _marker_id, corners in self.matches:
                            cv2.fillConvexPoly(self.detection_region, corners.reshape(-1, 2).round().astype(numpy.int32), 0)
                    self.render_preview()
            except (OSError, ValueError, RuntimeError, cv2.error) as error:
                self.frame = None
                self.image_label.setText("Image could not be processed")
                self.preview_status_label.setText(str(error))
                self.statusBar().showMessage(str(error))
        else:  # Empty or not-yet-created recording roots remain refreshable.
            self.selected_image_path = None
            self.image_path_label.setText(str(self.image_directory))
            self.image_label.setText("No training images found. Record a dice roll, then choose Refresh folders.")
            self.preview_status_label.setText("The viewer uses the first available image in each recording folder.")
            self.statusBar().showMessage("No training images found.")

    def render_preview(self):
        if self.image_slider.isSliderDown():
            self.show_raw_preview()
        elif has_value(self.frame):
            try:
                preview = self.frame.copy()
                self.detected_pieces = []
                if has_value(self.board_mapping):
                    display_settings = self.piece_controls.display_settings()
                    detected_preview, self.detected_pieces, contour_count, axis_count = piece_detection.detection_preview(
                        self.frame, self.piece_controls.settings()["colors"], region=self.detection_region,
                        field_centers_px=self.board_mapping[0], display_elements=display_settings["display_elements"],
                        enabled_colors=display_settings["enabled_colors"], blend_percents=display_settings["blend_percents"])
                    preview[self.detection_region != 0] = detected_preview[self.detection_region != 0]
                    if display_settings["display_elements"]["tracked_base_centers"]:
                        for color, _contour, center in self.detected_pieces:
                            center_px = tuple(int(round(coordinate)) for coordinate in center)
                            cv2.circle(preview, center_px, 9, (0, 0, 0), 4, cv2.LINE_AA)
                            cv2.circle(preview, center_px, 9, piece_detection.COLOR_BGR[color], 2, cv2.LINE_AA)
                    if self.board_mask_checkbox.isChecked():
                        preview = camera_mapping.mask_rectangle(preview, self.board_mapping[1])
                    counts = {color: sum(piece[0] == color for piece in self.detected_pieces) for color in piece_detection.COLORS}
                    color_counts_text = " | ".join(f"{color.title()}: {count}" for color, count in counts.items())
                    preview_status = (f"{len(self.detected_pieces)} pieces | {color_counts_text} | "
                                      f"{contour_count} contours | {axis_count} axes | {len(self.matches)} ArUco markers")
                else:  # Detection needs the same board mapping as the calibration tool.
                    preview_status = "Board mapping unavailable. Piece detection needs visible saved ArUco markers."
                image_height_px, image_width_px = preview.shape[:2]
                self.show_frame(preview)
                self.preview_status_label.setText(preview_status)
                self.statusBar().showMessage(f"Full-resolution calibration: {image_width_px} × {image_height_px}")
            except (ValueError, RuntimeError, cv2.error) as error:
                self.preview_status_label.setText(f"Calibration preview failed: {error}")
                self.statusBar().showMessage(str(error))

    def show_raw_preview(self):
        if has_value(self.frame):
            self.show_frame(self.frame)
            self.preview_status_label.setText("Browsing images — release the slider to calibrate.")
            self.statusBar().showMessage(f"Raw image: {self.frame.shape[1]} × {self.frame.shape[0]}")

    def show_frame(self, frame):
        image_height_px, image_width_px = frame.shape[:2]
        preview_image = QtGui.QImage(frame.data, image_width_px, image_height_px,
                                    frame.strides[0], QtGui.QImage.Format_BGR888).copy()
        self.preview_pixmap = QtGui.QPixmap.fromImage(preview_image)
        self.update_display_image()

    def update_display_image(self):
        if has_value(self.preview_pixmap):
            self.remember_scroll_position()
            image_scale = self.zoom_combo.currentData()
            if image_scale is None:
                self.image_scroll.setWidgetResizable(True)
                target_size_px = self.image_scroll.viewport().size()
            else:  # A fixed zoom preserves pixel detail and enables scrolling.
                self.image_scroll.setWidgetResizable(False)
                target_size_px = QtCore.QSize(max(1, round(self.preview_pixmap.width() * image_scale)),
                                              max(1, round(self.preview_pixmap.height() * image_scale)))
                self.image_label.resize(target_size_px)
            self.image_label.setPixmap(self.preview_pixmap.scaled(
                target_size_px, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
            if self.isVisible():
                self.scroll_restore_timer.start(0)

    def set_zoom_scale(self, image_scale):
        self.zoom_combo.blockSignals(True)
        selected_index = 0 if image_scale is None else self.zoom_combo.findData(image_scale)
        if selected_index < 0:
            zoom_label = f"{image_scale * 100:.1f}%"
            if self.custom_zoom_index is None:
                self.custom_zoom_index = self.zoom_combo.count()
                self.zoom_combo.addItem(zoom_label, image_scale)
            else:  # Keyboard zoom reuses one custom entry alongside the presets.
                self.zoom_combo.setItemText(self.custom_zoom_index, zoom_label)
                self.zoom_combo.setItemData(self.custom_zoom_index, image_scale)
            selected_index = self.custom_zoom_index
        self.zoom_combo.setCurrentIndex(selected_index)
        self.zoom_combo.blockSignals(False)
        self.update_display_image()

    def current_image_scale(self):
        image_scale = self.zoom_combo.currentData()
        if image_scale is None:
            displayed_pixmap = self.image_label.pixmap()
            if has_value(self.preview_pixmap) and has_value(displayed_pixmap) and not displayed_pixmap.isNull():
                image_scale = displayed_pixmap.width() / self.preview_pixmap.width()
            else:  # Fit mode has no displayed scale until an image is loaded.
                image_scale = 1.0
        return image_scale

    def zoom_image(self, factor):
        self.set_zoom_scale(min(4.0, max(0.1, self.current_image_scale() * factor)))

    def remember_scroll_position(self):
        if self.pending_scroll_position_px is None:
            self.pending_scroll_position_px = [self.image_scroll.horizontalScrollBar().value(),
                                               self.image_scroll.verticalScrollBar().value()]

    def restore_scroll_position(self):
        if self.isVisible() and has_value(self.preview_pixmap) and has_value(self.pending_scroll_position_px):
            self.image_scroll.horizontalScrollBar().setValue(self.pending_scroll_position_px[0])
            self.image_scroll.verticalScrollBar().setValue(self.pending_scroll_position_px[1])
            self.pending_scroll_position_px = None


    def save_piece_settings(self):
        try:
            piece_detection.save_settings(self.piece_settings_path, self.piece_controls.settings())
        except (OSError, ValueError) as error:
            self.piece_controls.status.setText(f"Could not save local piece settings: {error}")
        else:  # Only this app's calibration snapshot is saved.
            self.piece_controls.status.setText("Saved local color and algorithm settings for all four colors.")

    def reload_piece_settings(self):
        try:
            piece_settings = piece_detection.load_settings(self.piece_settings_path)
        except (OSError, ValueError) as error:
            self.piece_controls.status.setText(f"Could not reload local piece settings: {error}")
        else:  # Reload updates all controls and schedules a fresh preview.
            self.piece_controls.apply_settings(piece_settings)
            self.piece_controls.status.setText("Reloaded local color and algorithm settings for all four colors.")

    def closeEvent(self, event):
        self.image_load_timer.stop()
        self.render_timer.stop()
        self.scroll_restore_timer.stop()
        self.saved_preview_settings["image_scale"] = self.current_image_scale()
        self.saved_preview_settings["zoom_scale"] = self.zoom_combo.currentData()
        self.saved_preview_settings["window_size"] = [self.width(), self.height()]
        self.saved_preview_settings["window_geometry"] = bytes(self.saveGeometry().toBase64()).decode("ascii")
        self.saved_preview_settings["splitter_state"] = bytes(self.preview_splitter.saveState().toBase64()).decode("ascii")
        self.saved_preview_settings["key_image_paths"] = sorted(str(image_path) for image_path in self.key_image_paths)
        self.remember_scroll_position()
        self.saved_preview_settings["scroll_position"] = self.pending_scroll_position_px
        self.saved_preview_settings["display_state"] = {
            **self.saved_preview_settings.get("display_state", {}),
            **self.piece_controls.display_settings(), "mask_enabled": self.board_mask_checkbox.isChecked()}
        temporary_path = self.preview_settings_path.with_name(self.preview_settings_path.name + ".tmp")
        try:
            temporary_path.write_text(json.dumps(self.saved_preview_settings, indent=2) + "\n", encoding="utf-8")
            temporary_path.replace(self.preview_settings_path)
        except (OSError, ValueError) as error:
            print(f"Could not save ML display settings: {error}", file=sys.stderr)
        finally:
            temporary_path.unlink(missing_ok=True)
        super().closeEvent(event)


def main():
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("image_directory", nargs="?", type=pathlib.Path, default=IMAGE_DIRECTORY)
    arguments = argument_parser.parse_args()
    application = create_application()
    window = MLWindow(arguments.image_directory)
    window.show()
    return application.exec_()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
