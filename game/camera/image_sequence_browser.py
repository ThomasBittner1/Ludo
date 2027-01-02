"""Shared saved-image discovery and key-marker navigation for calibration tools."""

import pathlib

from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def image_sequence_sort_key(image_path):
    frame_suffix = image_path.stem.rsplit("_", 1)[-1]
    if frame_suffix.isdigit():
        sort_key = (0, int(frame_suffix), image_path.name)
    else:  # Older or manually supplied image names use filename order.
        sort_key = (1, 0, image_path.name)
    return sort_key


def discover_images(image_directory, *, first_images_only=True):
    image_paths = []
    image_directory = pathlib.Path(image_directory)
    if image_directory.is_dir():
        for recording_directory in sorted(path for path in image_directory.iterdir() if path.is_dir()):
            candidates = sorted(
                (path for path in recording_directory.iterdir()
                 if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                 and not path.name.lower().endswith(".tmp.png")),
                key=image_sequence_sort_key)
            if first_images_only:
                first_image_path = recording_directory / f"{recording_directory.name}_0.png"
                if first_image_path in candidates:
                    image_paths.append(first_image_path)
                elif candidates:
                    image_paths.append(candidates[0])
            else:  # Every image remains ordered within its timestamped recording folder.
                image_paths.extend(candidates)
    return image_paths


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


class ImageSequenceBrowser(QtWidgets.QWidget):
    selection_changed = QtCore.pyqtSignal(object, bool)
    error_occurred = QtCore.pyqtSignal(str)

    def __init__(self, image_directory, *, first_images_only=True, saved_state=None, parent=None):
        super().__init__(parent)
        self.image_directory = pathlib.Path(image_directory).expanduser().resolve()
        self.first_images_only = first_images_only
        self.image_paths = []
        self.browse_preview_timer = QtCore.QTimer(self)
        self.browse_preview_timer.setSingleShot(True)
        self.browse_preview_timer.setInterval(33)
        self.browse_preview_timer.timeout.connect(self.emit_selection)
        saved_state = saved_state if isinstance(saved_state, dict) else {}
        saved_keys = saved_state.get("key_image_paths", [])
        self.key_image_paths = {pathlib.Path(path) for path in saved_keys if isinstance(path, str)} if isinstance(saved_keys, list) else set()
        saved_selected_path = saved_state.get("selected_image_path")
        self.saved_selected_image_path = pathlib.Path(saved_selected_path) if isinstance(saved_selected_path, str) else None
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        navigation_layout = QtWidgets.QHBoxLayout()
        self.previous_key_button = QtWidgets.QPushButton("<<")
        self.previous_key_button.setToolTip("Previous key, or the first image (B)")
        self.previous_key_button.clicked.connect(lambda: self.jump_to_key(-1))
        navigation_layout.addWidget(self.previous_key_button)
        self.previous_button = QtWidgets.QPushButton("<")
        self.previous_button.setToolTip("Previous image (Left)")
        self.previous_button.clicked.connect(lambda: self.image_slider.setValue(self.image_slider.value() - 1))
        navigation_layout.addWidget(self.previous_button)
        self.image_slider = KeyImageSlider()
        self.image_slider.valueChanged.connect(self.selection_value_changed)
        self.image_slider.sliderPressed.connect(self.emit_selection)
        self.image_slider.sliderReleased.connect(self.emit_selection)
        navigation_layout.addWidget(self.image_slider, 1)
        self.next_button = QtWidgets.QPushButton(">")
        self.next_button.setToolTip("Next image (Right)")
        self.next_button.clicked.connect(lambda: self.image_slider.setValue(self.image_slider.value() + 1))
        navigation_layout.addWidget(self.next_button)
        self.set_key_button = QtWidgets.QPushButton("Set key")
        self.set_key_button.setToolTip("Mark the current image with a red line (K)")
        self.set_key_button.clicked.connect(self.set_current_image_key)
        navigation_layout.addWidget(self.set_key_button)
        self.next_key_button = QtWidgets.QPushButton(">>")
        self.next_key_button.setToolTip("Next key, or the last image (N)")
        self.next_key_button.clicked.connect(lambda: self.jump_to_key(1))
        navigation_layout.addWidget(self.next_key_button)
        for button in (self.previous_key_button, self.previous_button, self.next_button, self.next_key_button):
            button.setFixedWidth(32)
        self.image_counter_label = QtWidgets.QLabel("0 / 0")
        navigation_layout.addWidget(self.image_counter_label)
        self.refresh_button = QtWidgets.QPushButton("Refresh folders")
        self.refresh_button.clicked.connect(self.refresh_images)
        navigation_layout.addWidget(self.refresh_button)
        layout.addLayout(navigation_layout)
        key_controls_layout = QtWidgets.QHBoxLayout()
        self.delete_current_key_button = QtWidgets.QPushButton("Delete current key")
        self.delete_current_key_button.clicked.connect(self.delete_current_image_key)
        key_controls_layout.addWidget(self.delete_current_key_button)
        self.delete_all_keys_button = QtWidgets.QPushButton("Delete all keys")
        self.delete_all_keys_button.clicked.connect(self.delete_all_image_keys)
        key_controls_layout.addWidget(self.delete_all_keys_button)
        key_controls_layout.addStretch()
        layout.addLayout(key_controls_layout)
        self.image_path_label = QtWidgets.QLabel()
        self.image_path_label.setWordWrap(True)
        self.image_path_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(self.image_path_label)
        self.shortcuts = []
        shortcut_parent = parent if parent is not None else self
        for key, callback in (("Left", self.previous_button.click), ("Right", self.next_button.click),
                              ("B", self.previous_key_button.click), ("N", self.next_key_button.click),
                              ("K", self.set_key_button.click)):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), shortcut_parent)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(callback)
            self.shortcuts.append(shortcut)
        QtWidgets.QApplication.instance().focusChanged.connect(self.update_keyboard_shortcuts)
        self.update_navigation_controls()
        # Consumers can connect selection_changed before discovery selects the first image.
        QtCore.QTimer.singleShot(0, self.refresh_images)

    def current_image_path(self):
        image_path = self.image_paths[self.image_slider.value()] if self.image_paths else None
        return image_path

    def refresh_images(self):
        self.stop_browse_preview()
        selected_image_path = self.current_image_path() or self.saved_selected_image_path
        try:
            image_paths = discover_images(self.image_directory, first_images_only=self.first_images_only)
        except OSError as error:
            self.image_path_label.setText(f"Cannot scan image folders: {error}")
            self.error_occurred.emit(str(error))
        else:  # Keep the current image when newly recorded folders are discovered.
            self.image_paths = image_paths
            selected_index = image_paths.index(selected_image_path) if selected_image_path in image_paths else 0
            self.image_slider.blockSignals(True)
            self.image_slider.setRange(0, max(0, len(image_paths) - 1))
            self.image_slider.setValue(selected_index)
            self.image_slider.setEnabled(bool(image_paths))
            self.image_slider.blockSignals(False)
            self.update_key_markers()
            self.emit_selection()

    def selection_value_changed(self):
        if self.image_slider.isSliderDown():
            self.update_navigation_controls()
            if not self.browse_preview_timer.isActive():
                self.browse_preview_timer.start()
        else:  # Keyboard and button navigation analyzes the selected image immediately.
            self.emit_selection()

    def emit_selection(self):
        self.stop_browse_preview()
        self.update_navigation_controls()
        self.selection_changed.emit(self.current_image_path(), self.image_slider.isSliderDown())

    def stop_browse_preview(self):
        self.browse_preview_timer.stop()

    def closeEvent(self, event):
        self.stop_browse_preview()
        super().closeEvent(event)

    def update_navigation_controls(self):
        selected_index = self.image_slider.value()
        image_path = self.current_image_path()
        self.previous_button.setEnabled(bool(self.image_paths) and selected_index > 0)
        self.previous_key_button.setEnabled(self.previous_button.isEnabled())
        self.next_button.setEnabled(bool(self.image_paths) and selected_index + 1 < len(self.image_paths))
        self.next_key_button.setEnabled(self.next_button.isEnabled())
        self.set_key_button.setEnabled(bool(self.image_paths))
        self.delete_current_key_button.setEnabled(image_path in self.key_image_paths)
        self.delete_all_keys_button.setEnabled(bool(self.key_image_paths))
        self.image_counter_label.setText(f"{selected_index + 1 if self.image_paths else 0} / {len(self.image_paths)}")
        if image_path is not None:
            self.image_path_label.setText(str(image_path))
        else:  # An empty root remains refreshable while new recordings are created.
            self.image_path_label.setText(f"No saved images found in {self.image_directory}. Choose Refresh folders after recording.")

    def update_key_markers(self):
        self.image_slider.set_key_image_indices(
            image_index for image_index, image_path in enumerate(self.image_paths)
            if image_path in self.key_image_paths)
        self.update_navigation_controls()

    def set_current_image_key(self):
        image_path = self.current_image_path()
        if image_path is not None:
            self.key_image_paths.add(image_path)
            self.update_key_markers()

    def delete_current_image_key(self):
        self.key_image_paths.discard(self.current_image_path())
        self.update_key_markers()

    def delete_all_image_keys(self):
        self.key_image_paths.clear()
        self.update_key_markers()

    def jump_to_key(self, direction):
        if self.image_paths:
            selected_index = self.image_slider.value()
            if direction > 0:
                following_keys = [index for index in self.image_slider.key_image_indices if index > selected_index]
                destination_index = min(following_keys, default=len(self.image_paths) - 1)
            else:  # Backward navigation falls back to the first image.
                preceding_keys = [index for index in self.image_slider.key_image_indices if index < selected_index]
                destination_index = max(preceding_keys, default=0)
            self.image_slider.setValue(destination_index)

    def update_keyboard_shortcuts(self, *_arguments):
        focused_widget = QtWidgets.QApplication.focusWidget()
        editing_text = isinstance(focused_widget, (QtWidgets.QLineEdit, QtWidgets.QTextEdit,
                                                   QtWidgets.QPlainTextEdit, QtWidgets.QAbstractSpinBox))
        for shortcut in self.shortcuts:
            shortcut.setEnabled(not editing_text)

    def settings(self):
        selected_image_path = self.current_image_path()
        return {"key_image_paths": sorted(str(path) for path in self.key_image_paths),
                "selected_image_path": str(selected_image_path) if selected_image_path is not None else None}
