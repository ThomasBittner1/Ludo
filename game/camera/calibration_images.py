"""Choose calibration inputs and drive the normal tools from saved still images."""

import pathlib
import time

import cv2
from PyQt5 import QtWidgets

import camera.image_sequence_browser
import camera.frame_crop


def choose_input_mode(camera_label):
    dialog = QtWidgets.QMessageBox()
    dialog.setWindowTitle(f"{camera_label} calibration source")
    dialog.setText("What would you like to calibrate with?")
    dialog.setInformativeText(
        f"Saved images come from recorded_camera_samples/clear_{camera_label.lower()}_images.\n"
        "Choose one image per recorded sequence, or browse every saved image.")
    modes_by_button = {
        dialog.addButton("Live camera", QtWidgets.QMessageBox.AcceptRole): "live",
        dialog.addButton("First image from each sequence", QtWidgets.QMessageBox.ActionRole): "first",
        dialog.addButton("All saved images", QtWidgets.QMessageBox.ActionRole): "all",
    }
    dialog.addButton(QtWidgets.QMessageBox.Cancel)
    dialog.exec_()
    return modes_by_button.get(dialog.clickedButton())


class SavedImageSource:
    play_from_recording = False

    def latest(self, *, after_sequence=0):
        return None


class ImageCalibrationControls:
    """Keep calibration and zoom controls while browsing independent still images."""

    def __init__(self, *args, image_directory, first_images_only=True, **kwargs):
        self.image_sequence_prepared = False
        self.browsing_images = False
        self.cached_image_signature = None
        self.cached_image_result = None
        super().__init__(*args, **kwargs)
        self.paused = True
        self.motion_safety_controls.hide()
        self.motion_safety_controls.update_timer.stop()
        self.offset_controls.setEnabled(False)
        if hasattr(self, "startup_state"):
            self.startup_state = "preview"
            self.robot_message = "Saved images: robot movement is unavailable."
        for menu_action in self.menuBar().actions():
            if menu_action.text() == "&Actions":
                for action in menu_action.menu().actions():
                    action.setEnabled(False)
        self.image_browser = camera.image_sequence_browser.ImageSequenceBrowser(
            image_directory, first_images_only=first_images_only,
            saved_state=self.saved_settings.get("image_browser", {}), parent=self)
        self.image_browser.selection_changed.connect(self.select_saved_image)
        self.image_browser.error_occurred.connect(self.statusBar().showMessage)
        self.controls_layout.insertWidget(0, self.image_browser)
        self.image_sequence_prepared = True
        self.statusBar().showMessage("Saved images: choose an image to calibrate.")

    def update_robot_controls(self):
        """Still-image calibration never starts robot initialization or movement."""

    def tick(self):
        if (self.image_sequence_prepared and not self.browsing_images
                and self.frame is not None and self.preview_dirty):
            # A selected still is current input, even after a long pause between edits.
            self.process_frame(self.frame, self.sequence, time.monotonic())
            if hasattr(self, "tracking_status") and not self.preview_dirty:
                self.statusBar().showMessage(f"Saved image | {self.tracking_status}")

    def select_saved_image(self, image_path, browsing):
        self.browsing_images = browsing
        self.frame = None
        self._preview_frame = None
        self.reset_image_detection()
        if image_path is not None:
            try:
                selected_frame, saved_crop_geometry = self.load_saved_image(image_path)
                if saved_crop_geometry is not None:
                    self.frame_crop.restore(saved_crop_geometry)
                self.frame = selected_frame
                self.sequence += 1
                self.frame_received_timestamp = time.monotonic()
                if browsing:
                    self.preview_dirty = False
                    self.show_frame(self.frame)
                    self.statusBar().showMessage("Browsing images — release the slider to calibrate.")
                else:  # Analyze the final selected image once after a drag or navigation step.
                    self.process_frame(self.frame, self.sequence, self.frame_received_timestamp, reset_detection=True)
            except (OSError, ValueError, RuntimeError, cv2.error) as error:
                self.frame = None
                self.image.clear()
                self.image.setText("Image could not be processed")
                self.statusBar().showMessage(str(error))
        else:  # An empty recording root remains refreshable.
            self.cached_image_signature = None
            self.cached_image_result = None
            self.image.clear()
            self.image.setText("No saved images found. Record a game sequence, then choose Refresh folders.")
            self.statusBar().showMessage("No saved images found.")

    def load_saved_image(self, image_path):
        """Reuse the last raw image while invalidating changes to pixels or crop metadata."""
        image_path = pathlib.Path(image_path)
        image_status = image_path.stat()
        metadata_path = image_path.with_suffix(".crop.json")
        if not metadata_path.exists():
            metadata_path = image_path.parent / "crop.json"
        metadata_timestamp = metadata_path.stat().st_mtime_ns if metadata_path.exists() else None
        image_signature = (image_path, image_status.st_mtime_ns, image_status.st_size,
                           metadata_path, metadata_timestamp)
        if image_signature == self.cached_image_signature:
            image_result = self.cached_image_result
        else:  # A new or modified image must be decoded with its current crop geometry.
            image_result = camera.frame_crop.load_image(image_path)
            self.cached_image_signature = image_signature
            self.cached_image_result = image_result
        return image_result

    def reset_image_detection(self):
        self.frame_crop.reset()
        self.reset_frame_processing()

    def show_frame(self, frame):
        if self.saved_scroll_position is None:
            self.saved_scroll_position = [self.scroll.horizontalScrollBar().value(),
                                          self.scroll.verticalScrollBar().value()]
        super().show_frame(frame)

    def show_context_menu(self, *arguments):
        image_position, global_position = arguments[-2:]
        if hasattr(self.image, "marker_at"):
            marker = self.image.marker_at(image_position)
        else:  # Dice offset markers are held by the calibration window.
            marker = self.offset_marker_at(image_position)
        self.menu_open = True
        try:
            menu = QtWidgets.QMenu(self)
            delete_action = menu.addAction("Delete marker") if marker is not None else None
            menu.addAction("Saved image — robot movement unavailable").setEnabled(False)
            selected_action = menu.exec_(global_position)
            if delete_action is not None and selected_action == delete_action:
                self.delete_marker(marker)
        finally:
            self.menu_open = False

    def closeEvent(self, event):
        self.image_browser.stop_browse_preview()
        self.cached_image_signature = None
        self.cached_image_result = None
        self.settings_to_save["image_browser"] = self.image_browser.settings()
        super().closeEvent(event)

