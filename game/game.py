"""Display board observations and provide the UI for the game controller.

Run: python game/game.py
"""

import logging
import pathlib
import sys
import time

import cv2
import numpy
import scipy.optimize
from PyQt5 import QtCore
from PyQt5 import QtWidgets

import camera.board_window
import camera.dice_window
import helpers
import game_controller
from helpers import has_no_value
from helpers import has_value
import monitor
import camera.preview_dialog
import monitoring.recording_paths
import robot.robot_client
import camera.piece_detection
import monitoring.source_video

# Share the standalone LCD transport and background worker with the game.
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "arduino_lcd"))
import lcd_worker


BOARD_WINDOW_SETTINGS_JSON = pathlib.Path(__file__).resolve().parent / "config" / "ui" / "game_board.json"
DICE_WINDOW_SETTINGS_JSON = pathlib.Path(__file__).resolve().parent / "config" / "ui" / "game_dice.json"
MODEL_CIRCLE_RADIUS_PX = 4.5


class GameWindow(camera.board_window.BoardWindow):
    def __init__(self, source, sender, *, dice_window, **kwargs):
        self.show_model = True
        self.dice_window = dice_window
        self.controller = game_controller.GameController(
            sender, self, field_positions=camera.board_window.FIELD_POSITIONS,
            prepare_piece_move=self.piece_move_parameters,
            max_observation_age_seconds=camera.preview_dialog.MAX_FRAME_AGE_SECONDS)
        super().__init__(source, sender, **kwargs)
        self.service_log_window = QtWidgets.QDialog(self)
        self.service_log_window.setWindowTitle("Service log")
        self.service_log_window.setAttribute(QtCore.Qt.WA_QuitOnClose, False)
        self.service_log_window.resize(1000, 550)
        self.service_log_text = QtWidgets.QPlainTextEdit()
        self.service_log_text.setReadOnly(True)
        log_layout = QtWidgets.QVBoxLayout(self.service_log_window)
        log_layout.addWidget(self.service_log_text)
        self.last_service_log_entry = None
        self.statusBar().messageChanged.connect(self.on_status_message_changed)
        self.show_status_message(self.statusBar().currentMessage())
        self.lcd_display = lcd_worker.LcdWorker(self, rows=("", "Waiting to start"))
        self.lcd_display.message.connect(lambda message: logging.info("LCD: %s", message))
        self.lcd_display.start()
        self.winner_announcement_timer = QtCore.QTimer(self)
        self.winner_announcement_timer.setSingleShot(True)
        self.winner_announcement_timer.setTimerType(QtCore.Qt.PreciseTimer)
        self.winner_announcement_timer.setInterval(2000)
        self.winner_announcement_timer.timeout.connect(self.controller.finish_winner_announcement)
        self.set_game_state(self.controller.state.value)
        session_log_path = monitor.create_recording_path()
        self.session_log_recorder = monitor.SessionLogRecorder(session_log_path, self)
        self.monitor_window = monitor.MonitorWindow(
            session_log_path, live=True,
            recording_start_timestamp=self.session_log_recorder.recording_start_timestamp)
        self.monitor_window.video_panel.recording_failed.connect(self.append_service_message)
        self.session_log_recorder.recording_failed.connect(self.monitor_window.show_recording_error)
        self.session_log_recorder.recording_failed.connect(self.append_service_message)
        self.session_log_recorder.start()
        self.dice_roll_image_recorder = None
        self.piece_move_image_recorder = None
        self.source_recorders = [
            monitoring.source_video.SourceVideoRecorder(
                session_log_path, self.session_log_recorder.recording_start_timestamp,
                self.source.capture, "board", self),
            monitoring.source_video.SourceVideoRecorder(
                session_log_path, self.session_log_recorder.recording_start_timestamp,
                self.dice_window.source.capture, "dice", self),
        ]
        for recorder in self.source_recorders:
            recorder.message.connect(self.append_service_message)
            recorder.failed.connect(self.append_service_message)
            recorder.failed.connect(self.monitor_window.show_video_recording_error)
            recorder.start()
        self.append_service_message(f"Recording game session log to {session_log_path}.")
        self.motor_feedback_update_timer = QtCore.QTimer(self)
        self.motor_feedback_update_timer.setInterval(100)
        self.motor_feedback_update_timer.timeout.connect(self.update_motor_feedback)
        self.motor_feedback_update_timer.start()
        self.game_update_timer = QtCore.QTimer(self)
        self.game_update_timer.setInterval(100)
        self.game_update_timer.timeout.connect(self.tick_game)
        self.game_update_timer.start()
        self.refresh_observations()
        self.controller.update_recognition_activity()

    def refresh_observations(self):
        """Supply the controller with the currently usable camera observations."""
        board_observation = None
        if (self.recognition_enabled and has_value(self.frame)
                and helpers.is_timestamp_recent(
                    self.board_observation_received_timestamp, camera.preview_dialog.MAX_FRAME_AGE_SECONDS)):
            projection = self.board_observation.projection
            board_observation = game_controller.BoardCameraObservation(
                pieces=list(self.board_observation.tracked_pieces), sequence=self.observation_sequence,
                received_timestamp=self.board_observation_received_timestamp,
                has_board_pose=(has_value(projection) and has_value(projection.robot_to_camera_pose)),
                piece_last_seen_timestamps={
                    id(track.piece): track.last_seen_timestamp
                    for track in self.piece_tracker.piece_tracks if track.visible})
        dice_observation = None
        dice_window = self.dice_window
        if (dice_window.timer.isActive() and not dice_window.paused
                and dice_window.recognition_enabled and dice_window.recognition_sequence == dice_window.sequence
                and has_value(dice_window.frame) and dice_window.dice_detector.frame is dice_window.frame
                and helpers.is_timestamp_recent(
                    dice_window.recognition_received_timestamp, camera.preview_dialog.MAX_FRAME_AGE_SECONDS)):
            dice_observation = game_controller.DiceCameraObservation(
                sequence=dice_window.recognition_sequence,
                received_timestamp=dice_window.recognition_received_timestamp,
                dice_value=dice_window.dice_detector.filtered_dice_value)
        self.controller.update_observations(
            board_observation, dice_observation, board_paused=self.paused,
            board_preview_running=self.timer.isActive(), dice_paused=dice_window.paused)

    def observed_dice_position(self):
        dice_center_px = self.dice_window.dice_detector.center
        dice_position = None
        if has_value(dice_center_px):
            dice_position = self.dice_window.dice_position(dice_center_px)
        return dice_position

    def reset_dice_tracking(self):
        self.dice_window.dice_detector.reset_tracking()

    def tick(self):
        # Camera updates also run while game sequencing is stopped or awaiting a dialog.
        self.refresh_observations()
        self.controller.update_recognition_activity()
        super().tick()

    def tick_game(self):
        self.refresh_observations()
        if self.controller.sequencing_active:
            self.controller.tick_state_machine()

    def initialize(self):
        self.refresh_observations()
        self.controller.initialize()

    def update_model_from_observation(self):
        self.refresh_observations()
        return self.controller.update_model_from_observation()

    def refresh_model(self):
        if has_value(self._preview_frame):
            self.show_frame(self._preview_frame)

    def current_status_message(self):
        return self.statusBar().currentMessage()

    def set_game_controls_enabled(self, enabled):
        self.initialize_action.setEnabled(enabled)
        self.update_model_action.setEnabled(enabled)

    def set_recognition_activity(self, board_enabled, dice_enabled):
        self.dice_window.synchronize_joint_calibration(self.sender)
        self.set_recognition_enabled(board_enabled)
        self.dice_window.set_recognition_enabled(dice_enabled)

    def update_motor_feedback(self):
        self.controller.synchronize_motion_safety()
        motor_currents_ma = self.sender.motor_current_values()
        motor_temperatures_celsius = self.sender.motor_temperature_values()
        motor_sample = self.session_log_recorder.record_sample(
            motor_currents_ma, motor_temperatures_celsius,
            game_state=self.controller.state.value, current_player=self.controller.current_player)
        self.monitor_window.append_sample(motor_sample)

    def record_completion_event(self, event_type, operation_result, *, description, piece_count=None):
        event = self.session_log_recorder.record_event(
            event_type, event_description=description, game_state=self.controller.state.value,
            current_player=self.controller.current_player, event_timestamp=operation_result.operation_completed_timestamp,
            timestamp_utc=operation_result.operation_completed_timestamp_utc, piece_count=piece_count)
        self.monitor_window.append_event(event)

    def show_current_player(self, color):
        if has_value(color):
            # Phase updates coordinate the player blink with the lower-row reveal.
            self.lcd_display.submit("row_text", (0, color.upper(), "swap"))
        else:  # No player is selected; restore the waiting display.
            self.lcd_display.submit("border", "lines")
            self.lcd_display.submit("row_text", (0, "", "swap"))
            self.lcd_display.submit("row_text", (1, "Waiting to start", "swap"))

    def format_state_message(self, message):
        """Apply the current state once, including when a displayed message is reused."""
        if message:
            for state in game_controller.State:
                prefix = f"[{state.value}] "
                if message.startswith(prefix):
                    message = message[len(prefix):]
                    break
            message = f"[{self.controller.state.value}] {message}"
        return message

    def show_status_message(self, message):
        self.statusBar().showMessage(self.format_state_message(message))

    def on_status_message_changed(self, message):
        """Format inherited status messages too, then forward each change to the log once."""
        if message:
            formatted_message = self.format_state_message(message)
            if formatted_message != message:
                with QtCore.QSignalBlocker(self.statusBar()):
                    self.statusBar().showMessage(formatted_message)
            self.append_service_message(formatted_message)

    def append_service_message(self, message, *, player=None):
        message = self.format_state_message(message)
        player = self.controller.current_player if has_no_value(player) else player
        label = f"{player.capitalize()} turn" if player else "Setup"
        entry = (label, message)
        if message and entry != self.last_service_log_entry:
            self.last_service_log_entry = entry
            scrollbar = self.service_log_text.verticalScrollBar()
            position = scrollbar.value()
            at_bottom = position == scrollbar.maximum()
            timestamp = QtCore.QDateTime.currentDateTime().toString("HH:mm:ss")
            self.service_log_text.appendPlainText(f"[{timestamp}] [{label}] {message}")
            scrollbar.setValue(scrollbar.maximum() if at_bottom else position)

    def show_service_log(self):
        self.service_log_window.show()
        self.service_log_window.raise_()
        self.service_log_window.activateWindow()

    def show_game_state(self, state, *, state_changed, rolling_dice_again, selected_move_count):
        if state_changed:
            self.stop_activity_recordings()
        self.set_game_state(state.value)
        self.dice_window.set_game_state(state.value)
        self.dice_window.synchronize_joint_calibration(self.sender)
        player_text = self.controller.current_player.upper() if has_value(self.controller.current_player) else ""
        if state is game_controller.State.rolling_dice:
            if state_changed:
                self.start_dice_roll_image_recording()
            if rolling_dice_again:
                dice_roll_text = "rolling dice again"
            else:  # Show the normal-roll message.
                dice_roll_text = "rolling dice.."
            self.lcd_display.submit("border", "lines")
            self.lcd_display.submit("reveal_text", ((player_text, dice_roll_text), 1, 0))
        elif state is game_controller.State.moving_piece:
            if state_changed:
                self.start_piece_move_image_recording()
            if selected_move_count > 1:
                piece_move_text = "moving pieces.."
            else:  # The selected sequence moves one piece.
                piece_move_text = "moving piece.."
            self.lcd_display.submit("reveal_text", ((player_text, piece_move_text), 1, None))
        elif state is game_controller.State.resetting_game:
            self.lcd_display.submit("reveal_text", (("", "resetting game.."), 1, None))

    def stop_activity_recordings(self):
        self.stop_dice_roll_image_recording()
        self.stop_piece_move_image_recording()

    def show_dice_value(self, dice_value):
        self.save_dice_check_image(dice_value)
        self.show_dice_border(dice_value)

    def show_dice_border(self, dice_value):
        self.lcd_display.submit("border", str(dice_value) if has_value(dice_value) else "lines")

    def announce_winner(self, color):
        self.winner_announcement_timer.start()
        self.lcd_display.submit("text_backlight", ("NEW WINNER", color.upper()))

    def stop_winner_announcement(self):
        self.winner_announcement_timer.stop()

    def show_game_over(self):
        self.lcd_display.submit("text", ("Game Over", ""))

    def show_piece_correction_motion(self, piece_count):
        player_text = self.controller.current_player.upper() if has_value(self.controller.current_player) else ""
        piece_label = "piece" if piece_count == 1 else "pieces"
        self.lcd_display.submit("reveal_text", ((player_text, f"fixing {piece_count} {piece_label}.."), 1, None))

    def ask_reset_game(self):
        reset_choice = QtWidgets.QMessageBox.question(
            self, "Reset game", "Move all pieces to their own home areas before starting?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No)
        return reset_choice == QtWidgets.QMessageBox.Yes

    def ask_first_player(self, player_colors):
        dialog = QtWidgets.QMessageBox(self)
        dialog.setWindowTitle("First player")
        dialog.setIcon(QtWidgets.QMessageBox.Question)
        dialog.setText("Which player should go first?")
        players = {dialog.addButton(color.capitalize(), QtWidgets.QMessageBox.AcceptRole): color
                   for color in player_colors}
        dialog.addButton(QtWidgets.QMessageBox.Cancel)
        dialog.exec_()
        return players.get(dialog.clickedButton())

    def ask_first_dice_roll(self):
        dice_dialog = QtWidgets.QMessageBox(self)
        dice_dialog.setWindowTitle("First dice roll")
        dice_dialog.setIcon(QtWidgets.QMessageBox.Question)
        dice_dialog.setText("Roll the dice again, or use the value currently showing?")
        roll_button = dice_dialog.addButton("Roll dice", QtWidgets.QMessageBox.AcceptRole)
        read_button = dice_dialog.addButton("Use current dice", QtWidgets.QMessageBox.ActionRole)
        dice_dialog.addButton(QtWidgets.QMessageBox.Cancel)
        dice_dialog.exec_()
        selected_button = dice_dialog.clickedButton()
        if selected_button is roll_button:
            dice_choice = "roll"
        elif selected_button is read_button:
            dice_choice = "current"
        else:  # The first-roll dialog was cancelled.
            dice_choice = None
        return dice_choice

    def ask_changed_board_fields(self, message):
        # No parent: the dialog can move independently of the preview window.
        dialog = QtWidgets.QMessageBox(
            QtWidgets.QMessageBox.Question, "Board fields changed",
            f"{message}\n\nRestore the previous fields with the robot, or use the current board?"
            "\nYour current player and dice value will be kept.")
        fix_button = dialog.addButton("Robot fix", QtWidgets.QMessageBox.ActionRole)
        use_current_button = dialog.addButton("Use current board", QtWidgets.QMessageBox.AcceptRole)
        cancel_button = dialog.addButton(QtWidgets.QMessageBox.Cancel)
        dialog.setWindowModality(QtCore.Qt.ApplicationModal)
        dialog.setDefaultButton(cancel_button)
        dialog.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse | QtCore.Qt.TextSelectableByKeyboard)
        dialog.exec_()
        selected_button = dialog.clickedButton()
        if selected_button is fix_button:
            board_choice = "fix"
        elif selected_button is use_current_button:
            board_choice = "current"
        else:  # The board-change dialog was cancelled.
            board_choice = None
        return board_choice

    def start_dice_roll_image_recording(self):
        recorder = monitoring.source_video.TrainingImageRecorder(
            monitoring.recording_paths.CLEAR_BOARD_IMAGES_DIRECTORY, time.monotonic(), self.source.capture, self,
            camera_name="board", activity_description="dice rolling",
            crop_snapshot_provider=self.frame_crop.snapshot)
        self.dice_roll_image_recorder = recorder
        self.source_recorders.append(recorder)
        recorder.message.connect(self.append_service_message)
        recorder.failed.connect(self.append_service_message)
        recorder.finished.connect(lambda: self.release_dice_roll_image_recorder(recorder))
        recorder.start()

    def stop_dice_roll_image_recording(self):
        if has_value(self.dice_roll_image_recorder):
            self.dice_roll_image_recorder.requestInterruption()
            self.dice_roll_image_recorder = None

    def release_dice_roll_image_recorder(self, recorder):
        if self.dice_roll_image_recorder is recorder:
            self.dice_roll_image_recorder = None
        self.source_recorders.remove(recorder)
        if recorder.saved_frame_counter == 0:
            self.append_service_message(f"No board camera frames recorded for {recorder.image_directory}.")
        recorder.deleteLater()

    def start_piece_move_image_recording(self):
        recorder = monitoring.source_video.TrainingImageRecorder(
            monitoring.recording_paths.CLEAR_DICE_IMAGES_DIRECTORY, time.monotonic(), self.dice_window.source.capture, self,
            camera_name="dice", activity_description="piece movement",
            crop_snapshot_provider=self.dice_window.frame_crop.snapshot)
        self.piece_move_image_recorder = recorder
        self.source_recorders.append(recorder)
        recorder.message.connect(self.append_service_message)
        recorder.failed.connect(self.append_service_message)
        recorder.finished.connect(lambda: self.release_piece_move_image_recorder(recorder))
        recorder.start()

    def stop_piece_move_image_recording(self):
        if has_value(self.piece_move_image_recorder):
            self.piece_move_image_recorder.requestInterruption()
            self.piece_move_image_recorder = None

    def release_piece_move_image_recorder(self, recorder):
        if self.piece_move_image_recorder is recorder:
            self.piece_move_image_recorder = None
        self.source_recorders.remove(recorder)
        if recorder.saved_frame_counter == 0:
            self.append_service_message(f"No dice camera frames recorded for {recorder.image_directory}.")
        recorder.deleteLater()

    def save_dice_check_image(self, dice_value):
        try:
            snapshot_frame = self.dice_window.dice_detector.crop_dice_image()
            if has_value(snapshot_frame):
                image_writer = monitoring.source_video.DiceCheckImageWriter(
                    monitoring.recording_paths.DICE_CHECKS_DIRECTORY, snapshot_frame, dice_value, self)
                self.source_recorders.append(image_writer)
                image_writer.message.connect(self.append_service_message)
                image_writer.failed.connect(self.append_service_message)
                image_writer.finished.connect(lambda: self.release_dice_check_image_writer(image_writer))
                image_writer.start()
            else:  # Keep playing without saving an image that does not contain a detected die.
                self.append_service_message("Dice check image skipped: die outline unavailable.")
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.append_service_message(f"Dice check image: {error}")

    def release_dice_check_image_writer(self, image_writer):
        self.source_recorders.remove(image_writer)
        image_writer.deleteLater()

    def create_menus(self):
        value = self.saved_settings.get("show_model", True)
        self.show_model = value if isinstance(value, bool) else True
        super().create_menus()
        menu = self.menuBar().addMenu("&Model")
        self.initialize_action = menu.addAction("Initialize")
        self.initialize_action.triggered.connect(self.initialize)
        self.update_model_action = menu.addAction("Update Model from Observation")
        self.update_model_action.triggered.connect(self.update_model_from_observation)
        windows_menu = self.menuBar().addMenu("&Windows")
        log_action = windows_menu.addAction("Service log")
        log_action.triggered.connect(self.show_service_log)
        monitor_action = windows_menu.addAction("Monitor")
        monitor_action.triggered.connect(self.show_monitor)

    def show_monitor(self):
        self.monitor_window.show()
        self.monitor_window.raise_()
        self.monitor_window.activateWindow()

    def create_view_menu(self, options):
        options = tuple((label, attribute, "Shift+M" if attribute == "mask_enabled" else key)
                        for label, attribute, key in options)
        super().create_view_menu((*options, ("Model", "show_model", "M")))

    def piece_settings(self):
        settings = super().piece_settings()
        return {**settings,
                "display_elements": {"contours": False, "axes": False, "bounds": False,
                                     "base_edges": False, "midpoints": False,
                                     "labels": False, "detected_base_centers": False, "tracked_base_centers": True},
                "blend_percents": {color: 0 for color in settings["colors"]}}

    def display_settings(self):
        return {name: value for name, value in super().display_settings().items()
                if name not in ("display_elements", "blend_percents", "active_color")}

    def piece_ids(self):
        identities = super().piece_ids()
        for color, field_indices in self.controller.piece_fields_by_color.items():
            pieces = [piece for piece in self.board_observation.tracked_pieces if piece.color == color]
            known_piece_indices = [index for index, field in enumerate(field_indices)
                                   if 0 <= field < len(camera.board_window.FIELD_POSITIONS)]
            pieces_with_valid_positions = [
                (piece, numpy.asarray(piece.board_position, dtype=float)) for piece in pieces
                if has_value(piece.board_position)
            ]
            pieces_with_valid_positions = [
                (piece, position) for piece, position in pieces_with_valid_positions
                if helpers.is_finite_vector(position, 3)
            ]
            if known_piece_indices and pieces_with_valid_positions:
                observed_piece_positions = numpy.asarray([position[:2] for _piece, position in pieces_with_valid_positions])
                target_field_positions_xy = camera.board_window.FIELD_POSITIONS[
                    [field_indices[index] for index in known_piece_indices], :2]
                distances = numpy.linalg.norm(
                    observed_piece_positions[:, None, :] - target_field_positions_xy[None, :, :], axis=2)
                piece_indices, target_indices = scipy.optimize.linear_sum_assignment(distances)
                matched = {id(pieces_with_valid_positions[piece_index][0]): known_piece_indices[target_index] + 1
                           for piece_index, target_index in zip(piece_indices, target_indices)}
                used = set(matched.values())
                identities.update(matched)
                for piece in pieces:
                    if id(piece) not in matched:
                        identity = identities.get(id(piece), 1)
                        if identity in used:
                            identity = next(value for value in range(1, len(pieces) + len(known_piece_indices) + 1)
                                            if value not in used)
                        identities[id(piece)] = identity
                        used.add(identity)
        return identities

    def draw_model(self, frame):
        frame = super().draw_model(frame)
        fields = numpy.asarray(self.board_observation.field_centers_px, dtype=float).reshape(-1, 2)
        result = frame
        if self.show_model and len(fields) >= 2:
            result = frame.copy()
            for color, field_indices in self.controller.piece_fields_by_color.items():
                for field_index in field_indices:
                    if 0 <= field_index < len(fields):
                        # Fixed-point drawing preserves the half-pixel radius.
                        point = tuple(numpy.rint(fields[field_index] * 2).astype(int))
                        cv2.circle(result, point, round(MODEL_CIRCLE_RADIUS_PX * 2),
                                   camera.piece_detection.COLOR_BGR[color], 2, cv2.LINE_AA, shift=1)
        return result

    def stop_source_recording(self):
        for recorder in self.source_recorders:
            recorder.requestInterruption()
        recording_stopped = True
        for recorder in self.source_recorders:
            if not recorder.stop():
                recording_stopped = False
        return recording_stopped

    def closeEvent(self, event):
        self.game_update_timer.stop()
        self.controller.close()
        self.stop_activity_recordings()
        self.motor_feedback_update_timer.stop()
        self.lcd_display.requestInterruption()
        if self.lcd_display.wait(6500):
            source_recordings_stopped = self.stop_source_recording()
            session_log_stopped = self.session_log_recorder.stop_recording()
            monitor_stopped = self.monitor_window.finish_recording()
            if source_recordings_stopped and session_log_stopped and monitor_stopped:
                self.monitor_window.close()
                for saved_window in self.monitor_window.saved_recording_windows:
                    saved_window.close()
                self.service_log_window.close()
                self.settings_to_save["show_model"] = self.show_model
                super().closeEvent(event)
            else:  # Flush queued motor samples before allowing the window to close.
                event.ignore()
                self.show_status_message("Finishing session log recording…")
                QtCore.QTimer.singleShot(500, self.close)
        else:  # The LCD worker is still stopping; retry closing shortly.
            event.ignore()
            QtCore.QTimer.singleShot(500, self.close)


def main():
    # Enable INFO messages from the LCD and game controller in the console;
    # timestamps and severity levels make startup and runtime issues easier to trace.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    app = camera.preview_dialog.create_application()
    board_source = camera.preview_dialog.VideoSource(camera.board_window.CAMERA_URL)
    dice_source = camera.preview_dialog.VideoSource(camera.dice_window.CAMERA_URL)
    sender = None
    dice_camera_window = None
    game_window = None
    try:
        board_source.start()
        dice_source.start()
        sender = robot.robot_client.RobotClient()
        dice_camera_window = camera.dice_window.DiceWindow(
            dice_source, settings_path=DICE_WINDOW_SETTINGS_JSON, title="Dice")
        dice_camera_window.closed.connect(dice_source.close)
        game_window = GameWindow(
            board_source, sender, dice_window=dice_camera_window,
            settings_path=BOARD_WINDOW_SETTINGS_JSON, title="Board")
        game_window.closed.connect(board_source.close)
        dice_camera_window.set_game_state(game_window.controller.state.value)
        for window in (game_window, dice_camera_window):
            window.quit_action.triggered.disconnect(window.close)
            window.quit_action.triggered.connect(app.closeAllWindows)
            window.show()
        game_window.show_service_log()
        game_window.show_monitor()
        return app.exec_()
    finally:
        # Attempt every cleanup even if an earlier close raises an exception.
        try:
            try:
                if has_value(game_window):
                    game_window.close()
            finally:
                if has_value(dice_camera_window):
                    dice_camera_window.close()
        finally:
            try:
                if has_value(sender):
                    sender.close()
            finally:
                try:
                    dice_source.close()
                finally:
                    board_source.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        logging.error("%s", error)
        sys.exit(1)
