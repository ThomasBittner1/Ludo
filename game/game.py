"""Show the board and dice camera feeds with their saved calibration overlays.

Run: python game/game.py
"""

import contextlib
import dataclasses
import enum
import logging
import pathlib 
import random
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
PIECES_PER_COLOR = 4
MOVE_PIECE_OUT_OF_HOME_WHEN_NO_PIECES_OUT = True
FIX_PIECE_THRESHOLD_MM = 8.0
MODEL_CIRCLE_RADIUS_PX = 4.5
PREPLAN_POSITION_TOLERANCE_MM = 3.0
PREPLAN_TIMEOUT_SECONDS = 600.0
PIECE_PLAN_MAX_RETRIES = 10
PIECE_PLAN_RETRY_DELAY_SECONDS = 0.3
DICE_PLAN_TIMEOUT_SECONDS = 120.0

MAIN_PATH_FIELDS = tuple(range(40))
HOME_FIELDS = {
    "blue": tuple(range(40, 44)),
    "red": tuple(range(44, 48)),
    "yellow": tuple(range(48, 52)),
    "green": tuple(range(52, 56)),
}
FINISH_FIELDS = {
    "blue": tuple(range(56, 60)),
    "red": tuple(range(60, 64)),
    "yellow": tuple(range(64, 68)),
    "green": tuple(range(68, 72)),
}
START_FIELDS = {"blue": 0, "red": 10, "yellow": 20, "green": 30}
PLAYER_ORDER = tuple(START_FIELDS)


class State(enum.Enum):
    not_initialized = "not_initialized"
    fixing_pieces = "fixing_pieces"
    resetting_game = "resetting_game"
    rolling_dice = "rolling_dice"
    checking_dice = "checking_dice"
    moving_piece = "moving_piece"
    game_over = "game_over"


@dataclasses.dataclass
class PieceMoveBatch:
    """Keep one batch's planning snapshot and result until fresh observations verify it."""

    piece_targets: list
    description: str = ""
    plan_future: object = None
    plan_id: str | None = None
    planning_deadline_timestamp: float | None = None
    piece_positions_at_planning: dict = dataclasses.field(default_factory=dict)
    execution_result: object = None


class PieceMovePreparationError(ValueError):
    def __init__(self, message, failed_move_index):
        super().__init__(message)
        self.failed_move_index = failed_move_index


class GameWindow(camera.board_window.BoardWindow):
    def __init__(self, *args, dice_window, **kwargs):
        self.piece_fields_by_color = {
            "yellow": [-1, -1, -1, -1],
            "blue": [-1, -1, -1, -1],
            "green": [-1, -1, -1, -1],
            "red": [-1, -1, -1, -1],
        }
        self.show_model = True
        self.state = State.not_initialized
        self.current_player = None
        self.dice_window = dice_window
        self.dice_value = None
        self.use_existing_dice_value = False
        self.finished_player_colors = set()
        self.completed_turn_before_winner_announcement = False
        self.selected_game_moves = None
        # Each roll keeps board tuples, ROS move messages and its planning future separate.
        self.piece_plans_by_dice_value = {}
        self.selected_piece_plan_id = None
        self.dice_roll_plan = None
        self.operation_result_counter_before_roll = None
        self.last_checked_dice_sequence = -1
        self.dice_observation_cutoff_timestamp = 0.0
        self.piece_correction_active = False
        # None requests the initial home assignment; an empty list means no targets remain.
        self.pending_piece_targets = None
        self.single_piece_retry_targets = set()
        self.active_piece_batch = None
        self.awaiting_first_roll_after_reset = False
        self.completed_turn_before_piece_correction = False
        self.initial_homing_complete = False
        self.operation_result_counter_before_homing = None
        self.awaiting_piece_move_result = False
        self.operation_result_counter_before_move = None
        self.last_checked_observation_sequence = -1
        self.board_observation_cutoff_timestamp = 0.0
        self.last_handled_motion_stop_counter = 0
        self.awaiting_motion_safety_reset = False
        super().__init__(*args, **kwargs)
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
        self.winner_announcement_timer.timeout.connect(self.finish_winner_announcement)
        self.set_game_state(self.state.value)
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
        self.state_machine_timer = QtCore.QTimer(self)
        self.state_machine_timer.setInterval(100)
        self.state_machine_timer.timeout.connect(self.tick_state_machine)
        self.state_machine_timer.start()
        self.update_recognition_activity()

    def update_recognition_activity(self):
        """Keep recognition active only while a game phase needs new observations."""
        self.dice_window.synchronize_joint_calibration(self.sender)
        board_recognition_needed = False
        dice_recognition_needed = False
        if not self.paused and not self.sender.motion_stop_reason:
            if (not self.state_machine_timer.isActive()
                    or (self.state in (State.fixing_pieces, State.resetting_game) and not self.piece_correction_active)):
                # Idle board observations keep Initialize and Update Model usable.
                board_recognition_needed = True
            elif self.state is State.not_initialized:
                board_recognition_needed = True
            elif self.state is State.rolling_dice:
                if has_no_value(self.operation_result_counter_before_roll):
                    dice_recognition_needed = True
                else:  # Prepare all piece-move outcomes once while the dice task executes.
                    board_recognition_needed = not self.piece_plans_by_dice_value
            elif self.state is State.checking_dice:
                if has_no_value(self.dice_value):
                    dice_recognition_needed = True
                else:  # Field verification and any selected-plan retries need the board.
                    board_recognition_needed = True
            elif self.state is State.moving_piece:
                if self.awaiting_piece_move_result:
                    dice_recognition_needed = bool(self.selected_piece_plan_id) and has_no_value(self.dice_roll_plan)
                else:  # Verify fields immediately before submitting the prepared movement.
                    board_recognition_needed = True
            elif self.state in (State.fixing_pieces, State.resetting_game) and self.piece_correction_active:
                board_recognition_needed = (
                    self.initial_homing_complete and not self.awaiting_piece_move_result
                    and (has_no_value(self.active_piece_batch)
                         or has_no_value(self.active_piece_batch.plan_future)))
        self.set_recognition_enabled((board_recognition_needed or self.always_calculate) and not self.paused)
        self.dice_window.set_recognition_enabled(
            (dice_recognition_needed or self.dice_window.always_calculate)
            and not self.paused and not self.dice_window.paused)

    def tick(self):
        # This timer also runs while game sequencing is stopped or awaiting a dialog.
        self.update_recognition_activity()
        super().tick()

    def update_motor_feedback(self):
        self.synchronize_motion_safety()
        motor_currents_ma = self.sender.motor_current_values()
        motor_temperatures_celsius = self.sender.motor_temperature_values()
        motor_sample = self.session_log_recorder.record_sample(
            motor_currents_ma, motor_temperatures_celsius,
            game_state=self.state.value, current_player=self.current_player)
        self.monitor_window.append_sample(motor_sample)

    def synchronize_motion_safety(self):
        """Stop game sequencing on a robot-side trip; reset leaves restart to the user."""
        if self.sender.motion_stop_reason:
            if self.last_handled_motion_stop_counter != self.sender.motion_stop_counter:
                self.last_handled_motion_stop_counter = self.sender.motion_stop_counter
                self.state_machine_timer.stop()
                self.winner_announcement_timer.stop()
                self.completed_turn_before_winner_announcement = False
                self.selected_game_moves = None
                self.dice_value = None
                self.operation_result_counter_before_roll = None
                self.operation_result_counter_before_move = None
                self.operation_result_counter_before_homing = None
                self.initial_homing_complete = False
                self.set_state(State.not_initialized)
                self.restore_idle_controls(self.sender.motion_safety_block_reason())
                self.awaiting_motion_safety_reset = True
            self.initialize_action.setEnabled(False)
            self.update_model_action.setEnabled(False)
        elif self.awaiting_motion_safety_reset:
            self.awaiting_motion_safety_reset = False
            self.initialize_action.setEnabled(True)
            self.update_model_action.setEnabled(True)
            self.show_status_message("Motion stop reset. Choose Initialize to restart the game.")

    def record_completion_event(self, event_type, operation_result, *, description, piece_count=None):
        event = self.session_log_recorder.record_event(
            event_type, event_description=description, game_state=self.state.value,
            current_player=self.current_player, event_timestamp=operation_result.operation_completed_timestamp,
            timestamp_utc=operation_result.operation_completed_timestamp_utc, piece_count=piece_count)
        self.monitor_window.append_event(event)

    def set_current_player(self, color):
        self.current_player = color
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
            for state in State:
                prefix = f"[{state.value}] "
                if message.startswith(prefix):
                    message = message[len(prefix):]
                    break
            message = f"[{self.state.value}] {message}"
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
        player = self.current_player if has_no_value(player) else player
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

    def set_state(self, state, *, rolling_dice_again=False):
        state_changed = self.state is not state
        if state_changed:
            self.stop_dice_roll_image_recording()
            self.stop_piece_move_image_recording()
        self.state = state
        self.set_game_state(state.value)
        self.dice_window.set_game_state(state.value)
        self.dice_window.synchronize_joint_calibration(self.sender)
        player_text = self.current_player.upper() if has_value(self.current_player) else ""
        if state is State.rolling_dice:
            if state_changed:
                self.start_dice_roll_image_recording()
            if rolling_dice_again:
                dice_roll_text = "rolling dice again"
            else:  # Show the normal-roll message.
                dice_roll_text = "rolling dice.."
            self.lcd_display.submit("border", "lines")
            self.lcd_display.submit("reveal_text", ((player_text, dice_roll_text), 1, 0))
        elif state is State.moving_piece:
            if state_changed:
                self.start_piece_move_image_recording()
            if len(self.selected_game_moves) > 1:
                piece_move_text = "moving pieces.."
            else:  # The selected sequence moves one piece.
                piece_move_text = "moving piece.."
            self.lcd_display.submit("reveal_text", ((player_text, piece_move_text), 1, None))
        elif state is State.resetting_game:
            self.lcd_display.submit("reveal_text", (("", "resetting game.."), 1, None))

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

    def update_model_from_observation(self):
        """Replace the model using field assignments in the currently displayed snapshot."""
        model_updated = False
        if (not self.piece_correction_active
                and (self.state not in (State.rolling_dice, State.checking_dice, State.moving_piece)
                     or not self.state_machine_timer.isActive())):
            observed_fields_by_color = self.assign_observed_pieces_to_fields()
            if has_value(observed_fields_by_color):
                invalid_piece_count_messages = []
                for color, field_indices in observed_fields_by_color.items():
                    observed_piece_count = sum(field >= 0 for field in field_indices)
                    if observed_piece_count not in (0, PIECES_PER_COLOR):
                        invalid_piece_count_messages.append(f"{color.capitalize()}: detected {observed_piece_count}")
                if not invalid_piece_count_messages:
                    self.piece_fields_by_color = observed_fields_by_color
                    if has_value(self._preview_frame):
                        self.show_frame(self._preview_frame)
                    participating_players_text = ", ".join(color.capitalize() for color in self.participating_player_colors())
                    self.show_status_message(
                        "Model updated. Players with four pieces: " + (participating_players_text or "none")
                        + ". Colors with zero pieces do not play.")
                    model_updated = True
                else:  # A partial color cannot become a participating player.
                    self.show_status_message(
                        "Each color must have 0 or 4 pieces. " + "; ".join(invalid_piece_count_messages) + ".")
        else:  # Model updates are blocked while a correction or turn is active.
            self.show_status_message("Model targets stay fixed while a game turn is running.")
        return model_updated

    def participating_player_colors(self):
        """Use the initialized model, so missed detections cannot remove a player."""
        return tuple(color for color in PLAYER_ORDER
                     if sum(field >= 0 for field in self.piece_fields_by_color[color]) == PIECES_PER_COLOR)

    def assign_observed_pieces_to_fields(self):
        """Return a candidate field model without changing the current model."""
        observed_fields_by_color = None
        if (self.piece_detection_enabled and self.recognition_enabled and has_value(self.frame)
                and helpers.is_timestamp_recent(
                    self.board_observation_received_timestamp, camera.preview_dialog.MAX_FRAME_AGE_SECONDS)):
            pieces = [piece for piece in self.board_observation.tracked_pieces if piece.color in self.piece_fields_by_color]
            if all(sum(piece.color == color for piece in pieces) <= PIECES_PER_COLOR
                   for color in self.piece_fields_by_color):
                if all(helpers.is_finite_vector(piece.board_position, 3) for piece in pieces):
                    observed_fields_by_color = {color: [] for color in self.piece_fields_by_color}
                    if pieces:
                        observed_piece_positions_xy = numpy.asarray([piece.board_position[:2] for piece in pieces])
                        field_distances_m = numpy.linalg.norm(
                            observed_piece_positions_xy[:, None, :] - camera.board_window.FIELD_POSITIONS[None, :, :2], axis=2)
                        piece_indices, assigned_field_indices = scipy.optimize.linear_sum_assignment(field_distances_m)
                        for piece_index, field_index in zip(piece_indices, assigned_field_indices):
                            observed_fields_by_color[pieces[piece_index].color].append(int(field_index))
                    for color, field_indices in observed_fields_by_color.items():
                        observed_fields_by_color[color] = sorted(field_indices) + [-1] * (PIECES_PER_COLOR - len(field_indices))
                else:  # Field assignment needs measured board coordinates for every observed piece.
                    self.show_status_message("Waiting for measured piece positions. Keep the ArUco markers visible.")
            else:  # An extra detection makes the candidate model unreliable.
                self.show_status_message("Waiting to observe at most four pieces of each color.")
        else:  # Field assignment needs a fresh analyzed frame and enabled piece detection.
            self.show_status_message("Waiting for a fresh board observation with Pieces enabled.")
        return observed_fields_by_color

    def initialize(self):
        motion_block_reason = self.sender.motion_safety_block_reason()
        if not motion_block_reason and not self.piece_correction_active and not self.awaiting_piece_move_result:
            if (self.state not in (State.rolling_dice, State.checking_dice, State.moving_piece)
                    or not self.state_machine_timer.isActive()):
                if not self.paused:
                    if has_value(self.board_observation.projection) and has_value(self.board_observation.projection.pose):
                        if self.update_model_from_observation():
                            if any(field >= 0 for field_indices in self.piece_fields_by_color.values() for field in field_indices):
                                if has_no_value(self.sender.pending_operation_future):
                                    if has_value(self.sender.tilt_range_tables) or has_value(self.sender.tilt_range_tables_future):
                                        self.set_current_player(None)
                                        self.dice_value = None
                                        self.use_existing_dice_value = False
                                        self.finished_player_colors.clear()
                                        self.completed_turn_before_winner_announcement = False
                                        self.winner_announcement_timer.stop()
                                        self.operation_result_counter_before_roll = None
                                        self.state_machine_timer.stop()
                                        all_pieces_in_home_areas = all(
                                            field_index < 0 or field_index in HOME_FIELDS[color]
                                            for color, field_indices in self.piece_fields_by_color.items()
                                            for field_index in field_indices)
                                        if all_pieces_in_home_areas:
                                            self.start_piece_correction()
                                        else:  # Offer a reset when at least one piece is outside its own home area.
                                            reset_choice = QtWidgets.QMessageBox.question(
                                                self, "Reset game", "Move all pieces to their own home areas before starting?",
                                                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                                                QtWidgets.QMessageBox.No)
                                            if reset_choice == QtWidgets.QMessageBox.Yes:
                                                self.start_game_reset()
                                            else:  # Keep the observed game positions and center them as usual.
                                                self.start_piece_correction()
                                    else:  # No tilt tables or pending tilt-table request are available.
                                        self.show_status_message(self.sender.ros_initialization_error or self.sender.tilt_table_status_message)
                                else:  # Wait for the current robot request before initializing.
                                    self.show_status_message("Wait for the current robot request before initializing.")
                            else:  # Initialization needs at least one complete participating color.
                                self.show_status_message("Initialization needs at least one color with four observed pieces.")
                    else:  # Initialization needs an observed board pose.
                        self.show_status_message("Initialization needs a board pose. Keep the ArUco markers visible.")
                else:  # Resume the preview before initializing.
                    self.show_status_message("Resume the board preview before initializing.")
            else:  # Wait for the active turn to finish before initializing.
                self.show_status_message("Wait for the current turn to finish before initializing.")
        else:  # A latched stop or unavailable protection prevents game initialization.
            if motion_block_reason:
                self.show_status_message(motion_block_reason)

    def start_game_reset(self):
        self.start_piece_correction()
        self.set_state(State.resetting_game)

    def restart_finished_game(self):
        motion_block_reason = self.sender.motion_safety_block_reason()
        if not self.paused and not motion_block_reason:
            if has_no_value(self.sender.pending_operation_future):
                self.set_current_player(None)
                self.dice_value = None
                self.use_existing_dice_value = False
                self.finished_player_colors.clear()
                self.completed_turn_before_winner_announcement = False
                self.operation_result_counter_before_roll = None
                self.start_game_reset()
                self.show_status_message("Starting a new game: returning all pieces to their home areas.")
            else:  # Finish the current robot request before resetting the board.
                self.show_status_message("Game over. Waiting for the current robot request before restarting.")
        else:  # Resume only when the preview and motion protection allow movement.
            self.show_status_message(motion_block_reason or "Game over. Resume the preview to start a new game.")

    def home_piece_targets(self, observed_pieces, pending_targets):
        """Preserve home occupants and assign the remaining pieces to free home slots."""
        if has_no_value(pending_targets):
            home_targets = []
            for color, field_indices in self.piece_fields_by_color.items():
                occupied_home_fields = set(field_indices) & set(HOME_FIELDS[color])
                piece_indices = [index for index, field_index in enumerate(field_indices)
                                 if field_index >= 0 and field_index not in occupied_home_fields]
                free_home_fields = [field_index for field_index in HOME_FIELDS[color]
                                    if field_index not in occupied_home_fields]
                if piece_indices:
                    observed_positions_xy = numpy.asarray(
                        [observed_pieces[color, index].board_position[:2] for index in piece_indices])
                    target_positions_xy = camera.board_window.FIELD_POSITIONS[free_home_fields, :2]
                    distances_m = numpy.linalg.norm(
                        observed_positions_xy[:, None, :] - target_positions_xy[None, :, :], axis=2)
                    assigned_piece_indices, assigned_target_indices = scipy.optimize.linear_sum_assignment(distances_m)
                    for piece_index, target_index in zip(assigned_piece_indices, assigned_target_indices):
                        target = (color, piece_indices[piece_index], free_home_fields[target_index])
                        home_targets.append(target)
                        self.append_service_message(
                            f"Queued {color.capitalize()} #{target[1] + 1} for home field {target[2]}.")
        else:  # Remove placements confirmed by execution; final centering verifies their physical positions.
            home_targets = [target for target in pending_targets
                            if self.piece_fields_by_color[target[0]][target[1]] != target[2]]
        return home_targets

    def finish_game_reset(self):
        self.start_piece_correction()
        self.awaiting_first_roll_after_reset = True
        # Each reset batch already returns home, including the final batch.
        self.initial_homing_complete = True

    def cancel_queued_piece_moves(self):
        try:
            self.cancel_piece_batch_plan()
        except Exception as error:
            self.append_service_message(f"Cancelling queued piece planning failed: {error}")
        self.pending_piece_targets = None
        self.single_piece_retry_targets.clear()
        self.active_piece_batch = None

    def cancel_piece_batch_plan(self):
        if has_value(self.active_piece_batch):
            piece_batch = self.active_piece_batch
            if has_value(piece_batch.plan_future):
                self.sender.cancel_piece_plan(piece_batch.plan_future)
                piece_batch.plan_future = None
            if has_value(piece_batch.plan_id):
                self.sender.discard_plans(plan_ids=(piece_batch.plan_id,))
                piece_batch.plan_id = None

    def start_piece_correction(self, *, completed_turn=False):
        self.cancel_queued_piece_moves()
        self.awaiting_first_roll_after_reset = False
        self.selected_game_moves = None
        self.discard_piece_plans()
        if not completed_turn:
            self.discard_next_dice_plan()
        self.set_state(State.fixing_pieces)
        self.piece_correction_active = True
        self.completed_turn_before_piece_correction = completed_turn
        self.awaiting_piece_move_result = False
        # A completed game move has already returned the arm home.
        self.initial_homing_complete = completed_turn
        self.operation_result_counter_before_homing = None
        self.last_checked_observation_sequence = self.observation_sequence
        self.board_observation_cutoff_timestamp = time.monotonic()
        self.initialize_action.setEnabled(False)
        self.update_model_action.setEnabled(False)
        self.state_machine_timer.start()
        self.show_status_message("Waiting for a fresh board observation.")

    def resume_current_turn(self):
        self.selected_game_moves = None
        self.discard_piece_plans()
        self.discard_next_dice_plan()
        self.piece_correction_active = False
        self.awaiting_piece_move_result = False
        self.initialize_action.setEnabled(False)
        self.update_model_action.setEnabled(False)
        self.set_state(State.checking_dice)
        self.state_machine_timer.start()
        self.show_status_message(f"Continuing {self.current_player.capitalize()}'s turn with dice value {self.dice_value}.")

    def restore_idle_controls(self, message):
        self.stop_dice_roll_image_recording()
        self.stop_piece_move_image_recording()
        self.cancel_queued_piece_moves()
        self.awaiting_first_roll_after_reset = False
        self.discard_piece_plans()
        self.discard_next_dice_plan()
        self.piece_correction_active = False
        self.completed_turn_before_piece_correction = False
        self.awaiting_piece_move_result = False
        self.initialize_action.setEnabled(True)
        self.update_model_action.setEnabled(True)
        self.show_status_message(message)
        logging.info("%s", message)

    def select_first_player(self):
        dialog = QtWidgets.QMessageBox(self)
        dialog.setWindowTitle("First player")
        dialog.setIcon(QtWidgets.QMessageBox.Question)
        dialog.setText("Which player should go first?")
        players = {dialog.addButton(color.capitalize(), QtWidgets.QMessageBox.AcceptRole): color
                   for color in self.participating_player_colors() if color not in self.finished_player_colors}
        dialog.addButton(QtWidgets.QMessageBox.Cancel)
        dialog.exec_()
        self.set_current_player(players.get(dialog.clickedButton()))
        if has_value(self.current_player):
            dice_dialog = QtWidgets.QMessageBox(self)
            dice_dialog.setWindowTitle("First dice roll")
            dice_dialog.setIcon(QtWidgets.QMessageBox.Question)
            dice_dialog.setText("Roll the dice again, or use the value currently showing?")
            roll_button = dice_dialog.addButton("Roll dice", QtWidgets.QMessageBox.AcceptRole)
            read_button = dice_dialog.addButton("Use current dice", QtWidgets.QMessageBox.ActionRole)
            dice_dialog.addButton(QtWidgets.QMessageBox.Cancel)
            dice_dialog.exec_()
            if dice_dialog.clickedButton() in (roll_button, read_button):
                self.use_existing_dice_value = dice_dialog.clickedButton() is read_button
                self.dice_value = None
                self.operation_result_counter_before_roll = None
                self.initialize_action.setEnabled(False)
                self.update_model_action.setEnabled(False)
                if self.use_existing_dice_value:
                    self.dice_observation_cutoff_timestamp = time.monotonic()
                    self.last_checked_dice_sequence = -1
                    self.dice_window.dice_detector.reset_tracking()
                    self.set_state(State.checking_dice)
                    self.show_status_message("Reading the current dice without rolling.")
                else:  # Start with a new dice roll.
                    self.set_state(State.rolling_dice)
                    self.show_status_message(f"Finding dice for {self.current_player.capitalize()}.")
            else:  # The first-roll dialog was cancelled.
                self.set_current_player(None)
                self.show_status_message("Game start cancelled.")

    def tick_state_machine(self):
        self.update_recognition_activity()
        if self.sender.motion_stop_reason:
            self.synchronize_motion_safety()
        elif self.timer.isActive():
            try:
                if self.state is State.not_initialized:
                    if (has_value(self.sender.tilt_range_tables)
                            and helpers.is_timestamp_recent(
                                self.board_observation_received_timestamp, camera.preview_dialog.MAX_FRAME_AGE_SECONDS)):
                        self.initialize()
                elif self.state in (State.fixing_pieces, State.resetting_game) and self.piece_correction_active:
                    self.handle_queued_piece_moves()
                elif self.state is State.rolling_dice:
                    self.handle_rolling_dice()
                elif self.state is State.checking_dice:
                    self.handle_checking_dice()
                elif self.state is State.moving_piece:
                    self.handle_moving_piece()
                elif self.state is State.game_over:
                    self.restart_finished_game()
            except (OSError, ValueError, RuntimeError) as error:
                self.state_machine_timer.stop()
                self.restore_idle_controls(f"Stopped: {error}")
            finally:
                self.update_recognition_activity()
        else:  # The preview has stopped; stop the game timer and restore controls.
            self.state_machine_timer.stop()
            self.restore_idle_controls(self.statusBar().currentMessage())
            self.update_recognition_activity()

    def fresh_dice_frame(self):
        dice_window = self.dice_window
        return (not self.paused and dice_window.timer.isActive() and not dice_window.paused
                and dice_window.recognition_enabled and dice_window.recognition_sequence == dice_window.sequence
                and has_value(dice_window.frame) and dice_window.dice_detector.frame is dice_window.frame
                and helpers.is_timestamp_recent(
                    dice_window.recognition_received_timestamp, camera.preview_dialog.MAX_FRAME_AGE_SECONDS))

    def discard_piece_plans(self):
        try:
            self.sender.discard_plans(plan_ids=(self.selected_piece_plan_id,))
        except Exception as error:
            self.append_service_message(f"Discarding the selected piece plan failed: {error}")
        self.selected_piece_plan_id = None
        piece_plan_futures = {piece_plan.get("plan_future")
                              for piece_plan in self.piece_plans_by_dice_value.values()}
        for plan_future in piece_plan_futures:
            if has_value(plan_future):
                try:
                    self.sender.cancel_piece_plan(plan_future)
                except Exception as error:
                    self.append_service_message(f"Cancelling piece planning failed: {error}")
        self.piece_plans_by_dice_value.clear()

    def retain_piece_plan_for_dice_value(self, dice_value):
        """Keep the selected outcome and cancel other unique planning requests."""
        if self.piece_plans_by_dice_value:
            selected_piece_plan = self.piece_plans_by_dice_value[dice_value]
            selected_plan_future = selected_piece_plan.get("plan_future")
            piece_plan_futures = {piece_plan.get("plan_future")
                                  for piece_plan in self.piece_plans_by_dice_value.values()}
            for plan_future in piece_plan_futures:
                if has_value(plan_future) and plan_future is not selected_plan_future:
                    self.sender.cancel_piece_plan(plan_future)
            self.piece_plans_by_dice_value = {dice_value: selected_piece_plan}

    def discard_next_dice_plan(self, reason=None):
        if has_value(self.dice_roll_plan):
            dice_plan, self.dice_roll_plan = self.dice_roll_plan, None
            plan_future = dice_plan.get("plan_future")
            if has_value(plan_future):
                try:
                    self.sender.cancel_dice_plan(plan_future)
                except Exception as error:
                    self.append_service_message(f"Cancelling dice planning failed: {error}")
            if reason:
                self.append_service_message("Next dice roll: " + reason + "; planning again when rolling.",
                                            player=dice_plan.get("player"))

    def request_dice_plan(self, dice_position_m, *, planned_in_advance=False, player=None):
        plan_future = self.sender.submit_dice_plan(
            dice_position_m, use_home_start_state=planned_in_advance)
        self.dice_roll_plan = {
            "plan_future": plan_future,
            "planned_in_advance": planned_in_advance,
            "dice_position_m": numpy.asarray(dice_position_m, dtype=float).copy(),
            "planning_deadline_timestamp": time.monotonic() + DICE_PLAN_TIMEOUT_SECONDS,
            "planning_result_processed": False,
            "player": player,
        }

    def prepare_next_dice_roll(self):
        if has_value(self.dice_roll_plan):
            self.update_dice_plan_status()
        elif self.selected_piece_plan_id:
            player = self.current_player if self.dice_value == 6 else self.next_player()
            dice_plan_requested = False
            try:
                if self.fresh_dice_frame():
                    dice_window = self.dice_window
                    dice_center_px = dice_window.dice_detector.center
                    dice_position_m = None if has_no_value(dice_center_px) else dice_window.dice_position(dice_center_px)
                    if has_value(dice_position_m):
                        self.request_dice_plan(dice_position_m, planned_in_advance=True, player=player)
                        dice_plan_requested = True
            except Exception as error:
                self.dice_roll_plan = {
                    "plan_future": None,
                    "planning_result_processed": True,
                    "planned_in_advance": True,
                    "error": str(error),
                    "player": player,
                }
                self.append_service_message(f"Planning next dice roll failed: {error}. Will plan when rolling.", player=player)
            else:  # Report a request only when a fresh dice position allowed it to be submitted.
                if dice_plan_requested:
                    self.append_service_message("Planning next dice roll while moving the piece.", player=player)

    def update_dice_plan_status(self):
        dice_plan = self.dice_roll_plan
        if has_value(dice_plan) and not dice_plan["planning_result_processed"]:
            plan_future = dice_plan["plan_future"]
            planning_finished = False
            try:
                if plan_future.done():
                    plan_response = plan_future.result()
                    if has_no_value(plan_response) or not plan_response.success or not plan_response.plan_id:
                        raise RuntimeError(plan_response.message if has_value(plan_response) else "No planning response received.")
                    dice_plan["plan_response"] = plan_response
                    planning_finished = True
                elif helpers.has_timed_out(dice_plan["planning_deadline_timestamp"]):
                    self.sender.cancel_dice_plan(plan_future)
                    raise TimeoutError("Dice planning timed out.")
            except Exception as error:
                dice_plan["error"] = str(error)
                self.append_service_message(f"Planning dice roll failed: {error}", player=dice_plan.get("player"))
                planning_finished = True
            if planning_finished:
                dice_plan["planning_result_processed"] = True
                if "plan_response" in dice_plan:
                    self.append_service_message(
                        f"Planning dice roll: {dice_plan['plan_response'].message}", player=dice_plan.get("player"))

    def get_dice_roll_plan(self, dice_position_m):
        """Return a validated planning response, or None while planning."""
        self.update_dice_plan_status()
        dice_plan = self.dice_roll_plan
        if has_value(dice_plan) and "dice_position_m" in dice_plan and (
                numpy.linalg.norm(numpy.asarray(dice_position_m) - dice_plan["dice_position_m"]) * 1000
                > PREPLAN_POSITION_TOLERANCE_MM):
            self.discard_next_dice_plan("dice position changed after planning")
            dice_plan = None
        if has_value(dice_plan) and dice_plan["planning_result_processed"] and "plan_response" not in dice_plan:
            if not dice_plan["planned_in_advance"]:
                raise RuntimeError(dice_plan.get("error", "Dice planning failed."))
            self.discard_next_dice_plan()
            dice_plan = None
        if has_value(dice_plan):
            if dice_plan["planning_result_processed"]:
                plan_response = dice_plan["plan_response"]
            else:  # The cached plan is still being calculated.
                self.show_status_message("Waiting for the prepared dice plan.")
                plan_response = None
        else:  # No cached dice plan exists; request one.
            self.request_dice_plan(dice_position_m, player=self.current_player)
            plan_response = None
        return plan_response

    def handle_rolling_dice(self):
        if has_value(self.operation_result_counter_before_roll):  # Dice-roll execution has been requested; wait for its result.
            self.report_completed_piece_plans()
            if (has_no_value(self.sender.pending_operation_future)
                    and self.sender.operation_result_counter > self.operation_result_counter_before_roll):
                result = self.sender.last_operation_result
                if has_no_value(result) or result.success is not True:
                    raise RuntimeError(result.message if has_value(result) else "No dice-roll result received.")
                self.record_completion_event("dice_roll_completed", result, description="Dice-roll operation completed.")
                self.dice_window.dice_detector.reset_tracking()
                self.dice_observation_cutoff_timestamp = time.monotonic()
                self.last_checked_dice_sequence = self.dice_window.recognition_sequence
                self.set_state(State.checking_dice)
                self.show_status_message("Waiting to detect 1 to 6 dice pips.")
            else:  # The dice-roll operation has not produced a new result yet.
                self.show_status_message("Waiting for the robot to finish.")
                if not self.piece_plans_by_dice_value and self.prepare_piece_moves():
                    # Prepare all outcomes from home while the dice task executes.
                    for dice_value in self.piece_plans_by_dice_value:
                        self.request_piece_move_plan(dice_value)
        else:  # Prepare and request the dice roll.
            if has_no_value(self.sender.pending_operation_future):
                if self.fresh_dice_frame():
                    dice_window = self.dice_window
                    dice_center_px = dice_window.dice_detector.center
                    dice_position_m = None if has_no_value(dice_center_px) else dice_window.dice_position(dice_center_px)
                    if has_value(dice_position_m):
                        plan_response = self.get_dice_roll_plan(dice_position_m)
                        if has_value(plan_response):
                            operation_result_counter = self.sender.operation_result_counter
                            message = self.sender.execute_dice_plan(plan_response.plan_id)
                            if has_no_value(self.sender.pending_operation_future):
                                raise RuntimeError(message)
                            self.dice_roll_plan = None
                            self.operation_result_counter_before_roll = operation_result_counter
                            dice_window.dice_detector.reset_tracking()
                            self.show_status_message(message)
                    else:  # The dice position cannot be measured yet.
                        self.show_status_message("Waiting to locate the dice inside the bowl.")
                else:  # Wait for a live, unpaused dice view.
                    self.show_status_message("Waiting for a live, unpaused dice view.")
            else:  # Another robot operation is still pending.
                self.show_status_message("Waiting for the current robot request.")

    def handle_checking_dice(self):
        if has_no_value(self.dice_value):  # Accept the shared detector's count after its unchanged interval.
            dice_window = self.dice_window
            if (self.fresh_dice_frame()
                    and dice_window.recognition_received_timestamp > self.dice_observation_cutoff_timestamp):
                if dice_window.recognition_sequence > self.last_checked_dice_sequence:
                    self.last_checked_dice_sequence = dice_window.recognition_sequence
                    dice_value = dice_window.dice_detector.filtered_dice_value
                    if has_value(dice_value) and 1 <= dice_value <= 6:
                        self.dice_value = dice_value
                        self.save_dice_check_image(dice_value)
                        self.lcd_display.submit("border", str(dice_value))
                    else:  # The pip count is invalid or has not stayed unchanged for the required interval.
                        self.show_status_message("Waiting for a stable dice count.")
            else:  # Wait for a dice observation newer than the cutoff.
                self.show_status_message("Waiting for a fresh dice observation.")

        if has_value(self.dice_value):
            self.retain_piece_plan_for_dice_value(self.dice_value)

        if has_value(self.dice_value) and self.verify_piece_fields_before_move():  # Verify fields, then select the plan.
            if self.piece_plans_by_dice_value:
                piece_moves_prepared = True
            else:  # Prepare the selected move if no plans were ready during rolling.
                piece_moves_prepared = self.prepare_piece_moves(dice_values=(self.dice_value,))
                if piece_moves_prepared:
                    self.request_piece_move_plan(self.dice_value)

            if piece_moves_prepared:
                self.report_completed_piece_plans(required_dice_value=self.dice_value)
                piece_plan = self.piece_plans_by_dice_value[self.dice_value]
                if piece_plan["game_moves"]:
                    plan_future = piece_plan["plan_future"]
                    if plan_future.done():
                        try:
                            plan_response = plan_future.result()
                        except Exception as error:
                            plan_response = None
                            planning_error = str(error)
                        else:  # The planning future completed without raising an exception.
                            planning_error = plan_response.message if has_value(plan_response) else "No planning response received."
                        if has_value(plan_response) and plan_response.success and plan_response.plan_id:
                            piece_plan["plan_future"] = None
                            self.use_existing_dice_value = False
                            self.selected_game_moves = list(piece_plan["game_moves"])
                            self.selected_piece_plan_id = plan_response.plan_id
                            self.board_observation_cutoff_timestamp = time.monotonic()
                            self.last_checked_observation_sequence = self.observation_sequence
                            self.set_state(State.moving_piece)
                            message = f"{self.current_player.capitalize()} rolled {self.dice_value}."
                            self.show_status_message(message)
                            logging.info("%s", message)
                        else:  # Rebuild a failed plan from a newer observation before trying again.
                            self.retry_piece_move_plan(piece_plan, planning_error)
                    else:  # The selected piece plan is still being calculated.
                        if helpers.has_timed_out(piece_plan["planning_deadline_timestamp"]):
                            raise RuntimeError(f"{piece_plan['description']}: planning timed out for roll {self.dice_value}.")
                        self.show_status_message(f"Rolled {self.dice_value}; waiting for its prepared plan.")
                else:  # This roll has no legal move; finish the turn without moving the robot.
                    self.append_service_message(f"{self.current_player.capitalize()} rolled {self.dice_value}; no legal move.")
                    self.use_existing_dice_value = False
                    self.finish_turn()

    def winning_player(self):
        return next((color for color, field_indices in self.piece_fields_by_color.items()
                     if color not in self.finished_player_colors and len(field_indices) == PIECES_PER_COLOR
                     and all(field in FINISH_FIELDS[color] for field in field_indices)), None)

    def declare_winner(self, color, *, completed_turn=False):
        self.finished_player_colors.add(color)
        self.completed_turn_before_winner_announcement |= completed_turn
        self.state_machine_timer.stop()
        self.initialize_action.setEnabled(False)
        self.update_model_action.setEnabled(False)
        self.show_status_message(f"{color.capitalize()} has won!")
        self.winner_announcement_timer.start()
        self.lcd_display.submit("text_backlight", ("NEW WINNER", color.upper()))

    def finish_winner_announcement(self):
        winner = self.winning_player()
        if has_value(winner):
            self.declare_winner(winner)
        else:  # Every newly finished player has received their announcement.
            completed_turn = self.completed_turn_before_winner_announcement
            self.completed_turn_before_winner_announcement = False
            remaining_player_colors = set(self.participating_player_colors()) - self.finished_player_colors
            if len(remaining_player_colors) <= 1:
                self.set_state(State.game_over)
                self.restore_idle_controls("Game over. Starting a new game automatically.")
                self.lcd_display.submit("text", ("Game Over", ""))
                self.state_machine_timer.start()
            elif has_no_value(self.current_player):
                self.restore_idle_controls("Pieces are centered. Choose the first player.")
                self.select_first_player()
                if has_value(self.current_player):
                    self.state_machine_timer.start()
            elif completed_turn or self.current_player in self.finished_player_colors:
                self.finish_turn()
                self.state_machine_timer.start()
            else:  # Board recovery keeps an unfinished player's current dice value.
                self.set_current_player(self.current_player)
                self.lcd_display.submit("border", str(self.dice_value) if has_value(self.dice_value) else "lines")
                self.resume_current_turn()

    def next_player(self):
        participating_player_colors = self.participating_player_colors()
        current_player_index = participating_player_colors.index(self.current_player)
        next_player_colors = (participating_player_colors[current_player_index + 1:]
                              + participating_player_colors[:current_player_index + 1])
        player = next((color for color in next_player_colors if color not in self.finished_player_colors), None)
        return player

    def finish_turn(self):
        roll_again_after_six = self.dice_value == 6 and self.current_player not in self.finished_player_colors
        if roll_again_after_six:
            message = f"{self.current_player.capitalize()} rolled a six and rolls again."
        else:  # Advance past every player who has already finished.
            self.set_current_player(self.next_player())
            message = f"{self.current_player.capitalize()}'s turn."
        self.dice_value = None
        self.operation_result_counter_before_roll = None
        self.selected_game_moves = None
        self.discard_piece_plans()
        if has_value(self.dice_roll_plan):
            self.dice_roll_plan["player"] = self.current_player
        self.set_state(State.rolling_dice, rolling_dice_again=roll_again_after_six)
        self.show_status_message(message)

    def choose_turn_moves(self, dice_value):
        """Choose an unblocked move, or return no moves when the roll cannot be used."""
        color = self.current_player
        if color not in self.piece_fields_by_color or dice_value not in range(1, 7):
            raise ValueError("Moving a piece needs a current player and a dice value from 1 to 6.")
        candidates = [(index, field) for index, field in enumerate(self.piece_fields_by_color[color])
                      if field >= 0 and field not in FINISH_FIELDS[color]]
        if not candidates:
            raise RuntimeError(f"No unfinished {color} piece has a known field. Update the model and initialize again.")
        can_leave_home = dice_value == 6 or (
            MOVE_PIECE_OUT_OF_HOME_WHEN_NO_PIECES_OUT
            and not any(field_index in MAIN_PATH_FIELDS for field_index in self.piece_fields_by_color[color]))
        candidates = [(index, field) for index, field in candidates
                      if field not in HOME_FIELDS[color] or can_leave_home]
        if START_FIELDS[color] in self.piece_fields_by_color[color]:
            candidates = [(index, field) for index, field in candidates if field not in HOME_FIELDS[color]]
        piece_by_occupied_field = {
            field: (owner, piece_index)
            for owner, field_indices in self.piece_fields_by_color.items()
            for piece_index, field in enumerate(field_indices) if field >= 0
        }
        own_fields = set(self.piece_fields_by_color[color])
        legal_moves = []
        for index, source in candidates:
            if source in HOME_FIELDS[color]:
                destination = START_FIELDS[color]
            elif source in MAIN_PATH_FIELDS:
                progress = (source - START_FIELDS[color]) % len(MAIN_PATH_FIELDS)
                if progress + dice_value < len(MAIN_PATH_FIELDS):
                    destination = MAIN_PATH_FIELDS[(source + dice_value) % len(MAIN_PATH_FIELDS)]
                else:  # The move enters the finish fields.
                    destination = next(
                        (field for field in FINISH_FIELDS[color] if field not in piece_by_occupied_field), None)
                    if has_no_value(destination):
                        raise RuntimeError(f"No free finish field for {color}.")
            else:  # The source field is outside the playable path.
                raise ValueError(f"The {color} piece at field {source} is outside its home and main path.")
            if destination not in own_fields:
                legal_moves.append((index, source, destination))
        game_moves = []
        if legal_moves:
            preferred_moves = [move for move in legal_moves if move[2] in FINISH_FIELDS[color]]
            if dice_value == 6 and not preferred_moves:
                if START_FIELDS[color] in own_fields:
                    preferred_moves = [move for move in legal_moves if move[1] == START_FIELDS[color]]
                else:  # A free start field or an opponent allows a piece to leave home.
                    preferred_moves = [move for move in legal_moves if move[1] in HOME_FIELDS[color]]
            index, source, destination = random.choice(preferred_moves or legal_moves)
            if destination in piece_by_occupied_field:
                owner, occupant_index = piece_by_occupied_field[destination]
                captured_piece_home_field = next(
                    (field for field in HOME_FIELDS[owner] if field not in piece_by_occupied_field), None)
                if has_no_value(captured_piece_home_field):
                    raise RuntimeError(f"No free home field for the captured {owner} piece.")
                game_moves.append((owner, occupant_index, destination, captured_piece_home_field))
            game_moves.append((color, index, source, destination))
        return game_moves

    def build_piece_plan_option(self, game_moves, observed_pieces):
        """Build ROS messages once for one candidate board-move sequence."""
        predicted_pieces = dict(observed_pieces)
        move_messages = []
        move_descriptions = []
        # Game moves are (color, piece index, source field, destination field) tuples.
        for color, index, _source, destination in game_moves:
            piece = predicted_pieces[color, index]
            description = f"Move {color.capitalize()} #{index + 1} to field {destination}"
            try:
                # Board fields become world positions in metres and UI angles in degrees.
                move_arguments = self.piece_move_parameters(piece, field_id=destination,
                                                            pieces=list(predicted_pieces.values()))
                # The adapter converts degrees to radians and returns a ROS PieceMove.
                move_message = self.sender.build_piece_move(**move_arguments)
            except ValueError as error:
                raise PieceMovePreparationError(
                    f"{description}: {error}", failed_move_index=len(move_messages)) from error
            move_messages.append(move_message)
            move_descriptions.append(description)
            # The next move observes the predicted placement, without changing camera data.
            predicted_pieces[color, index] = dataclasses.replace(
                piece, board_position=camera.board_window.FIELD_POSITIONS[destination].copy())
        # Board tuples update the model; message objects go unchanged to the service.
        return {"game_moves": game_moves, "move_messages": move_messages,
                "description": "; then ".join(move_descriptions) or "No legal move"}

    def request_piece_move_plan(self, dice_value):
        piece_plan = self.piece_plans_by_dice_value[dice_value]
        move_messages = piece_plan["move_messages"]
        if move_messages:
            if has_value(piece_plan.get("plan_future")):
                self.append_service_message(
                    f"Reusing piece planning for dice value {dice_value}: {piece_plan['description']}.")
            else:  # This move sequence has not been submitted for another dice outcome.
                retry_counter = piece_plan.get("planning_retry_counter", 0)
                piece_transfer_radius_multiplier = 0.5 * max(0, PIECE_PLAN_MAX_RETRIES - retry_counter) / PIECE_PLAN_MAX_RETRIES
                self.append_service_message(
                    f"Planning piece moves for dice value {dice_value}: {piece_plan['description']}. "
                    f"Temporary piece collision radius: {piece_transfer_radius_multiplier:.0%} of full radius.")
                # Identical outcomes share this dictionary, future, deadline, and plan ID.
                piece_plan["plan_future"] = self.sender.submit_piece_plan(
                    move_messages, use_home_start_state=self.state is State.rolling_dice,
                    piece_transfer_radius_multiplier=piece_transfer_radius_multiplier)
                piece_plan["planning_deadline_timestamp"] = time.monotonic() + PREPLAN_TIMEOUT_SECONDS
        else:  # A no-move outcome needs no ROS planning request.
            self.append_service_message(f"No legal move for dice value {dice_value}.")

    def report_completed_piece_plans(self, required_dice_value=None):
        """Log completed piece-planning results."""
        for dice_value, piece_plan in self.piece_plans_by_dice_value.items():
            if has_no_value(required_dice_value) or dice_value == required_dice_value:
                plan_future = piece_plan.get("plan_future")
                if (has_value(plan_future) and plan_future.done()
                        and piece_plan.get("last_reported_plan_future") is not plan_future):
                    piece_plan["last_reported_plan_future"] = plan_future
                    try:
                        plan_response = plan_future.result()
                    except Exception as error:
                        message = str(error)
                    else:  # The planning future returned without an exception.
                        message = plan_response.message if has_value(plan_response) else "No planning response received."
                    self.append_service_message(
                        f"Planning piece moves for dice value {dice_value}: {piece_plan['description']}: {message}")

    def retry_piece_move_plan(self, piece_plan, planning_error):
        retry_counter = piece_plan.get("planning_retry_counter", 0)
        if retry_counter >= PIECE_PLAN_MAX_RETRIES:
            raise RuntimeError(
                f"{piece_plan['description']}: planning failed for roll {self.dice_value} "
                f"after {retry_counter} retries: {planning_error}")
        retry_cutoff_timestamp = piece_plan.setdefault(
            "planning_retry_cutoff_timestamp", time.monotonic() + PIECE_PLAN_RETRY_DELAY_SECONDS)
        if (has_value(self.board_observation_received_timestamp)
                and self.board_observation_received_timestamp > retry_cutoff_timestamp):
            observed_pieces = self.observe_pieces_for_planning()
            if has_value(observed_pieces):
                retry_plan = self.build_piece_plan_option(piece_plan["game_moves"], observed_pieces)
                retry_plan["planning_retry_counter"] = retry_counter + 1
                self.discard_piece_plans()
                self.piece_plans_by_dice_value = {self.dice_value: retry_plan}
                self.append_service_message(
                    f"Retrying piece planning {retry_counter + 1}/{PIECE_PLAN_MAX_RETRIES}: "
                    f"{retry_plan['description']}. Previous failure: {planning_error}")
                self.request_piece_move_plan(self.dice_value)
        else:  # Keep the failed plan until an observation newer than the retry cutoff arrives.
            self.show_status_message(
                f"Rolled {self.dice_value}; waiting for a fresh board observation for planning retry "
                f"{retry_counter + 1}/{PIECE_PLAN_MAX_RETRIES}.")

    def observe_pieces_for_planning(self):
        """Collect a fresh, complete observation matching the modeled board fields."""
        board_observation_received_timestamp = self.board_observation_received_timestamp
        observed_pieces = None
        observed_fields_by_color = None
        if (self.piece_detection_enabled
                and helpers.is_timestamp_recent(board_observation_received_timestamp, camera.preview_dialog.MAX_FRAME_AGE_SECONDS)):
            observed_fields_by_color = self.assign_observed_pieces_to_fields()
        if (has_value(observed_fields_by_color) and all(
                set(observed_fields_by_color[color]) == set(field_indices)
                for color, field_indices in self.piece_fields_by_color.items())):
            observed_pieces_by_identity = {}
            all_pieces_observed = True
            for color, field_indices in self.piece_fields_by_color.items():
                for index, field in enumerate(field_indices):
                    if field >= 0:
                        piece = self.observed_piece(color, index)
                        if has_value(piece):
                            observed_pieces_by_identity[color, index] = piece
                        else:  # The modeled piece cannot be observed yet.
                            self.show_status_message(f"Waiting to observe {color} at field {field}.")
                            all_pieces_observed = False
                            break
                if not all_pieces_observed:
                    break
            if all_pieces_observed:
                observed_pieces = observed_pieces_by_identity
        else:  # During rolling, defer changed-field recovery until the dice value is confirmed.
            self.show_status_message("Waiting for a fresh board observation matching the modeled fields to prepare moves.")
        return observed_pieces

    def prepare_piece_moves(self, dice_values=range(1, 7)):
        observed_pieces = self.observe_pieces_for_planning()
        moves_prepared = has_value(observed_pieces)
        if moves_prepared:
            piece_plan_options_by_dice_value = {}
            for dice_value in dice_values:
                game_moves = self.choose_turn_moves(dice_value)
                candidate_piece_plan = self.build_piece_plan_option(game_moves, observed_pieces)
                matching_piece_plan = next(
                    (piece_plan for piece_plan in piece_plan_options_by_dice_value.values()
                     if piece_plan["game_moves"] == candidate_piece_plan["game_moves"]
                     and piece_plan["move_messages"] == candidate_piece_plan["move_messages"]), None)
                if has_value(matching_piece_plan):
                    piece_plan_options_by_dice_value[dice_value] = matching_piece_plan
                else:  # Keep a separate plan when either the game moves or ROS inputs differ.
                    piece_plan_options_by_dice_value[dice_value] = candidate_piece_plan
            self.piece_plans_by_dice_value = piece_plan_options_by_dice_value
        return moves_prepared

    def piece_ids(self):
        identities = super().piece_ids()
        for color, field_indices in self.piece_fields_by_color.items():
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

    def observed_piece(self, color, index):
        known_piece_indices = [piece_index for piece_index, field in enumerate(self.piece_fields_by_color[color]) if field >= 0]
        pieces = [piece for piece in self.board_observation.tracked_pieces if piece.color == color]
        matched_piece = None
        if len(pieces) == len(known_piece_indices) and not any(has_no_value(piece.board_position) for piece in pieces):
            observed_piece_positions = numpy.asarray([piece.board_position for piece in pieces], dtype=float)
            if observed_piece_positions.shape == (len(pieces), 3) and numpy.isfinite(observed_piece_positions).all():
                target_field_positions_xy = camera.board_window.FIELD_POSITIONS[
                    [self.piece_fields_by_color[color][piece_index] for piece_index in known_piece_indices], :2]
                distances = numpy.linalg.norm(
                    observed_piece_positions[:, None, :2] - target_field_positions_xy[None, :, :], axis=2)
                piece_indices, target_indices = scipy.optimize.linear_sum_assignment(distances)
                for piece_index, target_index in zip(piece_indices, target_indices):
                    if known_piece_indices[target_index] == index:
                        matched_piece = pieces[piece_index]
                        break
        return matched_piece

    def handle_moving_piece(self):
        if self.awaiting_piece_move_result:  # Apply the move result, then inspect every modeled piece.
            self.prepare_next_dice_roll()
            if (has_no_value(self.sender.pending_operation_future)
                    and self.sender.operation_result_counter > self.operation_result_counter_before_move):
                result = self.sender.last_operation_result
                if has_no_value(result):
                    raise RuntimeError("No piece-move result received.")
                completed_move_count = result.completed_moves
                if not 0 <= completed_move_count <= len(self.selected_game_moves):
                    raise RuntimeError("The robot returned an invalid completed-move count.")
                # These are board-field tuples, not ROS messages or world positions.
                for color, index, source, destination in self.selected_game_moves[:completed_move_count]:
                    self.piece_fields_by_color[color][index] = destination
                self.awaiting_piece_move_result = False
                if has_value(self._preview_frame):
                    self.show_frame(self._preview_frame)
                if completed_move_count:
                    move_descriptions = [f"{color.capitalize()} #{index + 1}: field {source} to {destination}"
                                         for color, index, source, destination in self.selected_game_moves[:completed_move_count]]
                    self.record_completion_event(
                        "piece_move_completed", result, description="; ".join(move_descriptions),
                        piece_count=completed_move_count)
                if result.success is not True:
                    raise RuntimeError(result.message)
                if completed_move_count != len(self.selected_game_moves):
                    raise RuntimeError("The robot did not complete all prepared moves.")
                self.start_piece_correction(completed_turn=True)
        else:  # Verify the board and request the selected move.
            if not self.paused and self.piece_detection_enabled:
                board_observation_received_timestamp = self.board_observation_received_timestamp
                if (has_value(board_observation_received_timestamp)
                        and board_observation_received_timestamp > self.board_observation_cutoff_timestamp
                        and helpers.is_timestamp_recent(board_observation_received_timestamp, camera.preview_dialog.MAX_FRAME_AGE_SECONDS)
                        and self.observation_sequence > self.last_checked_observation_sequence
                        and has_no_value(self.sender.pending_operation_future)):
                    self.last_checked_observation_sequence = self.observation_sequence
                    if self.verify_piece_fields_before_move():
                        if not self.selected_piece_plan_id or not self.selected_game_moves:
                            raise RuntimeError("No prepared move is available for this dice value.")
                        self.operation_result_counter_before_move = self.sender.operation_result_counter
                        message = self.sender.execute_piece_plan(
                            self.selected_piece_plan_id,
                            operation_description=self.piece_plans_by_dice_value[self.dice_value]["description"])
                        if has_no_value(self.sender.pending_operation_future):
                            raise RuntimeError(message)
                        self.awaiting_piece_move_result = True
                        self.discard_next_dice_plan()
                        self.prepare_next_dice_roll()
                        self.show_status_message(message)
            else:  # Resume the preview and enable piece detection before moving.
                self.show_status_message("Resume the board preview and turn on Pieces to move.")

    def verify_piece_fields_before_move(self):
        """Verify field assignments without restarting plans for coordinate changes."""
        fields_verified = False
        if (not self.paused and self.piece_detection_enabled
                and helpers.is_timestamp_recent(
                    self.board_observation_received_timestamp, camera.preview_dialog.MAX_FRAME_AGE_SECONDS)
                and has_no_value(self.sender.pending_operation_future)):
            observed_fields_by_color = self.assign_observed_pieces_to_fields()
            if has_value(observed_fields_by_color):
                piece_count_mismatch_messages = []
                participating_player_colors = self.participating_player_colors()
                for color in self.piece_fields_by_color:
                    observed_piece_count = sum(field >= 0 for field in observed_fields_by_color[color])
                    expected_piece_count = PIECES_PER_COLOR if color in participating_player_colors else 0
                    if observed_piece_count != expected_piece_count:
                        piece_count_mismatch_messages.append(
                            f"{color.capitalize()}: detected {observed_piece_count}, expected {expected_piece_count}")
                if not piece_count_mismatch_messages:
                    field_changes = []
                    model_updated_for_own_zones = False
                    for color, field_indices in self.piece_fields_by_color.items():
                        previous_fields = {field for field in field_indices if field >= 0}
                        observed_fields = {field for field in observed_fields_by_color[color] if field >= 0}
                        for own_zone_field_indices in (HOME_FIELDS[color], FINISH_FIELDS[color]):
                            previous_zone_field_indices = previous_fields.intersection(own_zone_field_indices)
                            observed_zone_field_indices = observed_fields.intersection(own_zone_field_indices)
                            if len(previous_zone_field_indices) == len(observed_zone_field_indices):
                                removed_field_indices = previous_zone_field_indices - observed_zone_field_indices
                                added_field_indices = sorted(observed_zone_field_indices - previous_zone_field_indices)
                                changed_piece_indices = [index for index, field in enumerate(field_indices)
                                                         if field in removed_field_indices]
                                for piece_index, field_index in zip(changed_piece_indices, added_field_indices):
                                    field_indices[piece_index] = field_index
                                    model_updated_for_own_zones = True
                        previous_fields = {field for field in field_indices if field >= 0}
                        if previous_fields != observed_fields:
                            previous_field_text = ", ".join(str(field) for field in sorted(previous_fields - observed_fields))
                            observed_field_text = ", ".join(str(field) for field in sorted(observed_fields - previous_fields))
                            field_changes.append(f"{color.capitalize()}: fields {previous_field_text} → {observed_field_text}.")
                    if model_updated_for_own_zones:
                        self.discard_piece_plans()
                        self.selected_game_moves = None
                        if has_value(self._preview_frame):
                            self.show_frame(self._preview_frame)
                    if field_changes:
                        message = "\n".join(field_changes)
                        self.state_machine_timer.stop()
                        self.restore_idle_controls(f"Board fields changed: {message}")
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
                        if dialog.clickedButton() is fix_button:
                            self.start_piece_correction()
                        elif dialog.clickedButton() is use_current_button:
                            self.piece_fields_by_color = observed_fields_by_color
                            if has_value(self._preview_frame):
                                self.show_frame(self._preview_frame)
                            winner = self.winning_player()
                            if has_value(winner):
                                self.declare_winner(winner)
                            else:  # Continue the current turn using the newly observed fields.
                                self.resume_current_turn()
                    elif model_updated_for_own_zones and self.state is State.moving_piece:
                        self.set_state(State.checking_dice)
                    else:  # The fields match; prepare a new plan if an own-zone relocation invalidated it.
                        fields_verified = True
                else:  # A missing or extra detection cannot establish a changed board assignment.
                    self.show_status_message(
                        "Waiting for matching piece counts. " + "; ".join(piece_count_mismatch_messages) + ".")
        else:  # Wait for a live board observation and an idle robot before checking assignments.
            self.show_status_message("Waiting for a fresh board observation and an idle robot to verify fields.")
        return fields_verified

    def handle_queued_piece_moves(self):
        motion_block_reason = self.sender.motion_safety_block_reason()
        if motion_block_reason:
            raise RuntimeError(motion_block_reason)
        if self.initial_homing_complete:
            if has_value(self.sender.node):
                if has_value(self.sender.tilt_range_tables):
                    if self.awaiting_piece_move_result:
                        self.handle_piece_batch_execution_result()
                    elif (has_value(self.active_piece_batch)
                          and has_value(self.active_piece_batch.plan_future)):
                        self.handle_piece_batch_planning_result()
                    else:  # Prepare or execute only from a new, complete board observation.
                        observed_pieces = self.fresh_observed_pieces_for_piece_moves()
                        if has_value(observed_pieces):
                            if has_value(self.active_piece_batch) and has_value(self.active_piece_batch.plan_id):
                                self.execute_piece_batch(observed_pieces)
                            else:  # Refresh targets and verify the previous batch before selecting another.
                                self.refresh_queued_piece_targets(observed_pieces)
                elif has_value(self.sender.tilt_range_tables_future):
                    self.show_status_message("Waiting for robot tilt ranges before moving pieces.")
                else:  # Tilt ranges cannot be obtained; stop without attempting movement.
                    raise RuntimeError(self.sender.tilt_table_status_message)
            else:  # ROS is unavailable; stop the queue.
                raise RuntimeError(self.sender.ros_initialization_error)
        else:  # Return home so every pickup can be measured in a clear camera frame.
            self.handle_initial_homing()

    def fresh_observed_pieces_for_piece_moves(self):
        observed_pieces = None
        if (not self.paused and self.piece_detection_enabled
                and helpers.is_timestamp_recent(
                    self.board_observation_received_timestamp, camera.preview_dialog.MAX_FRAME_AGE_SECONDS)
                and self.board_observation_received_timestamp > self.board_observation_cutoff_timestamp
                and self.observation_sequence > self.last_checked_observation_sequence
                and has_no_value(self.sender.pending_operation_future)):
            self.last_checked_observation_sequence = self.observation_sequence
            corrections = self.measure_piece_corrections()
            if has_value(corrections):
                observed_pieces = {
                    (piece.color, self.piece_fields_by_color[piece.color].index(field_index)): piece
                    for _distance_mm, piece, field_index in corrections
                }
        return observed_pieces

    def require_new_piece_move_observation(self):
        self.board_observation_cutoff_timestamp = time.monotonic()
        self.last_checked_observation_sequence = self.observation_sequence

    def refresh_queued_piece_targets(self, observed_pieces):
        if self.state is State.resetting_game:
            self.pending_piece_targets = self.home_piece_targets(observed_pieces, self.pending_piece_targets)
        else:  # Correction keeps displaced pieces and appends newly observed repairs.
            self.pending_piece_targets = self.piece_correction_targets(observed_pieces, self.pending_piece_targets)
        if has_value(self.active_piece_batch):
            piece_batch = self.active_piece_batch
            verified_targets = [target for target in piece_batch.piece_targets
                                if target not in self.pending_piece_targets]
            if verified_targets and self.state is State.fixing_pieces:
                self.record_fixed_pieces(verified_targets, piece_batch.execution_result)
            self.active_piece_batch = None
        if self.pending_piece_targets:
            self.request_next_piece_batch(observed_pieces)
        elif self.state is State.resetting_game:
            self.finish_game_reset()
        else:  # All correction targets have been verified by the fresh observation.
            self.finish_piece_corrections()

    def defer_failed_piece_moves(self, failed_move_index, message):
        piece_targets = self.active_piece_batch.piece_targets
        if 0 <= failed_move_index < len(piece_targets):
            failed_targets = [piece_targets[failed_move_index]]
        else:  # Without an identified failure, retry each batch member individually.
            failed_targets = piece_targets.copy()
        failed_target_set = set(failed_targets)
        self.pending_piece_targets = [target for target in self.pending_piece_targets
                                      if target not in failed_target_set]
        self.pending_piece_targets.extend(failed_targets)
        self.single_piece_retry_targets.update(failed_targets)
        self.active_piece_batch = None
        self.require_new_piece_move_observation()
        operation_description = "Reset" if self.state is State.resetting_game else "Piece correction"
        self.show_status_message(
            f"{operation_description} planning failed; moved {len(failed_targets)} piece(s) "
            f"to the back for individual retries. {message}")

    def request_next_piece_batch(self, observed_pieces):
        piece_batch = PieceMoveBatch(piece_targets=[])
        self.active_piece_batch = piece_batch
        for target in self.pending_piece_targets:
            if piece_batch.piece_targets and (
                    target in self.single_piece_retry_targets or len(piece_batch.piece_targets) == 4):
                break
            piece_batch.piece_targets.append(target)
            if target in self.single_piece_retry_targets:
                break
        game_moves = [(color, index, self.piece_fields_by_color[color][index], destination)
                      for color, index, destination in piece_batch.piece_targets]
        try:
            piece_plan = self.build_piece_plan_option(game_moves, observed_pieces)
        except PieceMovePreparationError as error:
            self.defer_failed_piece_moves(error.failed_move_index, str(error))
        else:  # Every move has a complete snapshot; submit one all-or-nothing batch.
            piece_batch.description = piece_plan["description"]
            piece_batch.piece_positions_at_planning = {
                identity: numpy.asarray(piece.board_position, dtype=float).copy()
                for identity, piece in observed_pieces.items()
            }
            try:
                piece_batch.plan_future = self.sender.submit_piece_plan(
                    piece_plan["move_messages"], use_home_start_state=False)
            except (OSError, ValueError, RuntimeError) as error:
                self.defer_failed_piece_moves(-1, str(error))
            else:  # Wait for the complete batch before starting any physical movement.
                piece_batch.planning_deadline_timestamp = time.monotonic() + PREPLAN_TIMEOUT_SECONDS
                self.require_new_piece_move_observation()
                operation_description = "Reset" if self.state is State.resetting_game else "Piece correction"
                self.show_status_message(
                    f"Planning {operation_description.lower()} of {len(piece_batch.piece_targets)} piece(s): "
                    f"{piece_batch.description}.")

    def handle_piece_batch_planning_result(self):
        piece_batch = self.active_piece_batch
        operation_description = "Reset" if self.state is State.resetting_game else "Piece correction"
        if piece_batch.plan_future.done():
            completed_plan_future, piece_batch.plan_future = piece_batch.plan_future, None
            try:
                plan_result = completed_plan_future.result()
            except Exception as error:
                self.defer_failed_piece_moves(-1, str(error))
            else:  # The response identifies the failed move when planning reached a piece.
                if has_value(plan_result) and plan_result.success:
                    if not plan_result.plan_id:
                        raise RuntimeError(f"{operation_description} planning succeeded without a plan ID.")
                    piece_batch.plan_id = plan_result.plan_id
                else:  # No move from a failed batch has executed.
                    self.defer_failed_piece_moves(
                        getattr(plan_result, "failed_move_index", -1),
                        plan_result.message if has_value(plan_result) else "No piece planning result received.")
        elif helpers.has_timed_out(piece_batch.planning_deadline_timestamp):
            self.cancel_piece_batch_plan()
            self.defer_failed_piece_moves(-1, f"{operation_description} planning timed out.")

    def execute_piece_batch(self, observed_pieces):
        piece_batch = self.active_piece_batch
        positions_unchanged = observed_pieces.keys() == piece_batch.piece_positions_at_planning.keys() and all(
            numpy.linalg.norm(piece.board_position - piece_batch.piece_positions_at_planning[identity]) * 1000
            <= PREPLAN_POSITION_TOLERANCE_MM for identity, piece in observed_pieces.items())
        if positions_unchanged:
            self.operation_result_counter_before_move = self.sender.operation_result_counter
            message = self.sender.execute_piece_plan(piece_batch.plan_id, operation_description=piece_batch.description)
            if has_no_value(self.sender.pending_operation_future):
                raise RuntimeError(message)
            piece_batch.plan_id = None
            self.awaiting_piece_move_result = True
            if self.state is State.fixing_pieces:
                self.show_piece_correction_motion(len(piece_batch.piece_targets))
            self.show_status_message(message)
        else:  # The board changed during planning; rebuild from the next fresh observation.
            self.cancel_piece_batch_plan()
            self.active_piece_batch = None
            self.require_new_piece_move_observation()
            operation_description = "Reset" if self.state is State.resetting_game else "Piece correction"
            self.show_status_message(
                f"Board changed during {operation_description.lower()} planning; planning again from fresh positions.")

    def handle_piece_batch_execution_result(self):
        if (has_no_value(self.sender.pending_operation_future)
                and self.sender.operation_result_counter > self.operation_result_counter_before_move):
            piece_batch = self.active_piece_batch
            result = self.sender.last_operation_result
            if has_no_value(result) or has_no_value(result.success):
                raise RuntimeError(result.message if has_value(result) else "No piece execution result; check the robot.")
            if not 0 <= result.completed_moves <= len(piece_batch.piece_targets):
                raise RuntimeError("The robot returned an invalid completed-move count.")
            for color, index, destination in piece_batch.piece_targets[:result.completed_moves]:
                self.piece_fields_by_color[color][index] = destination
                completed_target = self.pending_piece_targets.pop(0)
                # The fresh observation removes completed repairs and retains ineffective ones.
                self.pending_piece_targets.append(completed_target)
            operation_description = "Reset" if self.state is State.resetting_game else "Piece correction"
            if result.completed_moves:
                self.record_completion_event(
                    "piece_move_completed", result, piece_count=result.completed_moves,
                    description=operation_description + ": " + "; ".join(
                        f"{color.capitalize()} #{index + 1} to field {destination}"
                        for color, index, destination in piece_batch.piece_targets[:result.completed_moves]))
            if result.success is not True or result.completed_moves != len(piece_batch.piece_targets):
                raise RuntimeError(f"{operation_description} execution stopped; check the robot. " + result.message)
            piece_batch.execution_result = result
            self.awaiting_piece_move_result = False
            self.require_new_piece_move_observation()
            self.show_status_message(f"{operation_description} batch finished; waiting to see every piece again.")

    def handle_initial_homing(self):
        if has_value(self.operation_result_counter_before_homing):
            if (has_no_value(self.sender.pending_operation_future)
                    and self.sender.operation_result_counter > self.operation_result_counter_before_homing):
                result = self.sender.last_operation_result
                if has_no_value(result) or result.success is not True:
                    raise RuntimeError(result.message if has_value(result) else "No Home result received.")
                self.initial_homing_complete = True
                self.board_observation_cutoff_timestamp = time.monotonic()
                self.last_checked_observation_sequence = self.observation_sequence
        else:  # Request initial homing when the sender is idle.
            if has_no_value(self.sender.pending_operation_future):
                operation_result_counter = self.sender.operation_result_counter
                message = self.sender.move_arm_home()
                if has_no_value(self.sender.pending_operation_future):
                    raise RuntimeError(message)
                self.operation_result_counter_before_homing = operation_result_counter
                self.show_status_message("Returning arm home.")

    def measure_piece_corrections(self):
        """Return measured corrections, or None while modeled pieces cannot be matched."""
        corrections = []
        piece_observations_valid = True
        fresh_piece_ids = {
            id(track.piece) for track in self.piece_tracker.piece_tracks
            if track.visible and track.last_seen_timestamp > self.board_observation_cutoff_timestamp
        }
        for color, field_indices in self.piece_fields_by_color.items():
            known_field_indices = [field for field in field_indices if field >= 0]
            pieces = [piece for piece in self.board_observation.tracked_pieces if piece.color == color]
            if len(pieces) == len(known_field_indices):
                if pieces:
                    if not all(id(piece) in fresh_piece_ids for piece in pieces):
                        self.show_status_message(f"Waiting to see every {color} piece in a new camera frame.")
                        piece_observations_valid = False
                        break
                    if all(has_value(piece.board_position) for piece in pieces):
                        observed_piece_positions = numpy.asarray([piece.board_position for piece in pieces], dtype=float)
                        if (observed_piece_positions.shape == (len(pieces), 3)
                                and numpy.isfinite(observed_piece_positions).all()):
                            target_field_positions_xy = camera.board_window.FIELD_POSITIONS[known_field_indices, :2]
                            distances = numpy.linalg.norm(
                                observed_piece_positions[:, None, :2] - target_field_positions_xy[None, :, :], axis=2)
                            piece_indices, target_indices = scipy.optimize.linear_sum_assignment(distances)
                            for piece_index, target_index in zip(piece_indices, target_indices):
                                corrections.append((float(distances[piece_index, target_index]) * 1000,
                                                    pieces[piece_index], known_field_indices[target_index]))
                        else:  # The measured coordinates have an invalid shape or nonfinite values.
                            self.show_status_message("Waiting for valid measured piece positions.")
                            piece_observations_valid = False
                            break
                    else:  # Some observed pieces have no measured coordinates yet.
                        self.show_status_message("Waiting for measured piece positions in robot coordinates.")
                        piece_observations_valid = False
                        break
            else:  # Not all modeled pieces of this color were observed.
                self.show_status_message(
                    f"Waiting for matching piece counts. {color.capitalize()}: detected {len(pieces)}, "
                    f"expected {len(known_field_indices)}.")
                piece_observations_valid = False
                break
        return corrections if piece_observations_valid else None

    def piece_correction_targets(self, observed_pieces, pending_targets):
        """Keep displaced targets in queue order and append newly discovered corrections."""
        distances_mm_by_target = {}
        for (color, index), piece in observed_pieces.items():
            field_index = self.piece_fields_by_color[color][index]
            distance_mm = float(numpy.linalg.norm(
                piece.board_position[:2] - camera.board_window.FIELD_POSITIONS[field_index, :2])) * 1000
            if distance_mm > FIX_PIECE_THRESHOLD_MM:
                distances_mm_by_target[color, index, field_index] = distance_mm
        correction_targets = [target for target in pending_targets or () if target in distances_mm_by_target]
        for target in sorted(distances_mm_by_target, key=distances_mm_by_target.get, reverse=True):
            if target not in correction_targets:
                correction_targets.append(target)
                color, index, field_index = target
                self.append_service_message(
                    f"Queued {color.capitalize()} #{index + 1} at field {field_index} for correction "
                    f"({distances_mm_by_target[target]:.1f} mm off center).")
        return correction_targets

    def show_piece_correction_motion(self, piece_count):
        self.discard_next_dice_plan()
        player_text = self.current_player.upper() if has_value(self.current_player) else ""
        piece_label = "piece" if piece_count == 1 else "pieces"
        self.lcd_display.submit("reveal_text", ((player_text, f"fixing {piece_count} {piece_label}.."), 1, None))

    def record_fixed_pieces(self, verified_targets, operation_result):
        description = "; ".join(f"{color.capitalize()} #{index + 1} at field {field_index}"
                                for color, index, field_index in verified_targets)
        self.record_completion_event(
            "pieces_fixed", operation_result, piece_count=len(verified_targets),
            description="Verified centered: " + description)

    def finish_piece_corrections(self):
        self.cancel_queued_piece_moves()
        self.piece_correction_active = False
        completed_turn = self.completed_turn_before_piece_correction
        self.completed_turn_before_piece_correction = False
        winner = self.winning_player()
        if has_value(winner):
            self.declare_winner(winner, completed_turn=completed_turn)
        elif completed_turn:
            self.finish_turn()
        elif self.awaiting_first_roll_after_reset:
            self.awaiting_first_roll_after_reset = False
            participating_player_colors = self.participating_player_colors()
            if not participating_player_colors:
                raise RuntimeError("Cannot start after reset: no participating players.")
            self.set_current_player(random.choice(participating_player_colors))
            self.use_existing_dice_value = False
            self.dice_value = None
            self.operation_result_counter_before_roll = None
            self.set_state(State.rolling_dice)
            self.show_status_message(
                f"Reset complete. Randomly selected {self.current_player.capitalize()} to roll first.")
        elif has_value(self.current_player):
            self.resume_current_turn()
        else:  # No existing winner; choose the first player.
            self.restore_idle_controls("Pieces are centered. Choose the first player.")
            self.select_first_player()

    def draw_model(self, frame):
        frame = super().draw_model(frame)
        fields = numpy.asarray(self.board_observation.field_centers_px, dtype=float).reshape(-1, 2)
        result = frame
        if self.show_model and len(fields) >= 2:
            result = frame.copy()
            for color, field_indices in self.piece_fields_by_color.items():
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
        self.stop_dice_roll_image_recording()
        self.stop_piece_move_image_recording()
        self.cancel_queued_piece_moves()
        self.winner_announcement_timer.stop()
        self.motor_feedback_update_timer.stop()
        self.state_machine_timer.stop()
        self.discard_piece_plans()
        self.discard_next_dice_plan()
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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = camera.preview_dialog.create_application()
    with contextlib.ExitStack() as cleanup:
        board_source = cleanup.enter_context(camera.preview_dialog.VideoSource(camera.board_window.CAMERA_URL))
        dice_source = cleanup.enter_context(camera.preview_dialog.VideoSource(camera.dice_window.CAMERA_URL))
        sender = robot.robot_client.RobotClient()
        cleanup.callback(sender.close)
        dice_camera_window = camera.dice_window.DiceWindow(
            dice_source, settings_path=DICE_WINDOW_SETTINGS_JSON, title="Dice")
        cleanup.callback(dice_camera_window.close)
        dice_camera_window.closed.connect(dice_source.close)
        game_window = GameWindow(
            board_source, sender, dice_window=dice_camera_window,
            settings_path=BOARD_WINDOW_SETTINGS_JSON, title="Board")
        cleanup.callback(game_window.close)
        game_window.closed.connect(board_source.close)
        dice_camera_window.set_game_state(game_window.state.value)
        for window in (game_window, dice_camera_window):
            window.quit_action.triggered.disconnect(window.close)
            window.quit_action.triggered.connect(app.closeAllWindows)
            window.show()
        game_window.show_service_log()
        game_window.show_monitor()
        return app.exec_()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        logging.error("%s", error)
        sys.exit(1)
