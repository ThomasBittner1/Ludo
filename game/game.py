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

import calibrate_board
import calibrate_dice
import joint_offsets
import preview_dialog
import ros_scene
import setup.piece_detection

# Share the standalone LCD transport and background worker with the game.
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / "arduino_lcd"))
import lcd_worker


# Set each iPhone's MJPEG address here for the game.
BOARD_CAMERA_URL = "http://192.168.178.105:8080/mjpeg"
DICE_CAMERA_URL = "http://192.168.178.104:8080/mjpeg"

BOARD_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_board_game_preview.json"
DICE_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_dice_game_preview.json"
PIECES_PER_COLOR = 4
FIX_PIECE_THRESHOLD_MM = 8.0
MODEL_CIRCLE_RADIUS_PX = 9
DICE_READ_STABLE_SECONDS = 0.2
PREPLAN_POSITION_TOLERANCE_MM = 3.0
PREPLAN_TIMEOUT_SECONDS = 600.0
DICE_PLAN_TIMEOUT_SECONDS = 120.0
DICE_PLAN_OFFSET_TOLERANCE_DEGREES = 0.1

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
    rolling_dice = "rolling_dice"
    checking_dice = "checking_dice"
    moving_piece = "moving_piece"
    game_over = "game_over"


class BoardWindow(calibrate_board.GameWindow):
    state_changed = QtCore.pyqtSignal(str)

    def __init__(self, *args, dice_window=None, **kwargs):
        self.model = {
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
        self.read_existing_dice = False
        self.winner = None
        self.game_moves = None
        # Each roll keeps board tuples, ROS move messages and its planning future separate.
        self.prepared_outcomes = {}
        self.planning_positions = {}
        self.planning_model = None
        self.prepared_plan_id = None
        self.next_dice_plan = None
        self.roll_result_sequence = None
        self.checked_dice_sequence = -1
        self.dice_observe_after = 0.0
        self.dice_candidate = None
        self.dice_candidate_since = 0.0
        self.fixing_active = False
        self.home_ready = False
        self.home_result_sequence = None
        self.waiting_for_move = False
        self.move_result_sequence = None
        self.checked_observation_sequence = -1
        self.observe_after = 0.0
        super().__init__(*args, **kwargs)
        self.service_log_window = QtWidgets.QDialog(self)
        self.service_log_window.setWindowTitle("Service log")
        self.service_log_window.setAttribute(QtCore.Qt.WA_QuitOnClose, False)
        self.service_log_window.resize(1000, 550)
        self.service_log_text = QtWidgets.QPlainTextEdit()
        self.service_log_text.setReadOnly(True)
        log_layout = QtWidgets.QVBoxLayout(self.service_log_window)
        log_layout.addWidget(self.service_log_text)
        self.last_service_message = None
        self.statusBar().messageChanged.connect(self.append_service_message)
        self.append_service_message(self.statusBar().currentMessage())
        self.lcd_rows = ("Current player", "Waiting to start")
        self.lcd_display = lcd_worker.LcdWorker(self, rows=self.lcd_rows)
        self.lcd_display.message.connect(lambda message: logging.info("LCD: %s", message))
        self.lcd_display.start()
        self.set_game_state(self.state.value)
        current_panel = QtWidgets.QGroupBox("Motor current (mA)")
        current_layout = QtWidgets.QHBoxLayout(current_panel)
        self.motor_current_labels = {}
        for joint, name in ros_scene.MOTOR_CURRENT_LABELS:
            label = QtWidgets.QLabel(f"{name}: unavailable")
            current_layout.addWidget(label)
            self.motor_current_labels[joint] = label
        self.controls_layout.addWidget(current_panel)
        self.current_timer = QtCore.QTimer(self)
        self.current_timer.setInterval(100)
        self.current_timer.timeout.connect(self.update_motor_currents)
        self.current_timer.start()
        self.state_timer = QtCore.QTimer(self)
        self.state_timer.setInterval(100)
        self.state_timer.timeout.connect(self.tick_state_machine)
        self.state_timer.start()

    def update_motor_currents(self):
        readings = self.sender.motor_current_values()
        for joint, name in ros_scene.MOTOR_CURRENT_LABELS:
            value = readings.get(joint)
            text = "unavailable" if value is None else f"{value:+.0f} mA"
            self.motor_current_labels[joint].setText(f"{name}: {text}")

    def set_current_player(self, color):
        self.current_player = color
        self.update_lcd_display()

    def update_lcd_display(self, dice_value=None):
        player = self.current_player.capitalize() if self.current_player else "Waiting to start"
        if self.current_player and dice_value is not None:
            player += f" rolled {dice_value}"
        rows = ("Current player", player)
        if rows != self.lcd_rows:
            self.lcd_rows = rows
            self.lcd_display.submit("text", rows)

    def append_service_message(self, message, *, player=None):
        player = self.current_player if player is None else player
        label = f"{player.capitalize()} turn" if player else "Setup"
        entry = (label, message)
        if not message or entry == self.last_service_message:
            return
        self.last_service_message = entry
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

    def set_state(self, state):
        self.state = state
        self.set_game_state(state.value)
        self.state_changed.emit(state.value)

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

    def create_view_menu(self, options):
        options = tuple((label, attribute, "Shift+M" if attribute == "mask_enabled" else key)
                        for label, attribute, key in options)
        return super().create_view_menu((*options, ("Model", "show_model", "M")))

    def piece_settings(self):
        settings = super().piece_settings()
        return {**settings,
                "display_elements": {"contours": False, "lines": False,
                                     "labels": False, "base_centers": True},
                "blend_percents": {color: 0 for color in settings["colors"]}}

    def update_model_from_observation(self):
        """Replace the model using piece centers in the currently displayed snapshot."""
        if self.fixing_active or (self.state in (State.rolling_dice, State.checking_dice, State.moving_piece)
                                  and self.state_timer.isActive()):
            self.statusBar().showMessage("Model targets stay fixed while a game turn is running.")
            return False
        if not self.show_pieces:
            self.statusBar().showMessage("Turn on View > Pieces before updating the model.")
            return False
        fields = numpy.asarray(self.image.field_points, dtype=float).reshape(-1, 2)
        if self.frame is None or len(fields) < 2:
            self.statusBar().showMessage("Model unchanged: no mapped board observation is available.")
            return False
        pieces = [piece for piece in self.image.pieces
                  if piece.color in self.model and numpy.isfinite(piece.center).all()]
        for color in self.model:
            if sum(piece.color == color for piece in pieces) > PIECES_PER_COLOR:
                self.statusBar().showMessage(f"Model unchanged: more than four {color} pieces observed.")
                return False
        if len(pieces) > len(fields):
            self.statusBar().showMessage("Model unchanged: more pieces than available fields.")
            return False
        observed = {color: [] for color in self.model}
        if pieces:
            centers = numpy.asarray([piece.center for piece in pieces], dtype=float)
            distances = numpy.linalg.norm(centers[:, None, :] - fields[None, :, :], axis=2)
            piece_indices, field_indices = scipy.optimize.linear_sum_assignment(distances)
            for piece_index, field_index in zip(piece_indices, field_indices):
                observed[pieces[piece_index].color].append(int(field_index))
        for color, positions in observed.items():
            positions.sort()
            self.model[color] = positions + [-1] * (PIECES_PER_COLOR - len(positions))
        if self._preview_frame is not None:
            self.show_frame(self._preview_frame)
        count = sum(len(positions) for positions in observed.values())
        total = len(self.model) * PIECES_PER_COLOR
        self.statusBar().showMessage(f"Model updated from observation: {count}/{total} pieces assigned to fields.")
        return True

    def initialize(self):
        if self.fixing_active or self.waiting_for_move:
            return
        if self.state in (State.rolling_dice, State.checking_dice, State.moving_piece) and self.state_timer.isActive():
            self.statusBar().showMessage("Wait for the current turn to finish before initializing.")
            return
        if self.paused:
            self.statusBar().showMessage("Resume the board preview before initializing.")
            return
        if self.image.projection is None or self.image.projection.pose is None:
            self.statusBar().showMessage("Initialization needs a board pose. Keep the ArUco markers visible.")
            return
        if not self.update_model_from_observation():
            return
        if not any(field >= 0 for positions in self.model.values() for field in positions):
            self.statusBar().showMessage("Initialization needs at least one observed piece.")
            return
        if self.sender.pending is not None:
            self.statusBar().showMessage("Wait for the current robot request before initializing.")
            return
        if self.sender.tilt_ranges is None and self.sender.future_getTiltRangeTables is None:
            self.statusBar().showMessage(self.sender.error or self.sender.tilt_error)
            return
        self.set_current_player(None)
        self.dice_value = None
        self.read_existing_dice = False
        self.winner = None
        self.game_moves = None
        self.discard_piece_plans()
        self.discard_next_dice_plan()
        self.roll_result_sequence = None
        self.set_state(State.fixing_pieces)
        self.fixing_active = True
        self.home_ready = False
        self.home_result_sequence = None
        self.checked_observation_sequence = self.observation_sequence
        self.observe_after = time.monotonic()
        self.initialize_action.setEnabled(False)
        self.update_model_action.setEnabled(False)
        self.state_timer.start()
        self.statusBar().showMessage("fixing_pieces: waiting for a fresh board observation.")

    def restore_idle_controls(self, message):
        self.discard_piece_plans()
        self.discard_next_dice_plan()
        self.fixing_active = False
        self.waiting_for_move = False
        self.initialize_action.setEnabled(True)
        self.update_model_action.setEnabled(True)
        self.statusBar().showMessage(message)
        logging.info("%s", message)

    def select_first_player(self):
        dialog = QtWidgets.QMessageBox(self)
        dialog.setWindowTitle("First player")
        dialog.setIcon(QtWidgets.QMessageBox.Question)
        dialog.setText("Which player should go first?")
        players = {dialog.addButton(color.capitalize(), QtWidgets.QMessageBox.AcceptRole): color
                   for color in self.model}
        dialog.addButton(QtWidgets.QMessageBox.Cancel)
        dialog.exec_()
        self.set_current_player(players.get(dialog.clickedButton()))
        if self.current_player is not None:
            dice_dialog = QtWidgets.QMessageBox(self)
            dice_dialog.setWindowTitle("First dice roll")
            dice_dialog.setIcon(QtWidgets.QMessageBox.Question)
            dice_dialog.setText("Roll the dice again, or use the value currently showing?")
            roll_button = dice_dialog.addButton("Roll dice", QtWidgets.QMessageBox.AcceptRole)
            read_button = dice_dialog.addButton("Use current dice", QtWidgets.QMessageBox.ActionRole)
            dice_dialog.addButton(QtWidgets.QMessageBox.Cancel)
            dice_dialog.exec_()
            if dice_dialog.clickedButton() not in (roll_button, read_button):
                self.set_current_player(None)
                self.statusBar().showMessage("Game start cancelled.")
                return
            self.read_existing_dice = dice_dialog.clickedButton() is read_button
            self.dice_value = None
            self.roll_result_sequence = None
            self.initialize_action.setEnabled(False)
            self.update_model_action.setEnabled(False)
            if self.read_existing_dice:
                self.dice_candidate = None
                self.dice_observe_after = time.monotonic()
                self.checked_dice_sequence = -1
                if self.dice_window is not None:
                    self.dice_window.hough_preview.reset_tracking()
                self.set_state(State.checking_dice)
                self.statusBar().showMessage("checking_dice: reading the current dice without rolling.")
            else:
                self.set_state(State.rolling_dice)
                self.statusBar().showMessage(f"rolling_dice: finding dice for {self.current_player.capitalize()}.")

    def tick_state_machine(self):
        if not self.timer.isActive():
            self.state_timer.stop()
            self.restore_idle_controls(self.statusBar().currentMessage())
            return
        try:
            if self.state is State.not_initialized:
                if (self.sender.tilt_ranges is not None
                        and self.observation_received_at is not None
                        and time.monotonic() - self.observation_received_at <= preview_dialog.MAX_FRAME_AGE):
                    self.initialize()
            elif self.state is State.fixing_pieces and self.fixing_active:
                self.handle_fixing_pieces()
            elif self.state is State.rolling_dice:
                self.handle_rolling_dice()
            elif self.state is State.checking_dice:
                self.handle_checking_dice()
            elif self.state is State.moving_piece:
                self.handle_moving_piece()
        except (OSError, ValueError, RuntimeError) as error:
            self.state_timer.stop()
            self.restore_idle_controls(f"{self.state.value} stopped: {error}")

    def fresh_dice_frame(self):
        view = self.dice_window
        return (not self.paused and view is not None and view.timer.isActive() and not view.paused
                and view.frame is not None and view.hough_preview.frame is view.frame
                and view.frame_received_at is not None
                and time.monotonic() - view.frame_received_at <= preview_dialog.MAX_FRAME_AGE)

    def discard_piece_plans(self):
        try:
            self.sender.discard_plans(plan_ids=(self.prepared_plan_id,))
        except Exception as error:
            self.append_service_message(f"Discarding the selected piece plan failed: {error}")
        self.prepared_plan_id = None
        for roll_outcome in self.prepared_outcomes.values():
            plan_future = roll_outcome.get("plan_future")
            if plan_future is not None:
                try:
                    self.sender.cancel_piece_plan(plan_future)
                except Exception as error:
                    self.append_service_message(f"Cancelling piece planning failed: {error}")
        self.prepared_outcomes.clear()

    def discard_next_dice_plan(self, reason=None):
        if self.next_dice_plan is None:
            return
        dice_plan, self.next_dice_plan = self.next_dice_plan, None
        plan_future = dice_plan.get("plan_future")
        if plan_future is not None:
            try:
                self.sender.cancel_dice_plan(plan_future)
            except Exception as error:
                self.append_service_message(f"Cancelling dice planning failed: {error}")
        if reason:
            self.append_service_message("Next dice roll: " + reason + "; planning again when rolling.",
                                        player=dice_plan.get("player"))

    def request_dice_plan(self, position, offsets, *, speculative=False, player=None):
        plan_future = self.sender.submit_dice_plan(position, joint_offsets=offsets)
        self.next_dice_plan = {"plan_future": plan_future, "speculative": speculative,
                               "position": numpy.asarray(position, dtype=float).copy(),
                               "offsets": offsets.copy(), "deadline": time.monotonic() + DICE_PLAN_TIMEOUT_SECONDS,
                               "reported": False, "player": player}

    def prepare_next_dice_roll(self):
        if self.next_dice_plan is not None:
            self.update_next_dice_plan()
            return
        if not self.prepared_plan_id:
            return
        player = (self.current_player if self.dice_value == 6 else
                  PLAYER_ORDER[(PLAYER_ORDER.index(self.current_player) + 1) % len(PLAYER_ORDER)])
        try:
            if not self.fresh_dice_frame():
                return
            view = self.dice_window
            center = view.hough_preview.center
            position = None if center is None else view.dice_position(center)
            if position is None:
                return
            offsets = numpy.round(joint_offsets.interpolate(position, view.offset_mapping), 3)
            self.request_dice_plan(position, offsets, speculative=True, player=player)
        except Exception as error:
            self.next_dice_plan = {"plan_future": None, "reported": True, "speculative": True,
                                   "error": str(error), "player": player}
            self.append_service_message(f"Planning next dice roll failed: {error}. Will plan when rolling.", player=player)
            return
        self.append_service_message("Planning next dice roll while moving the piece.", player=player)

    def update_next_dice_plan(self):
        dice_plan = self.next_dice_plan
        if dice_plan is None or dice_plan["reported"]:
            return
        plan_future = dice_plan["plan_future"]
        try:
            if not plan_future.done():
                if time.monotonic() < dice_plan["deadline"]:
                    return
                self.sender.cancel_dice_plan(plan_future)
                raise TimeoutError("Dice planning timed out.")
            plan_response = plan_future.result()
            if plan_response is None or not plan_response.success or not plan_response.plan_id:
                raise RuntimeError(plan_response.message if plan_response is not None else "No planning response received.")
            dice_plan["plan_response"] = plan_response
        except Exception as error:
            dice_plan["error"] = str(error)
            self.append_service_message(f"Planning dice roll failed: {error}.", player=dice_plan.get("player"))
        dice_plan["reported"] = True
        if "plan_response" in dice_plan:
            self.append_service_message("Planning dice roll: complete dice task planned.", player=dice_plan.get("player"))

    def next_dice_roll_plan(self, position, offsets):
        """Return a validated planning response, or None while planning."""
        self.update_next_dice_plan()
        dice_plan = self.next_dice_plan
        if dice_plan is not None and "position" in dice_plan and (
                numpy.linalg.norm(numpy.asarray(position) - dice_plan["position"]) * 1000 > PREPLAN_POSITION_TOLERANCE_MM
                or not numpy.allclose(offsets, dice_plan["offsets"], rtol=0.0,
                                      atol=DICE_PLAN_OFFSET_TOLERANCE_DEGREES)):
            self.discard_next_dice_plan("dice position or calibration changed after planning")
            dice_plan = None
        if dice_plan is not None and dice_plan["reported"] and "plan_response" not in dice_plan:
            if not dice_plan["speculative"]:
                raise RuntimeError(dice_plan.get("error", "Dice planning failed."))
            self.discard_next_dice_plan()
            dice_plan = None
        if dice_plan is None:
            self.request_dice_plan(position, offsets, player=self.current_player)
            return None
        if not dice_plan["reported"]:
            self.statusBar().showMessage("rolling_dice: waiting for the prepared dice plan.")
            return None
        return dice_plan["plan_response"]

    def handle_rolling_dice(self):
        if self.roll_result_sequence is not None:
            self.update_prepared_plans()
            if self.sender.pending is not None or self.sender.result_sequence <= self.roll_result_sequence:
                self.statusBar().showMessage("rolling_dice: waiting for the robot to finish.")
                return
            result = self.sender.last_result
            if result is None or result.success is not True:
                raise RuntimeError(result.message if result is not None else "No dice-roll result received.")
            self.dice_window.hough_preview.reset_tracking()
            self.dice_observe_after = time.monotonic()
            self.checked_dice_sequence = self.dice_window.sequence
            self.dice_candidate = None
            self.set_state(State.checking_dice)
            self.statusBar().showMessage("checking_dice: waiting for a stable dice value.")
            return
        winner = self.winning_player()
        if winner is not None:
            self.declare_winner(winner)
            return
        if self.sender.pending is not None:
            self.statusBar().showMessage("rolling_dice: waiting for the current robot request.")
            return
        if not self.fresh_dice_frame():
            self.statusBar().showMessage("rolling_dice: waiting for a live, unpaused dice view.")
            return
        view = self.dice_window
        center = view.hough_preview.center
        position = None if center is None else view.dice_position(center)
        if position is None:
            self.statusBar().showMessage("rolling_dice: waiting to locate the dice inside the bowl.")
            return
        offsets = numpy.round(joint_offsets.interpolate(position, view.offset_mapping), 3)
        plan_response = self.next_dice_roll_plan(position, offsets)
        if plan_response is None or not self.prepare_roll_outcomes():
            return
        sequence = self.sender.result_sequence
        message = self.sender.execute_dice_plan(plan_response.plan_id)
        if self.sender.pending is None:
            raise RuntimeError(message)
        # Every candidate starts from the same home state and board observation.
        # Only the game waits for roll success before executing the chosen plan.
        self.next_dice_plan = None
        self.roll_result_sequence = sequence
        for value in self.prepared_outcomes:
            self.start_piece_plan(value)
        view.hough_preview.reset_tracking()
        self.statusBar().showMessage("rolling_dice: " + message)

    def handle_checking_dice(self):
        if self.dice_value is None:
            view = self.dice_window
            if not self.fresh_dice_frame() or view.frame_received_at <= self.dice_observe_after:
                self.dice_candidate = None
                self.statusBar().showMessage("checking_dice: waiting for a fresh dice observation.")
                return
            if view.sequence <= self.checked_dice_sequence:
                return
            self.checked_dice_sequence = view.sequence
            tracks = view.hough_preview.dot_tracks
            count = len(tracks)
            if not 1 <= count <= 6 or any(not track.visible or not track.confirmed for track in tracks):
                self.dice_candidate = None
                self.statusBar().showMessage("checking_dice: waiting for all dice pips to stabilize.")
                return
            if count != self.dice_candidate:
                self.dice_candidate = count
                self.dice_candidate_since = view.frame_received_at
                return
            if view.frame_received_at - self.dice_candidate_since < DICE_READ_STABLE_SECONDS:
                return
            self.dice_value = count
            self.update_lcd_display(count)
        count = self.dice_value
        if self.read_existing_dice and not self.prepared_outcomes:
            if not self.prepare_roll_outcomes(dice_values=(count,)):
                return
            self.start_piece_plan(count)
        self.update_prepared_plans(required_value=count)
        roll_outcome = self.prepared_outcomes[count]
        plan_future = roll_outcome["plan_future"]
        if not plan_future.done():
            if time.monotonic() >= roll_outcome["deadline"]:
                raise RuntimeError(f"{roll_outcome['description']}: planning timed out for roll {count}.")
            progress = (f" (home option {roll_outcome['attempt']}/{roll_outcome['attempt_count']})"
                        if roll_outcome["attempt_count"] > 1 else "")
            self.statusBar().showMessage(f"checking_dice: rolled {count}; waiting for its prepared plan{progress}.")
            return
        try:
            plan_response = plan_future.result()
        except Exception as error:
            raise RuntimeError(f"{roll_outcome['description']}: planning failed for roll {count}: {error}") from error
        if plan_response is None:
            raise RuntimeError(f"{roll_outcome['description']}: no plan was returned for roll {count}.")
        if not plan_response.success or not plan_response.plan_id:
            attempts = (f"All {roll_outcome['attempt_count']} home options failed. "
                        if roll_outcome["attempt_count"] > 1 else "")
            raise RuntimeError(f"{attempts}{roll_outcome['description']}: planning failed for roll {count}: {plan_response.message}")
        for value, unused_outcome in self.prepared_outcomes.items():
            if value != count and unused_outcome.get("plan_future") is not None:
                self.sender.cancel_piece_plan(unused_outcome["plan_future"])
        roll_outcome["plan_future"] = None
        self.prepared_outcomes = {count: roll_outcome}
        self.read_existing_dice = False
        self.game_moves = list(roll_outcome["game_moves"])
        self.prepared_plan_id = plan_response.plan_id
        self.observe_after = time.monotonic()
        self.checked_observation_sequence = self.observation_sequence
        self.set_state(State.moving_piece)
        message = f"moving_piece: {self.current_player.capitalize()} rolled {self.dice_value}."
        self.statusBar().showMessage(message)
        logging.info("%s", message)

    def winning_player(self):
        return next((color for color, positions in self.model.items()
                     if len(positions) == PIECES_PER_COLOR
                     and all(field in FINISH_FIELDS[color] for field in positions)), None)

    def declare_winner(self, color):
        self.winner = color
        self.state_timer.stop()
        self.restore_idle_controls(f"{color.capitalize()} has won!")
        self.set_state(State.game_over)
        QtWidgets.QMessageBox.information(self, "Game over", f"{color.capitalize()} has won!")

    def choose_game_moves(self, dice_value):
        """Choose an unblocked move, preferring entry into a finish field."""
        color = self.current_player
        if color not in self.model or dice_value not in range(1, 7):
            raise ValueError("Moving a piece needs a current player and a dice value from 1 to 6.")
        candidates = [(index, field) for index, field in enumerate(self.model[color])
                      if field >= 0 and field not in FINISH_FIELDS[color]]
        if START_FIELDS[color] in self.model[color]:
            candidates = [(index, field) for index, field in candidates if field not in HOME_FIELDS[color]]
        if not candidates:
            raise RuntimeError(f"No unfinished {color} piece has a known field. Update the model and initialize again.")
        occupied = {field: (owner, piece_index) for owner, positions in self.model.items()
                    for piece_index, field in enumerate(positions) if field >= 0}
        own_fields = set(self.model[color])
        legal_moves = []
        for index, source in candidates:
            if source in HOME_FIELDS[color]:
                destination = START_FIELDS[color]
            elif source in MAIN_PATH_FIELDS:
                progress = (source - START_FIELDS[color]) % len(MAIN_PATH_FIELDS)
                if progress + dice_value >= len(MAIN_PATH_FIELDS):
                    destination = next((field for field in FINISH_FIELDS[color] if field not in occupied), None)
                    if destination is None:
                        raise RuntimeError(f"No free finish field for {color}.")
                else:
                    destination = MAIN_PATH_FIELDS[(source + dice_value) % len(MAIN_PATH_FIELDS)]
            else:
                raise ValueError(f"The {color} piece at field {source} is outside its home and main path.")
            if destination not in own_fields:
                legal_moves.append((index, source, destination))
        if not legal_moves:
            raise RuntimeError(f"No legal move for {color}: every destination is occupied by its own pieces.")
        finishing = [move for move in legal_moves if move[2] in FINISH_FIELDS[color]]
        index, source, destination = random.choice(finishing or legal_moves)
        game_moves = []
        if destination in occupied:
            owner, occupant_index = occupied[destination]
            home = next((field for field in HOME_FIELDS[owner] if field not in occupied), None)
            if home is None:
                raise RuntimeError(f"No free home field for the captured {owner} piece.")
            game_moves.append((owner, occupant_index, destination, home))
        game_moves.append((color, index, source, destination))
        return game_moves

    def home_move_options(self, game_moves):
        """Expand interchangeable home pieces and empty capture-return fields."""
        color, index, source, destination = game_moves[-1]
        player_moves = [game_moves[-1]]
        if source in HOME_FIELDS[color]:
            player_moves.extend((color, other_index, field, destination)
                                for other_index, field in enumerate(self.model[color])
                                if other_index != index and field in HOME_FIELDS[color])
        prefixes = [game_moves[:-1]]
        if len(game_moves) == 2:
            owner, occupant_index, occupied_field, _home = game_moves[0]
            occupied = {field for positions in self.model.values() for field in positions if field >= 0}
            prefixes = [[(owner, occupant_index, occupied_field, home)]
                        for home in HOME_FIELDS[owner] if home not in occupied]
        return [prefix + [move] for move in player_moves for prefix in prefixes]

    def build_piece_plan_option(self, game_moves, observed_pieces):
        """Build ROS messages once for one candidate board-move sequence."""
        predicted_pieces = dict(observed_pieces)
        move_messages = []
        move_descriptions = []
        # Game moves are (color, piece index, source field, destination field) tuples.
        for color, index, source, destination in game_moves:
            piece = predicted_pieces[color, index]
            description = f"Move {color.capitalize()} #{index + 1} to field {destination}"
            try:
                # Board fields become world positions in metres and UI angles in degrees.
                move_arguments = self.piece_move_parameters(piece, field_id=destination,
                                                            pieces=list(predicted_pieces.values()))
                # The adapter converts degrees to radians and returns a ROS PieceMove.
                move_message = self.sender.build_piece_move(**move_arguments)
            except ValueError as error:
                raise ValueError(f"{description}: {error}") from error
            move_messages.append(move_message)
            move_descriptions.append(description)
            # The next move observes the predicted placement, without changing camera data.
            predicted_pieces[color, index] = dataclasses.replace(
                piece, board_position=calibrate_board.FIELD_POSITIONS[destination].copy())
        # Board tuples update the model; message objects go unchanged to the service.
        return {"game_moves": game_moves, "move_messages": move_messages,
                "description": "; then ".join(move_descriptions)}

    def piece_plan_option(self, value):
        roll_outcome = self.prepared_outcomes[value]
        home = any(source in HOME_FIELDS[color] or destination in HOME_FIELDS[color]
                   for color, _index, source, destination in roll_outcome["game_moves"])
        return f"{'home option' if home else 'option'} {roll_outcome['attempt']}/{roll_outcome['attempt_count']}"

    def start_piece_plan(self, value):
        roll_outcome = self.prepared_outcomes[value]
        move_messages = roll_outcome["move_messages"]
        self.append_service_message(
            f"Planning Roll {value}: trying {self.piece_plan_option(value)}: {roll_outcome['description']}.")
        # Submission returns a future; its successful response contains the plan ID.
        roll_outcome["plan_future"] = self.sender.submit_piece_plan(move_messages)
        roll_outcome["deadline"] = time.monotonic() + PREPLAN_TIMEOUT_SECONDS

    def update_prepared_plans(self, required_value=None):
        """Log completed plans and try another home option after a planning failure."""
        for value, roll_outcome in self.prepared_outcomes.items():
            if required_value is not None and value != required_value:
                continue
            plan_future = roll_outcome.get("plan_future")
            if plan_future is None or not plan_future.done() or roll_outcome.get("reported_plan_future") is plan_future:
                continue
            roll_outcome["reported_plan_future"] = plan_future
            try:
                plan_response = plan_future.result()
            except Exception as error:
                plan_response = None
                message = str(error)
            else:
                message = plan_response.message if plan_response is not None else "No planning response received."
            success = plan_response is not None and plan_response.success and plan_response.plan_id
            if success:
                message = "Complete piece task planned"
            self.append_service_message(
                f"Planning Roll {value}: {self.piece_plan_option(value)}: {roll_outcome['description']}: {message}")
            if success or not roll_outcome["alternatives"]:
                continue
            alternative = roll_outcome["alternatives"].pop(0)
            roll_outcome.update(alternative)
            roll_outcome["attempt"] += 1
            self.start_piece_plan(value)

    def prepare_roll_outcomes(self, dice_values=range(1, 7)):
        received_at = self.observation_received_at
        if (not self.show_pieces or received_at is None
                or time.monotonic() - received_at > preview_dialog.MAX_FRAME_AGE):
            self.statusBar().showMessage("rolling_dice: waiting for a fresh board observation to prepare moves.")
            return False
        observed_pieces = {}
        for color, positions in self.model.items():
            for index, field in enumerate(positions):
                if field < 0:
                    continue
                piece = self.observed_piece(color, index)
                if piece is None:
                    self.statusBar().showMessage(f"rolling_dice: waiting to observe {color} at field {field}.")
                    return False
                observed_pieces[color, index] = piece
        roll_outcomes = {}
        for value in dice_values:
            options = []
            failure = None
            for game_moves in self.home_move_options(self.choose_game_moves(value)):
                try:
                    option = self.build_piece_plan_option(game_moves, observed_pieces)
                except ValueError as error:
                    failure = error
                    self.append_service_message(f"Planning Roll {value}: {error}")
                else:
                    options.append(option)
            if not options:
                raise ValueError(f"No move option could be prepared for roll {value}: {failure}") from failure
            roll_outcomes[value] = {**options[0], "alternatives": options[1:],
                               "attempt": 1, "attempt_count": len(options)}
        # Captures also involve a home field through their first move.
        self.prepared_outcomes = dict(sorted(roll_outcomes.items(), key=lambda item: any(
            source in HOME_FIELDS[color] or destination in HOME_FIELDS[color]
            for color, _index, source, destination in item[1]["game_moves"])))
        self.planning_positions = {key: piece.board_position.copy() for key, piece in observed_pieces.items()}
        self.planning_model = {color: list(positions) for color, positions in self.model.items()}
        return True

    def piece_ids(self):
        identities = super().piece_ids()
        for color, positions in self.model.items():
            pieces = [piece for piece in self.image.pieces if piece.color == color]
            known = [index for index, field in enumerate(positions)
                     if 0 <= field < len(calibrate_board.FIELD_POSITIONS)]
            located = [(piece, numpy.asarray(piece.board_position, dtype=float)) for piece in pieces
                       if piece.board_position is not None]
            located = [(piece, position) for piece, position in located
                       if position.shape == (3,) and numpy.isfinite(position).all()]
            if not known or not located:
                continue
            measured = numpy.asarray([position[:2] for _piece, position in located])
            targets = calibrate_board.FIELD_POSITIONS[[positions[index] for index in known], :2]
            distances = numpy.linalg.norm(measured[:, None, :] - targets[None, :, :], axis=2)
            piece_indices, target_indices = scipy.optimize.linear_sum_assignment(distances)
            matched = {id(located[piece_index][0]): known[target_index] + 1
                       for piece_index, target_index in zip(piece_indices, target_indices)}
            used = set(matched.values())
            identities.update(matched)
            for piece in pieces:
                if id(piece) in matched:
                    continue
                identity = identities.get(id(piece), 1)
                if identity in used:
                    identity = next(value for value in range(1, len(pieces) + len(known) + 1)
                                    if value not in used)
                identities[id(piece)] = identity
                used.add(identity)
        return identities

    def observed_piece(self, color, index):
        known = [piece_index for piece_index, field in enumerate(self.model[color]) if field >= 0]
        pieces = [piece for piece in self.image.pieces if piece.color == color]
        if len(pieces) != len(known) or any(piece.board_position is None for piece in pieces):
            return None
        measured = numpy.asarray([piece.board_position for piece in pieces], dtype=float)
        if measured.shape != (len(pieces), 3) or not numpy.isfinite(measured).all():
            return None
        targets = calibrate_board.FIELD_POSITIONS[[self.model[color][piece_index] for piece_index in known], :2]
        distances = numpy.linalg.norm(measured[:, None, :2] - targets[None, :, :], axis=2)
        piece_indices, target_indices = scipy.optimize.linear_sum_assignment(distances)
        for piece_index, target_index in zip(piece_indices, target_indices):
            if known[target_index] == index and distances[piece_index, target_index] * 1000 <= FIX_PIECE_THRESHOLD_MM:
                return pieces[piece_index]
        return None

    def handle_moving_piece(self):
        if self.waiting_for_move:
            self.prepare_next_dice_roll()
            if self.sender.pending is not None or self.sender.result_sequence <= self.move_result_sequence:
                return
            result = self.sender.last_result
            if result is None:
                raise RuntimeError("No piece-move result received.")
            completed = result.completed_moves
            if not 0 <= completed <= len(self.game_moves):
                raise RuntimeError("The robot returned an invalid completed-move count.")
            # These are board-field tuples, not ROS messages or world positions.
            for color, index, source, destination in self.game_moves[:completed]:
                self.model[color][index] = destination
            self.waiting_for_move = False
            if self._preview_frame is not None:
                self.show_frame(self._preview_frame)
            if result.success is not True:
                raise RuntimeError(result.message)
            if completed != len(self.game_moves):
                raise RuntimeError("The robot did not complete all prepared moves.")
            winner = self.winning_player()
            if winner is not None:
                self.declare_winner(winner)
                return
            if self.dice_value == 6:
                message = f"{self.current_player.capitalize()} rolled a six and rolls again."
            else:
                self.set_current_player(PLAYER_ORDER[(PLAYER_ORDER.index(self.current_player) + 1) % len(PLAYER_ORDER)])
                message = f"{self.current_player.capitalize()}'s turn."
            self.dice_value = None
            self.update_lcd_display()
            self.roll_result_sequence = None
            self.game_moves = None
            self.discard_piece_plans()
            self.set_state(State.rolling_dice)
            self.statusBar().showMessage("rolling_dice: " + message)
            return
        winner = self.winning_player()
        if winner is not None:
            self.declare_winner(winner)
            return
        if self.paused or not self.show_pieces:
            self.statusBar().showMessage("Resume the board preview and turn on Pieces to move.")
            return
        received_at = self.observation_received_at
        if (received_at is None or received_at <= self.observe_after
                or time.monotonic() - received_at > preview_dialog.MAX_FRAME_AGE
                or self.observation_sequence <= self.checked_observation_sequence):
            return
        if self.sender.pending is not None:
            return
        self.checked_observation_sequence = self.observation_sequence
        if self.model != self.planning_model:
            raise RuntimeError("The board model changed after planning. Initialize again.")
        for (color, index), position in self.planning_positions.items():
            piece = self.observed_piece(color, index)
            if piece is None:
                self.statusBar().showMessage(f"moving_piece: waiting to verify the {color} pieces.")
                return
            if numpy.linalg.norm(piece.board_position - position) * 1000 > PREPLAN_POSITION_TOLERANCE_MM:
                raise RuntimeError("A board piece moved after planning. Initialize again.")
        if not self.prepared_plan_id or not self.game_moves:
            raise RuntimeError("No prepared move is available for this dice value.")
        self.move_result_sequence = self.sender.result_sequence
        message = self.sender.execute_piece_plan(
            self.prepared_plan_id, description=self.prepared_outcomes[self.dice_value]["description"])
        if self.sender.pending is None:
            raise RuntimeError(message)
        self.waiting_for_move = True
        self.discard_next_dice_plan()
        self.prepare_next_dice_roll()
        self.statusBar().showMessage("moving_piece: " + message)

    def handle_fixing_pieces(self):
        if not self.home_ready:
            if self.home_result_sequence is None:
                if self.sender.pending is not None:
                    return
                sequence = self.sender.result_sequence
                message = self.sender.move_arm_home()
                if self.sender.pending is None:
                    raise RuntimeError(message)
                self.home_result_sequence = sequence
                self.statusBar().showMessage("fixing_pieces: returning arm and gripper home.")
                return
            if self.sender.pending is not None or self.sender.result_sequence <= self.home_result_sequence:
                return
            result = self.sender.last_result
            if result is None or result.success is not True:
                raise RuntimeError(result.message if result is not None else "No Home result received.")
            self.home_ready = True
            self.observe_after = time.monotonic()
            self.checked_observation_sequence = self.observation_sequence
            return
        if self.waiting_for_move:
            if self.sender.pending is not None or self.sender.result_sequence <= self.move_result_sequence:
                return
            result = self.sender.last_result
            if result.success is not True:
                self.restore_idle_controls(f"Piece correction stopped: {result.message}")
                return
            self.waiting_for_move = False
            self.checked_observation_sequence = self.observation_sequence
            self.observe_after = time.monotonic()
            self.statusBar().showMessage("Move finished; waiting for a fresh board observation.")
            return
        if self.paused or not self.show_pieces:
            self.statusBar().showMessage("Resume the board preview and turn on Pieces to continue fixing.")
            return
        received_at = self.observation_received_at
        if (received_at is None or received_at <= self.observe_after
                or time.monotonic() - received_at > preview_dialog.MAX_FRAME_AGE
                or self.observation_sequence <= self.checked_observation_sequence):
            return
        self.checked_observation_sequence = self.observation_sequence
        corrections = []
        for color, positions in self.model.items():
            field_indices = [field for field in positions if field >= 0]
            pieces = [piece for piece in self.image.pieces if piece.color == color]
            if len(pieces) != len(field_indices):
                self.statusBar().showMessage(f"Waiting to observe all modeled {color} pieces.")
                return
            if not pieces:
                continue
            if any(piece.board_position is None for piece in pieces):
                self.statusBar().showMessage("Waiting for measured piece positions in robot coordinates.")
                return
            measured = numpy.asarray([piece.board_position for piece in pieces], dtype=float)
            if measured.shape != (len(pieces), 3) or not numpy.isfinite(measured).all():
                self.statusBar().showMessage("Waiting for valid measured piece positions.")
                return
            targets = calibrate_board.FIELD_POSITIONS[field_indices, :2]
            distances = numpy.linalg.norm(measured[:, None, :2] - targets[None, :, :], axis=2)
            piece_indices, target_indices = scipy.optimize.linear_sum_assignment(distances)
            for piece_index, target_index in zip(piece_indices, target_indices):
                corrections.append((float(distances[piece_index, target_index]) * 1000,
                                    pieces[piece_index], field_indices[target_index]))
        if not corrections:
            self.statusBar().showMessage("Waiting for modeled pieces to be observed.")
            return
        distance_mm, piece, field_index = max(corrections, key=lambda correction: correction[0])
        if distance_mm <= FIX_PIECE_THRESHOLD_MM:
            self.restore_idle_controls("Pieces are centered. Choose the first player.")
            self.select_first_player()
            return
        if self.sender.node is None:
            self.restore_idle_controls(f"Cannot fix pieces: {self.sender.error}")
            return
        if self.sender.pending is not None:
            return
        if self.sender.tilt_ranges is None:
            if self.sender.future_getTiltRangeTables is None:
                self.restore_idle_controls(f"Cannot fix pieces: {self.sender.tilt_error}")
            else:
                self.statusBar().showMessage("Waiting for robot tilt ranges before fixing pieces.")
            return
        self.move_result_sequence = self.sender.result_sequence
        if not self.move_piece(piece, field_id=field_index):
            self.restore_idle_controls(self.statusBar().currentMessage())
            return
        self.waiting_for_move = True
        self.statusBar().showMessage(
            f"fixing_pieces: moving {self.piece_name(piece)} to field {field_index} ({distance_mm:.1f} mm off center).")

    def draw_model(self, frame):
        frame = super().draw_model(frame)
        fields = numpy.asarray(self.image.field_points, dtype=float).reshape(-1, 2)
        if not self.show_model or len(fields) < 2:
            return frame
        result = frame.copy()
        for color, positions in self.model.items():
            for field_index in positions:
                if 0 <= field_index < len(fields):
                    point = tuple(numpy.rint(fields[field_index]).astype(int))
                    cv2.circle(result, point, MODEL_CIRCLE_RADIUS_PX,
                               setup.piece_detection.COLOR_BGR[color], 2, cv2.LINE_AA)
        return result

    def closeEvent(self, event):
        self.current_timer.stop()
        self.state_timer.stop()
        self.discard_piece_plans()
        self.discard_next_dice_plan()
        self.lcd_display.requestInterruption()
        if not self.lcd_display.wait(6500):
            event.ignore()
            QtCore.QTimer.singleShot(500, self.close)
            return
        self.service_log_window.close()
        self.saved_settings["show_model"] = self.show_model
        super().closeEvent(event)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = preview_dialog.create_application()
    with contextlib.ExitStack() as cleanup:
        board_source = cleanup.enter_context(preview_dialog.VideoSource(BOARD_CAMERA_URL))
        dice_source = cleanup.enter_context(preview_dialog.VideoSource(DICE_CAMERA_URL))
        sender = ros_scene.PieceSender()
        cleanup.callback(sender.close)
        dice_window = calibrate_dice.DiceWindow(
            dice_source, calibration_mode=False, settings_path=DICE_PREVIEW_JSON, title="Dice")
        cleanup.callback(dice_window.close)
        dice_window.closed.connect(dice_source.close)
        board_window = BoardWindow(
            board_source, sender, dice_window=dice_window, calibration_mode=False,
            settings_path=BOARD_PREVIEW_JSON, title="Board")
        cleanup.callback(board_window.close)
        board_window.closed.connect(board_source.close)
        board_window.state_changed.connect(dice_window.set_game_state)
        dice_window.set_game_state(board_window.state.value)
        for window in (board_window, dice_window):
            window.quit_action.triggered.disconnect(window.close)
            window.quit_action.triggered.connect(app.closeAllWindows)
            window.show()
        board_window.show_service_log()
        return app.exec_()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        logging.error("%s", error)
        sys.exit(1)
