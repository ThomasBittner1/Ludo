"""Show the board and dice camera feeds with their saved calibration overlays.

Run: python game/game.py
"""

import contextlib
import enum
import logging
import pathlib
import sys
import time

import cv2
import numpy
import scipy.optimize
from PyQt5 import QtCore
from PyQt5 import QtWidgets

import calibrate_board
import calibrate_dice
import preview_dialog
import ros_scene
import setup.piece_detection


# Set each iPhone's MJPEG address here for the game.
BOARD_CAMERA_URL = "http://192.168.178.105:8080/mjpeg"
DICE_CAMERA_URL = "http://192.168.178.104:8080/mjpeg"

BOARD_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_board_game_preview.json"
DICE_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_dice_game_preview.json"
PIECES_PER_COLOR = 4
FIX_PIECE_THRESHOLD_MM = 8.0
MODEL_CIRCLE_RADIUS_PX = 9


class State(enum.Enum):
    not_initialized = "not_initialized"
    fixing_pieces = "fixing_pieces"
    rolling_dice = "rolling_dice"
    checking_dice = "checking_dice"
    moving_piece = "moving_piece"


class BoardWindow(calibrate_board.GameWindow):
    state_changed = QtCore.pyqtSignal(str)

    def __init__(self, *args, **kwargs):
        self.model = {
            "yellow": [-1, -1, -1, -1],
            "blue": [-1, -1, -1, -1],
            "green": [-1, -1, -1, -1],
            "red": [-1, -1, -1, -1],
        }
        self.show_model = True
        self.state = State.not_initialized
        self.current_player = None
        self.fixing_active = False
        self.waiting_for_move = False
        self.move_result_sequence = None
        self.checked_observation_sequence = -1
        self.observe_after = 0.0
        super().__init__(*args, **kwargs)
        self.set_game_state(self.state.value)
        self.state_timer = QtCore.QTimer(self)
        self.state_timer.setInterval(100)
        self.state_timer.timeout.connect(self.tick_state_machine)
        self.state_timer.start()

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
        if self.fixing_active:
            self.statusBar().showMessage("Model targets stay fixed while correcting pieces.")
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
        self.current_player = None
        self.set_state(State.fixing_pieces)
        self.fixing_active = True
        self.checked_observation_sequence = self.observation_sequence
        self.observe_after = time.monotonic()
        self.initialize_action.setEnabled(False)
        self.update_model_action.setEnabled(False)
        self.statusBar().showMessage("fixing_pieces: waiting for a fresh board observation.")

    def stop_fixing(self, message):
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
        self.current_player = players.get(dialog.clickedButton())
        if self.current_player is not None:
            self.statusBar().showMessage(f"{self.current_player.capitalize()} goes first.")

    def tick_state_machine(self):
        if not self.timer.isActive():
            self.state_timer.stop()
            self.stop_fixing(self.statusBar().currentMessage())
            return
        try:
            if self.state is State.fixing_pieces and self.fixing_active:
                self.fixing_pieces()
        except (OSError, ValueError, RuntimeError) as error:
            self.stop_fixing(f"Piece correction stopped: {error}")

    def fixing_pieces(self):
        if self.waiting_for_move:
            if self.sender.pending is not None or self.sender.result_sequence <= self.move_result_sequence:
                return
            result = self.sender.last_result
            if result.success is not True:
                self.stop_fixing(f"Piece correction stopped: {result.message}")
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
            self.stop_fixing("Ready, let's implement the other states")
            self.select_first_player()
            return
        if self.sender.node is None:
            self.stop_fixing(f"Cannot fix pieces: {self.sender.error}")
            return
        if self.sender.pending is not None:
            return
        if self.sender.tilt_ranges is None:
            if self.sender.future_getTiltRangeTables is None:
                self.stop_fixing(f"Cannot fix pieces: {self.sender.tilt_error}")
            else:
                self.statusBar().showMessage("Waiting for robot tilt ranges before fixing pieces.")
            return
        self.move_result_sequence = self.sender.result_sequence
        if not self.move_piece(piece, field_id=field_index):
            self.stop_fixing(self.statusBar().currentMessage())
            return
        self.waiting_for_move = True
        self.statusBar().showMessage(
            f"fixing_pieces: moving {piece.color} to field {field_index} ({distance_mm:.1f} mm off center).")

    def draw_model(self, frame):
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
        self.state_timer.stop()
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
        board_window = BoardWindow(
            board_source, sender, calibration_mode=False, settings_path=BOARD_PREVIEW_JSON, title="Board")
        cleanup.callback(board_window.close)
        board_window.closed.connect(board_source.close)
        dice_window = calibrate_dice.DiceWindow(
            dice_source, calibration_mode=False, settings_path=DICE_PREVIEW_JSON, title="Dice")
        cleanup.callback(dice_window.close)
        dice_window.closed.connect(dice_source.close)
        board_window.state_changed.connect(dice_window.set_game_state)
        dice_window.set_game_state(board_window.state.value)
        for window in (board_window, dice_window):
            window.quit_action.triggered.disconnect(window.close)
            window.quit_action.triggered.connect(app.closeAllWindows)
            window.show()
        return app.exec_()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        logging.error("%s", error)
        sys.exit(1)
