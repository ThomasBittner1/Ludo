"""Show the board and dice camera feeds with their saved calibration overlays.

Run: python game/game.py
"""

import contextlib
import logging
import pathlib
import sys

import cv2
import numpy
import scipy.optimize

import calibrate_board
import calibrate_dice
import preview_dialog
import setup.piece_detection


# Set each iPhone's MJPEG address here. Both start with the calibration camera URL.
BOARD_CAMERA_URL = preview_dialog.DEFAULT_URL
DICE_CAMERA_URL = preview_dialog.DEFAULT_URL

BOARD_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_board_game_preview.json"
DICE_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_dice_game_preview.json"
PIECES_PER_COLOR = 4


def field_radii(fields):
    """Half the distance to each field's nearest neighbor, in camera pixels."""
    distances = numpy.linalg.norm(fields[:, None, :] - fields[None, :, :], axis=2)
    numpy.fill_diagonal(distances, numpy.inf)
    return distances.min(axis=1) / 2


class BoardWindow(calibrate_board.GameWindow):
    def __init__(self, *args, **kwargs):
        self.model = {
            "yellow": [-1, -1, -1, -1],
            "blue": [-1, -1, -1, -1],
            "green": [-1, -1, -1, -1],
            "red": [-1, -1, -1, -1],
        }
        self.show_model = True
        super().__init__(*args, **kwargs)

    def create_menus(self):
        value = self.saved_settings.get("show_model", True)
        self.show_model = value if isinstance(value, bool) else True
        super().create_menus()
        menu = self.menuBar().addMenu("&Model")
        action = menu.addAction("Update Model from Observation")
        action.triggered.connect(self.update_model_from_observation)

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
        if not self.show_pieces:
            self.statusBar().showMessage("Turn on View > Pieces before updating the model.")
            return
        fields = numpy.asarray(self.image.field_points, dtype=float).reshape(-1, 2)
        if self.frame is None or len(fields) < 2:
            self.statusBar().showMessage("Model unchanged: no mapped board observation is available.")
            return
        pieces = [piece for piece in self.image.pieces
                  if piece.color in self.model and numpy.isfinite(piece.center).all()]
        for color in self.model:
            if sum(piece.color == color for piece in pieces) > PIECES_PER_COLOR:
                self.statusBar().showMessage(f"Model unchanged: more than four {color} pieces observed.")
                return
        if len(pieces) > len(fields):
            self.statusBar().showMessage("Model unchanged: more pieces than available fields.")
            return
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

    def draw_model(self, frame):
        fields = numpy.asarray(self.image.field_points, dtype=float).reshape(-1, 2)
        if not self.show_model or len(fields) < 2:
            return frame
        result = frame.copy()
        radii = field_radii(fields)
        for color, positions in self.model.items():
            for field_index in positions:
                if 0 <= field_index < len(fields):
                    point = tuple(numpy.rint(fields[field_index]).astype(int))
                    radius = max(3, round(float(radii[field_index]) * 0.6))
                    cv2.circle(result, point, radius, setup.piece_detection.COLOR_BGR[color], 2, cv2.LINE_AA)
        return result

    def closeEvent(self, event):
        self.saved_settings["show_model"] = self.show_model
        super().closeEvent(event)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = preview_dialog.create_application()
    with contextlib.ExitStack() as cleanup:
        board_source = cleanup.enter_context(preview_dialog.VideoSource(BOARD_CAMERA_URL))
        dice_source = cleanup.enter_context(preview_dialog.VideoSource(DICE_CAMERA_URL))
        board_window = BoardWindow(
            board_source, calibration_mode=False, settings_path=BOARD_PREVIEW_JSON, title="Board")
        cleanup.callback(board_window.close)
        board_window.closed.connect(board_source.close)
        dice_window = calibrate_dice.DiceWindow(
            dice_source, calibration_mode=False, settings_path=DICE_PREVIEW_JSON, title="Dice")
        cleanup.callback(dice_window.close)
        dice_window.closed.connect(dice_source.close)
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
