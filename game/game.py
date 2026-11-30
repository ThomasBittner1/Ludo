"""Show the board and dice camera feeds with their saved calibration overlays.

Run: python game/game.py
"""

import contextlib
import logging
import pathlib
import sys

import cv2

import calibrate_board
import calibrate_dice
import preview_dialog


# Set each iPhone's MJPEG address here. Both start with the calibration camera URL.
BOARD_CAMERA_URL = preview_dialog.DEFAULT_URL
DICE_CAMERA_URL = preview_dialog.DEFAULT_URL

BOARD_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_board_game_preview.json"
DICE_PREVIEW_JSON = pathlib.Path(__file__).resolve().parent / "_dice_game_preview.json"


class BoardWindow(calibrate_board.GameWindow):
    def piece_settings(self):
        settings = super().piece_settings()
        return {**settings,
                "display_elements": {"contours": False, "lines": False,
                                     "labels": False, "base_centers": True},
                "blend_percents": {color: 0 for color in settings["colors"]}}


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
