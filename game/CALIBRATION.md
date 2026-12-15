# Board and dice calibration

Run `game/.venv/bin/python game/board_calibrate.py` or
`game/.venv/bin/python game/dice_calibrate.py`. At startup, choose:

- **Live camera** for normal camera calibration.
- **First image from each sequence** to sample each saved recording folder.
- **All saved images** to browse every frame in those folders.

Saved board images come from `game/recordings/clear_board_images/`; saved dice images come
from `game/recordings/clear_dice_images/`. Neither calibration launcher records video or
uses a movie-playback switch. Monitor still opens recorded videos through its
existing playback controls.

The saved-image browser has image stepping, a slider, red key markers, key jumps,
key deletion, and **Refresh folders**. Use **Left/Right** to step, **K** to mark a
key, and **B/N** to jump to the previous/next key (or sequence boundary). Dragging
the slider shows raw images; calibration runs when you release it. Calibration
sliders continue to update the selected still. **Ctrl++/Ctrl+-** control zoom.
Window size, zoom, pan, selected image, and keys are restored on the next launch.

`board_window.py` contains the board geometry, frame detection, and board preview;
`board_calibrate.py` adds the calibration controls. `dice_window.py` displays dice
observations from the Qt-independent `DiceDetector` in `dice_detection.py`, while
`dice_calibrate.py` owns its sliders and diagnostic views. `bowl_widget.py` holds
the editable bowl-image widget. Live frames, saved images, and Monitor playback
use the same `process_frame(frame, sequence, observation_timestamp)` entry point.
The game reads tracked piece positions from the window's `board_observation`
record. Its piece positions and projected geometry also supply the board image
widget's drawing and selection targets.

Board and dice previews automatically crop to the board or bowl and all four
ArUco markers, with a 5% margin on each side. The crop is acquired when all four
markers and valid geometry are available, then stays fixed for that input. Until
then the full image is used. Covered markers and camera movement do not change
the crop; restart the input after moving the camera. A resolution change resets
it, and each independent saved image gets its own crop when analyzed. Cropping
preserves the original pixel scale and camera coordinates. Game, calibration,
and Monitor previews share this behavior. New game PNGs save this cropped region;
MP4 videos continue recording the full camera image.

Cropped training folders include `crop.json`. Keep this metadata with the
training images. When opening a cropped training PNG, calibration places it at
its original offset on an original-sized black canvas, then shows and analyzes
only the saved crop. Camera intrinsics stay
unchanged. Existing full-frame images without metadata continue opening normally.
Dice-check PNGs contain just the detected die with a 3-pixel margin, saved for
visual review without labels or JSON sidecars.

Saved-image mode opens neither a camera nor a ROS connection. Robot controls are
disabled. The tools use the normal calibration settings, so **Save (S)** updates
the real board/piece or dice calibration; **Reload (R)** reloads them. The dice
still-image detector displays pips immediately, without temporal settling/voting
that requires a sequence of live frames.

In dice calibration's **All saved images** mode, **Find next unstable sequence**
searches the complete current sequence and then moves forward through later
folders. It stops at the first folder where no valid dice number (1–6) occurs in
more than 95% of its images. Exactly 95% is flagged; unreadable images and missing
or invalid readings count in the total without qualifying as a dominant number.
The result shows the classification counts and leaves the cursor on that sequence.
Press again to continue after the match, or change calibration to check it again.
**Stop search** cancels the search. Calibration controls are held fixed while it
runs, and later sequences are not analyzed after finding a match.

Image-browser preferences are saved separately in `_board_images_preview.json`
and `_dice_images_preview.json`; both are ignored by Git. The calibration tools
use the shared slider and image-discovery code in `image_sequence_browser.py`.

## Piece calibration and bad-count keys

Board calibration and the game use `setup/piece_detection.py` and
`setup/pieces_colors.json`. The ML detector, controls, and saved calibration have
been copied into these normal modules; they never import or read the ML folder.

Each color supports 1–4 positive groups combined with OR, plus 0–4 **Cancel
Groups** that subtract pixels. Groups have independent enable checkboxes,
HSV/Lab ranges, **Copy from**, single-pixel **Pick** (±10%), and **Isolate** for
previewing one group. Escape or right-click cancels Pick. Contour filters apply
to each color's resulting mask; mask cleanup and geometry controls remain shared
under **All piece colors**.

The transferred calibration currently uses one positive group per color and no
Cancel Groups. Its cleanup values are opening 2 px, closing 3 px and median blur
13 px. **Base center position** is 19% directly from the symmetry-line midpoint
toward the base endpoint, matching ML; ambiguous base directions use the midpoint.
Unused group slots are retained without contributing to detection.

In either saved-board-image mode, **Set Key on bad counts** scans the loaded
image collection with a snapshot of the current calibration. It replaces keys
with images where any color has a nonzero count other than four (zero is allowed).
The scan ignores temporary Isolate previews, reports progress and skipped images,
and supports **Cancel scan**. Closing waits for the current image to finish and
saves the keys. The scanner lives in `board_calibrate.py` and has no ML dependency.
