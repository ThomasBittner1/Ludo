# Monitor recordings

Every start of `game.py` creates a new session directory in `game/monitor/`
and opens the **Monitor** window. The full recording continues until the game window closes,
including while the game is idle or the graph window is hidden.
Reopen the window using **Windows → Monitor** in the board window.
Press **Q** to close the viewer. During a live game this hides the window while
recording continues; closing the standalone viewer stops its video playback.

The two plots show signed current in mA and internal temperature in °C, with one
color per motor. Feedback is sampled by the game's 100 ms timer; actual intervals
depend on processing load. Both currents and temperatures come passively from
`/dynamic_joint_states`. The real-robot launch includes `Present Temperature` in
each motor's normal grouped sensor feedback. Missing or stale readings appear as
gaps, and their cells in the session log are empty rather than zero.

Do not poll the DYNAMIXEL `get_dxl_data` service for telemetry with the installed
driver: its service callback runs inside the control loop and can block it until
the read request times out. Python-side asynchronous requests do not prevent
that control-loop stall. Temperature values remain unavailable with an older
robot launch that does not publish the temperature interface; there is no service
polling fallback.

The live graph refreshes twice per second and retains the most recent 6,000
samples (about ten minutes). **Follow latest 2 minutes** keeps the newest data in
view; disable it to zoom and pan through the retained history. The session log keeps the
entire session regardless of the graph's view or history limit.

The session log (`main.csv`) includes the UTC timestamp, elapsed seconds, game state, player,
and all five motors' current and temperature readings. Session directory names use UTC. A background
writer flushes about once per second and saves all queued samples on normal exit.
The recording path appears in both the graph window and the service log.

## USB camera and synchronized playback

The live window automatically selects the external USB camera (currently the
Sonix USB 2.0 Camera), shows its feed, and records up to 15 frames per second at
1280×720 when supported. Camera capture, video encoding, and saved-video decoding
run in background threads. Closing the live window hides it while recording
continues; reopen it from **Windows → Monitor**.

Each session keeps its related files in `game/monitor/<UTC timestamp>/`:

- `main.csv`: session log containing sensor samples and completion events.
- `monitor.mp4` and `monitor.frames.csv`: external USB camera video and frame timing.
- `board.mp4` and `board.frames.csv`: board camera video and frame timing.
- `dice.mp4` and `dice.frames.csv`: dice camera video and frame timing.

That is seven files when all three cameras record, or five with only the board
and dice cameras. Each frame index stores the frame number, elapsed session time,
and video part number. Longer sessions add `monitor.part002.mp4`,
`board.part002.mp4`, `dice.part002.mp4`, and later numbered parts as needed.
The board and dice recorders use the camera streams already opened by the game.
All MP4 videos retain the full camera frame.

Each entry into `rolling_dice` also saves cropped board-camera training images as lossless
PNGs at up to 15 frames per second. Each roll gets a folder named after its local
start time, such as `game/clear_board_images/2026_12_13__10_01_33/`. Images use
that folder's timestamp followed by a frame number starting at zero:
`2026_12_13__10_01_33_0.png`, `2026_12_13__10_01_33_1.png`, and so on. If the timestamp
is already used, microseconds are appended with an underscore to keep the folder
and image names unique. Each folder also contains `crop.json`, storing the
original image dimensions and fixed crop bounds in pixels.
Capture includes the whole rolling state, including planning waits, and ends when
that state ends, the game stops after an error, or the game window closes. Pausing
or hiding a preview keeps the same sequence recording from the camera, without
detection overlays. Images are written in a background thread.

Each entry into `moving_piece` similarly saves cropped dice-camera PNGs under
`game/clear_dice_images/`, with the same timestamped folders, numbered filenames,
and frame rate. Only the first three seconds of that phase are recorded. The
sequence also stops if the piece-moving state ends sooner, the game stops, or the
game window closes. Both training-image roots are ignored by Git.

PNG capture waits until the corresponding preview has acquired its fixed crop;
it never falls back to saving full frames. The three-second dice-image deadline
still starts when the piece-moving phase begins. Each sequence keeps one crop;
a changed crop reports an error and ends that image sequence without stopping
play. Keep `crop.json` with the images so calibration can restore the original
pixel coordinates without changing camera intrinsics. Older full-frame PNGs
without metadata remain supported.

Each accepted dice reading also saves one cropped PNG in
`game/dice_checks/<count>/`, with subfolders `1` through `6` created as needed.
The folder is chosen using the accepted lookback count. Existing images in the
root folder stay in place.
It captures just the detected die at the moment the game accepts the reading,
using the current yellow-die outline's bounding box with a 3-pixel margin clipped
to the camera image. The PNG keeps the original pixels, without resizing, labels,
or detection overlays. The folder and filename use the
accepted lookback count, which can differ from the pip count in that single
frame. Filenames include the
local date, time, microseconds, and accepted value, such as
`6/2026_12_14__10_01_33_123456_dice_6.png`. New dice checks save only the PNG;
existing JSON sidecars stay in place.
A reading without a detected die outline is logged and skipped. Saving runs in the background, continues
with the Monitor hidden, and reports errors in the service log without stopping
play. This folder is also ignored by Git.

To extract dice training images from saved Monitor sessions, run:

```bash
game/.venv/bin/python game/extract_dice_images.py
```

This exports the recorded dice frames from the first three seconds of each
`moving_piece` period into `clear_dice_images` (or its full length if shorter).
It matches samples from the session log to the dice frame index, supports split videos, and
uses local timestamps for folder names. Unreadable videos are reported and skipped.
A hidden manifest records each image's source and lets repeat runs skip existing
exports. `--seconds-per-period` changes the time limit. `--recordings` and
`--output` select different roots.

Recording automatically starts a new MP4 after at most 11 hours 59 minutes of
capture or encoded video. The game, camera recording, session log, and session clock
continue across the boundary. The standalone viewer treats all parts as one
timeline and switches files automatically when playing or seeking. Older recordings
without video part numbers still open normally as one MP4.

YouTube currently allows uploads of up to 12 hours and 256 GB per video for
verified accounts, so an 11-hour-59-minute, 100 GB part fits those limits.
See [YouTube's upload limits](https://support.google.com/youtube/answer/71673?hl=en).
File sizes depend on the scene and camera settings; splitting by duration does
not impose a file-size cap.

Frame times use the same monotonic session clock as sensor samples and events.
They mark when a frame is received from the camera, rather than assuming a
constant frame rate. This preserves alignment when frames are dropped or capture
timing varies. Keep the session log, frame index, and all MP4 parts together when moving
or sharing a session.
Normal game shutdown closes and finalizes the MP4 before the saved viewer opens it.

Open the session directory or its `main.csv` in the standalone viewer to load
the matching videos automatically. It starts paused. Drag the video slider or
either black plot cursor to seek; both plot cursors and the time labels follow
the selected session time.
**Play/Pause** follows the recorded frame timestamps. Clicking a completion event
also seeks the video to that time and focuses the plots.

Saved board and dice videos open in the actual board and dice calibration windows,
using the same piece, HSV, blob, and pip controls as `board_calibrate.py` and
`dice_calibrate.py`. Adjust settings while paused to inspect their effect on a frame.
**Save** and **Reload** use the normal calibration settings files.
These windows follow the Monitor's shared playback, timeline, and plot cursor.
Press **Space** in either calibration window to toggle shared playback. While paused,
**Left/Right** steps that camera one frame and moves the shared session cursor.
Pausing preserves detected pips. Seeking or changing dice-detection sliders rebuilds
stability from preceding recorded frames, using their original session timestamps.
Recorded calibration never connects to the robot or requests movement.

Older recordings without video still show their sensor curves and events.
If the USB camera is missing or disconnects, the window reports it and sensor/event
recording continues. If no USB recording is available, the saved Monitor uses the
board video, or the dice video if no board video is available, for its playback controls.
The standalone viewer opens recorded video files only and never connects to a USB
camera or the robot.

## Completion events

Successful dice-roll and piece-move operations also create rows in the session log with
`record_type=event`, an `event_type` (`dice_roll_completed` or
`piece_move_completed`), and an `event_description`. Regular sensor rows use
`record_type=sample`. Event rows leave sensor columns empty and do not interrupt
the sensor curves. Piece corrections during setup are included.

Completion timestamps mark when the robot's successful operation response is
processed, using the same clock as the sensor recording. They are not inferred
from an LCD message or game phase. A capture and the player's move executed in
one operation produce one completion event after the whole operation finishes;
its details list the moves. Failed operations are not labeled completed.

Blue dashed lines on both plots mark dice-roll completions; orange dashed lines
mark piece-move completions. The **Completed actions** table shows their UTC and
elapsed times, player, and details. Click an entry to zoom around its time.
The live window retains up to 200 events within its retained sample history;
the session log and saved viewer retain all events.

## Open a saved result

From the workspace root, open a file chooser:

```bash
game/.venv/bin/python game/monitor.py
```

Or open a particular session directory:

```bash
game/.venv/bin/python game/monitor.py game/monitor/20261213_120000_000000
```

Passing that directory's `main.csv` also works. Session folders with the previous
`telemetry.csv` filename also remain readable. Older flat recordings such as
`game/logs/motors/motors_20261212_120000_000000.csv` remain readable with their
matching timestamped MP4 and frame-index files; existing recordings are not moved.

The standalone viewer loads the recording once and does not follow subsequent
file changes. Video changes only when you seek or play it. The live window also has
an **Open saved recording…** button that opens a separate static viewer.
Older session logs without event columns can still be opened; they show only sensor curves.

The graph dependency is included in `game/requirements.txt`.
