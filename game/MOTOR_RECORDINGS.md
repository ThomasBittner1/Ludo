# Monitor recordings

Every start of `game.py` creates a new CSV in `game/logs/motors/` and opens
the **Monitor** window. The full recording continues until the game window closes,
including while the game is idle or the graph window is hidden.
Reopen the window using **Windows → Monitor** in the board window.
Press **Q** to close the viewer. During a live game this hides the window while
recording continues; closing the standalone viewer stops its video playback.

The two plots show signed current in mA and internal temperature in °C, with one
color per motor. Feedback is sampled by the game's 100 ms timer; actual intervals
depend on processing load. Both currents and temperatures come passively from
`/dynamic_joint_states`. The real-robot launch includes `Present Temperature` in
each motor's normal grouped sensor feedback. Missing or stale readings appear as
gaps, and their CSV cells are empty rather than zero.

Do not poll the DYNAMIXEL `get_dxl_data` service for telemetry with the installed
driver: its service callback runs inside the control loop and can block it until
the read request times out. Python-side asynchronous requests do not prevent
that control-loop stall. Temperature values remain unavailable with an older
robot launch that does not publish the temperature interface; there is no service
polling fallback.

The live graph refreshes twice per second and retains the most recent 6,000
samples (about ten minutes). **Follow latest 2 minutes** keeps the newest data in
view; disable it to zoom and pan through the retained history. The CSV keeps the
entire session regardless of the graph's view or history limit.

Files include the UTC timestamp, elapsed seconds, game state, player, and all five
motors' current and temperature readings. Filenames also use UTC. A background
writer flushes about once per second and saves all queued samples on normal exit.
The recording path appears in both the graph window and the service log.

## USB camera and synchronized playback

The live window automatically selects the external USB camera (currently the
Sonix USB 2.0 Camera), shows its feed, and records up to 15 frames per second at
1280×720 when supported. Camera capture, video encoding, and saved-video decoding
run in background threads. Closing the live window hides it while recording
continues; reopen it from **Windows → Monitor**.

Each session keeps its related files together in `game/logs/motors/`:

- `motors_<timestamp>.csv`: sensor samples and completion events.
- `motors_<timestamp>.mp4`: camera video.
- `motors_<timestamp>.part002.mp4`, `.part003.mp4`, etc.: later video parts for
  sessions longer than 11 hours 59 minutes.
- `motors_<timestamp>.frames.csv`: each video frame's global index, session time,
  and video part number.

Recording automatically starts a new MP4 after at most 11 hours 59 minutes of
capture or encoded video. The game, camera recording, sensor CSV, and session clock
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
timing varies. Keep the CSV, frame index, and all MP4 parts together when moving
or sharing a session.
Normal game shutdown closes and finalizes the MP4 before the saved viewer opens it.

Open the main CSV in the standalone viewer to load the matching video automatically.
It starts paused. Drag the video slider or either black plot cursor to seek;
both plot cursors and the time labels follow the displayed frame's session time.
**Play/Pause** follows the recorded frame timestamps. Clicking a completion event
also seeks the video to that time and focuses the plots.

Older recordings without video still show their sensor curves and events.
If the USB camera is missing or disconnects, the window reports it and sensor/event
recording continues. The standalone viewer opens recorded video files only and
never connects to a USB camera or the robot.

## Completion events

Successful dice-roll and piece-move operations also create CSV rows with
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
the CSV and saved viewer retain all events.

## Open a saved result

From the workspace root, open a file chooser:

```bash
game/.venv/bin/python game/monitor.py
```

Or open a particular session:

```bash
game/.venv/bin/python game/monitor.py game/logs/motors/motors_20261212_120000_000000.csv
```

The standalone viewer loads the recording once and does not follow subsequent
file changes. Video changes only when you seek or play it. The live window also has
an **Open saved recording…** button that opens a separate static viewer.
Older CSVs without event columns can still be opened; they show only sensor curves.

The graph dependency is included in `game/requirements.txt`.
