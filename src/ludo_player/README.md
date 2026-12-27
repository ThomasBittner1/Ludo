# Understanding the game controller and window

## 1. What the modules do

`game/game.py` creates the camera windows and runs the Qt application.
`GameWindow` displays the board, asks questions, updates the LCD, and records
the session. Its `controller`, a `game/game_controller.py` `GameController`,
owns the board model, current player, dice value, turn sequencing, setup/reset,
piece correction, and robot-result handling.

The responsibilities are split across these modules:

- `game/game_controller.py` contains `State`, `PieceMoveBatch`, and
  `GameController`. The controller receives camera observations and uses explicit
  window methods for dialogs and presentation; it does not inherit from a window.
- `game/game_rules.py` defines board fields and chooses moves from the board
  model, current player, and dice value. It has no camera, Qt, or ROS dependencies.
- `game/robot/game_planning.py` contains `GamePlanCoordinator`. It builds move
  messages, shares identical outcome plans, submits and cancels requests, tracks
  deadlines, and reports completed plans. The controller owns this coordinator
  and supplies observation snapshots, a move-parameter callback, and message
  callbacks.

The window checks camera readiness and supplies `BoardCameraObservation` and
`DiceCameraObservation` snapshots. The controller checks their ages, sequence
numbers, and movement cutoffs before making decisions. Status and service-log
formatting stay in the window, preserving state prefixes and player labels.

`GameWindow` inherits camera and board-preview functionality from
`camera.board_window.BoardWindow`. It uses `dice_window` for dice observations.
A shared `sender`, a `robot.robot_client.RobotClient`, supplies robot communication to
the controller and board preview. `main()` creates these objects and starts
the Qt application event loop.

Piece detection produces raw **Detected base centers**. The shared board
preview matches them across frames with same-color Hungarian matching and
passes **Tracked base centers** to the game and calibration selection. A
missing piece keeps its last position for 250 ms by default. Change
**Disappear time (ms)** under **All piece colors > Base center tracking**;
zero removes missing pieces immediately. Both overlays can be toggled
independently without changing game input. Tracking uses the latest detected
position without smoothing, prediction or a matching-distance cutoff.

**Contour filters** and **Mask cleanup** are shared under **All piece colors**,
together with mirror axis, base center, and tracking controls. Minimum area,
maximum area, and minimum circularity apply to every color's combined mask.
Opening radius, closing radius, and median blur also apply to all colors.
Piece-detection settings are saved in `game/config/pieces_colors.json`.
The **Display** tab independently switches contours, mirror axes, bounding boxes,
base edges, height midpoints, dimensions, and detected/tracked centers. Piece lines
use thin one-pixel strokes; hiding overlays leaves detection and tracking active.

If a colored contour exceeds **Maximum area**, each mapped field center
inside that contour and its colored mask becomes a detected base center of
that color. Mask holes and excluded marker regions do not produce centers.
These fallback detections use the existing tracker and game input; ordinary
contour detection remains unchanged. The **Contours** overlay shows the
original oversized outline.

Only new camera observations advance tracking. Display redraws do not renew
the last-seen timestamps; paused previews keep their snapshot. Seeking,
resolution changes and detection-calibration changes reset tracking, while
disabling a color clears its tracks immediately.

The normal flow is:

```text
not_initialized
    |
    v
fixing_pieces
    |
    v
rolling_dice <-------------------+
    |                           |
    v                           |
checking_dice                   |
    |                           |
    v                           |
moving_piece -------------------+
    |
    v
game_over (when all players have finished)
```

At startup, choosing "Use current dice" skips the first `rolling_dice` state
and goes directly from setup to `checking_dice`.

## 2. A tick is one small step

The window's `game_update_timer` calls `tick_game()` every 100 ms. The window
supplies current observations, then calls the controller's
`tick_state_machine()` while `sequencing_active` is true. That function checks
the controller's `state` and calls the corresponding handler. The inherited
board-preview timer continues camera processing every 30 ms.

A handler usually checks whether something is ready, does whatever work is
currently possible, and returns. If the robot is still moving or a camera
frame is missing, returning gives control back to Qt. A later tick calls the
same handler again. This lets the UI keep processing events while the game
waits for cameras and services.

**Returning from a handler does not finish the state.** The state remains
active until something changes the controller's `state`.

The controller's `set_state(State.checking_dice)`, for example, stores the new
state and asks the window to update its presentation, including both camera
windows' state labels. It does not call `handle_checking_dice()` itself. The
next tick dispatches to that handler.

Within one state, variables remember which smaller step has been reached.
For example, `moving_piece` covers both submitting a movement and waiting for
its completion. `awaiting_piece_move_result` distinguishes those two phases.
The handlers express those phases with `if`/`elif`/`else` branches. When a
branch is waiting, the handler reaches its end and Qt can process other events.
Dice checking has two sequential phases: accepting a stable value can also
select its ready piece plan during the same tick.

`show_status_message()` prefixes the bottom status text with the current
state, such as `[rolling_dice]`. Status changes are forwarded into the
Service log once, alongside the timestamp and player label.
`append_service_message()` adds a log-only entry with the same state format.
Callers supply the message text without manually adding a state prefix.

`game/helpers.py` contains shared presence, finite-vector, freshness, and
timeout checks, plus `load_yaml()` and `save_yaml()` for YAML configurations.
The YAML writer keeps scalar lists compact and replaces files atomically.
The game and ROS adapter import `has_value` and `has_no_value`
directly and call the other checks through the `helpers` module. Freshness
and timeout checks use the monotonic clock, matching the timestamps and
deadlines recorded by the camera and request code.

## 3. What the important variables mean

These fields belong to `GameController`, accessed from the window through
`self.controller`.

`state` identifies the current phase of the game. `current_player` holds a
color name. `dice_value` is `None` until a roll has been accepted, then an
integer from 1 to 6.

`piece_fields_by_color` records the expected board field of each piece. For
example, `piece_fields_by_color["blue"][0] == 5` means Blue's first piece belongs
on field 5. A value of `-1` means its field is unknown. The four list positions
provide piece identities; they are separate from board field numbers.

The model and the camera observations serve different purposes. The model
records expected placements; observations contain measured positions.
Initialization builds the model from observations. During play, the game
checks observations against it and updates it when robot results report
completed moves.

`selected_game_moves` describes the selected changes to board fields. Each entry is:

```text
(color, piece_index, source_field, destination_field)
```

For example, `("blue", 0, 5, 8)` moves Blue's first piece from field 5 to
field 8. A capture has two entries: return the opponent's piece home, then
move the current player's piece onto the vacated field.

`game_planning.piece_plans_by_dice_value` stores a candidate move sequence and its
robot planning information for each possible dice result.
`game_planning.selected_piece_plan_id` identifies the selected robot plan once
planning has succeeded. These and the cached `dice_roll_plan` belong to the
controller's `GamePlanCoordinator` instance.

## 4. Setup: establish a board the robot can use

In `not_initialized`, the game waits for tilt calibration data and a recent
board observation, then attempts `initialize()`. Initialization also needs
a board pose and detected pieces. It assigns observed pieces to board fields,
clears previous turn data, and enters `fixing_pieces`.

The controller's correction queue first sends the arm home and waits for
success. It then compares measured piece positions with their assigned field
centers. If a piece is more than 8 mm away, it corrects the most displaced
piece, waits for completion, and asks for a fresh observation. It repeats
until all modeled pieces are within the threshold.

Once the pieces are centered, setup announces any players already finished
and excludes them from play. Then `select_first_player()` asks who
starts and whether to roll or read the existing dice. The regular turn loop
can now begin.

## 5. Follow one complete turn

Imagine Blue is the current player and eventually rolls a three.

### Rolling: start the robot, then wait

`handle_rolling_dice()` waits for a live dice view and a usable dice position.
It obtains a robot plan for rolling the dice. It also calls
`prepare_piece_moves()` to choose a candidate board move sequence for each
possible result from 1 to 6, using the current board observation.

C++ always releases at the midpoint of the `DICE_RELEASE_CORNERS` side,
scaled inward by `0.9`, 15 cm above the pickup height, at a −45° gripper tilt.

It starts executing the dice roll, then submits the candidate piece plans.
This overlaps piece planning with the robot's dice movement. Preparing a
piece plan does not move a piece.

On later ticks, the handler waits for the roll result. Once the robot reports
success, it resets dice tracking and changes the state to `checking_dice`.

### Checking: accept a value and select its plan

The shared dice detector first thresholds the yellow body in HSV inside the bowl
region and fills its largest outer contour, including the black pip holes. It waits
for that filled blob to remain stable across new frames for 150 ms by default before
looking for black circles completely inside it. The **Yellow blob** calibration tab
shows the HSV mask, filled silhouette, and unchanged duration, with separate yellow
HSV limits, minimum area, stable-time, and outline-change controls. By default, up
to 5% silhouette change relative to a fixed reference is allowed for camera noise;
zero requires an identical outline. The saved calibration currently allows 50%.
Movement, disappearance, camera gaps, and region
or detector-setting changes clear blob stability and detected pips.
The main dice view shows the die outline in cyan and currently detected pips in red,
with stable-time and detected-pip counts. Dots appear and disappear with each frame;
there are no per-dot confirmation or disappearance timers. The outline
and pips use one-pixel outlines and can be toggled separately in the calibration
**Display** tab or View menu; both controls stay synchronized. The Hough calibration preview
also reports counts after Hough detection, black HSV filtering, and blob containment.
Per-frame ArUco pose jitter does not reset detection: the region identity uses the
saved world-space bowl corners, and its rectified pixel size stays fixed until a
region, settings, or image-resolution change.

After the outline is ready, the detector requires the same valid count (1–6) in
100% of new camera frames for `dice_count_stable_time_ms`, currently 100 ms.
A different or invalid count immediately clears the result and restarts the
interval. Setting this duration to zero accepts the current valid frame once the
outline is ready. `handle_checking_dice()` uses that stable count as `dice_value`.
The current 150 ms outline interval plus 100 ms count interval total about 250 ms,
plus frame timing; there is no additional 250 ms delay. Yellow and pip settings
save together, and independent still-image calibration bypasses these timers.

For our example, it accepts three and immediately asks the coordinator to cancel
unused candidates, retaining any request shared with that outcome. This happens
before board verification or waiting for the plan stored under
`game_planning.piece_plans_by_dice_value[3]`. Once that plan succeeds, it copies the
chosen board moves into `selected_game_moves`, stores the coordinator's
`selected_piece_plan_id`, and enters `moving_piece`.

If the user chose to read the existing dice at startup, this handler prepares
only the accepted value's piece plan after reading it.

### Moving: verify, execute, and finish the turn

When `awaiting_piece_move_result` is false, `handle_moving_piece()` waits for
a fresh board observation and checks that the board still matches the
modeled fields. Changed field assignments offer robot correction, adoption
of the current board, or cancellation. Both recovery choices keep the current
player and confirmed dice value. Moves within a color's own home fields or
within its own finish fields update the model quietly and invalidate old piece
plans; they never request physical correction. Moving between those zones or
changing main-path fields still prompts. Movement within the same field keeps the
prepared move and its plan, which uses the measured pickup coordinates from
submission. A valid observation allows it to execute the selected plan and set
`awaiting_piece_move_result = True`.

On following ticks, the handler takes its completion branch and waits for the
robot result. While waiting, it can prepare the next dice roll. That plan
will be checked again against the dice position and calibration before use.

When the piece result arrives, the handler updates `piece_fields_by_color`
for the moves reported as completed. This also preserves any completed move
in a sequence that later fails. A successful turn requires every selected
move to finish.

The game then checks for a newly finished player. The LCD shows that player's
name and "has won!" for two seconds while turn progression pauses. Finished
players are skipped for the rest of the game, including after a winning six.
A six gives an unfinished player another roll; other values advance to the
next unfinished player. Blue's three
therefore gives Red the next turn. Player order is Blue, Red, Yellow, Green.
The handler clears the old turn data and returns to `rolling_dice`.

A player wins when all four of their modeled pieces occupy that color's
finish fields. `declare_winner()` uses a nonblocking two-second timer for the
LCD announcement, then play resumes. `game_over` is reached only after all
players have finished. Multiple newly finished players are announced in turn.

## 6. How waiting works without a loop inside the handler

There are two important kinds of asynchronous work.

**Planning returns a future.** A future represents a result that may arrive
later. `plan_future.done()` checks whether it has arrived. Once it is done,
`plan_future.result()` retrieves the response, which must report success and
contain a plan ID before the plan can be executed.

**Robot execution is tracked through the sender.**
`sender.pending_operation_future` indicates an outstanding operation request.
Before submitting one, the handler saves the current
`sender.operation_result_counter`. It then waits for the request to finish
and the counter to increase before inspecting `sender.last_operation_result`.
The counter counts reported operation outcomes, including failures and local
cancellations; background planning and tilt-table responses are handled
separately. The counter check prevents an older result from being mistaken
for the new operation's result.

In `game/robot/robot_client.py`, `process_ros_events()` separates idle, completed, and
timed-out operations. `process_completed_operation()` collects the service
response and either starts execution after successful planning or publishes
the operation's terminal result.

Camera observations use sequence numbers and timestamps for a similar reason:
the game must distinguish a new image from one it already checked, and avoid
using an image captured before a movement finished.

Waiting lets the handler reach its end. Certain errors instead raise
an exception caught by `tick_state_machine()`, which clears `sequencing_active`,
cleans up plans, and restores the controls with an explanatory status message.
There is no separate error state, so the state name alone does not tell you
whether the machine is still running.

## 7. A useful order for reading the code

Start in `game/game_controller.py` with `set_state()` and
`tick_state_machine()`. Then read the successful
completion branch of `handle_moving_piece()`: it shows how one turn ends and
the next begins. Continue with the rest of that handler, followed by
`handle_checking_dice()` and `handle_rolling_dice()`. Read setup after the
regular turn loop makes sense.

For every handler, ask: **What is it waiting for? What does it remember for
the next tick? What lets it change state?** Follow preparation and request
branches first, then the branches that handle the operation's result.

`verify_piece_fields_before_move()` checks field assignments without restarting
planning for movement within the same field. During setup, `measure_piece_corrections()` matches
observed pieces to their assigned fields, and the correction queue either
finishes setup or requests the next batch. These helpers keep
the measurement loops separate from the handlers' phase decisions.

After that, follow the helper chain: `game_rules.choose_turn_moves()` chooses
board moves. In `GamePlanCoordinator`, `build_piece_plan_option()` converts them
into robot messages and `request_piece_move_plan()` submits planning. The checking
and moving handlers in `GameController` select and execute the result.
`game_rules.choose_turn_moves()` is also where to study the implemented movement
rules and preferences.

Each move option is a list of immutable `game_rules.GameMove` records with named
color, piece index, and source/destination field indices. `PiecePlan` holds the
prepared messages and mutable planning state; identical dice outcomes share the
same plan object and future. `DiceRollPlan` holds a dice-position snapshot and
the corresponding planning state.

A piece can leave its home area for its color's start field on a six.
`MOVE_PIECE_OUT_OF_HOME_WHEN_NO_PIECES_OUT` in `game_rules.py` defaults to `True` and
also allows this on rolls 1–5 when that player has no pieces on the main path.
Pieces already in finish fields do not prevent this exception. Set the constant
to `False` to require a six for every home exit.
Pieces already on the path can move on other rolls. If a roll has no legal move,
the game sends no piece-planning or
execution request, cancels unused prepared outcomes, and finishes the turn.
The existing extra-roll rule for a six still applies.
The game submits one piece-planning request for each distinct outcome. Within that
request, the C++ planner uses separate ordered MoveIt Task Constructor `Fallbacks`
containers for pickup and transfer. It plans these alternatives against the same
observation snapshot; Python does not submit repeated requests with new camera
measurements after a planning failure.

Pickup alternatives start at `MovePiecePlan.initial_pickup_piece_radius_multiplier`
(default 0.5), then reduce it in ten equal steps to 0.0. With the default this is
50%, 45%, 40%, and so on through 0% of the full piece collision radius. Approach
and gripper opening are common stages before the alternatives. Each pickup
alternative contains lowering, closing the gripper, attaching the piece, and the
partial pickup lift. A pickup-only calibration request contains lowering without
closing, attachment, or lifting, and restores full radii before finishing.

Transfer alternatives choose their radii independently of the successful pickup.
They first try the lifted route at full radii, then direct placement at full radii.
If both fail, direct placement is tried at 90%, 80%, and so on through 0% of full
radii. The lifted route is not retried at reduced radii. All multipliers apply to
world and attached piece collision cylinders; their heights and the other
collision checks remain unchanged. Full radii are restored after transfer,
under the existing release collision permissions, before opening the gripper and
detaching the piece.

These are planning alternatives, not repeated physical pickup or placement
attempts. Only a complete selected plan can execute. A final planning failure
stops the game with the returned reason; execution failures and planning timeouts
also stop it. Reduced collision radii can permit contact that slides pieces and
requires correction afterward.
On a six, a move into the finish area takes priority. Otherwise, an own piece on
the start field is moved first when legal, freeing the start; if that move is blocked,
another legal board move is chosen. When the start is free or occupied by an opponent,
a piece leaves home if available, capturing the opponent when necessary. With no
home piece available, another legal board move is chosen.

# Session recordings

`game/camera/dji_camera.py` owns DJI discovery, microphone matching, preview and
recording. The monitor uses it through the shared video panel.

The monitor records the DJI USB camera and its matching USB microphone into
`monitor.part001.mp4`, with later half-hour parts named `monitor.part002.mp4`, etc.
Board and dice recordings also start at `.part001.mp4`. Playback still accepts
older sessions whose first part is named `monitor.mp4`, `board.mp4`, or `dice.mp4`.
FFmpeg captures video and audio together, rotates the image 180°, and writes
H.264 video with AAC audio. Capture timestamps determine playback speed even
when the camera delivers fewer frames than requested. The microphone is matched
to the camera's USB device; another computer microphone is never substituted.

Install the system `ffmpeg` package and the Python packages in
`game/requirements.txt`, including PyAV. The preview and frame-index CSV use the
same encoded frames as the MP4. Saved playback supports real capture timing and
older constant-rate recordings, keeping video aligned with telemetry. The
monitor's frame viewer displays video; open the MP4 in a media player for sound.

Run `python game/combine_recordings.py` without arguments and choose a session
from the dialog, listed newest to oldest. The script concatenates its monitor
parts, preserving audio and video without re-encoding, and creates one
2024-pixel-wide dice-check grid for each value from 1 to 6 using all saved
dice-check images. Grids have 16 columns and grow in height as needed.
Outputs go into `game/recorded_combinations/<session-name>/`; the script asks
before replacing existing combinations. Cancel exits without creating files.
Errors and completion appear in message boxes; progress is printed to the console.

# Joint calibration after planning

Planning, collision geometry, tilt tables, and RViz use nominal joint angles and
measured, upright piece positions. Normal motion requests contain coordinates
and tilts, without joint corrections. Python edits calibration samples in YAML;
Python also stores the triangle topology, while C++ performs interpolation and
all trajectory/feedback conversions.

Python reads and atomically writes `config/joint_calibration.yaml`.
Positions are explicit nominal world coordinates in metres (the
board Y shift has already been applied), with human-readable joint corrections
in degrees. Board and bowl anchors form one continuous XY Delaunay map. Inside
triangles corrections use barycentric interpolation; outside the hull they use
the closest boundary edge. One anchor gives a constant correction, and
collinear anchors use linear interpolation. Schema version 2 stores `triangles`
as triples of sample indices; `segments` contains index pairs only for two or
collinear anchors. Python owns mesh construction; C++ checks saved indices and
numerical validity before interpolating. The `joint_calibration_yaml` launch argument overrides
the writable workspace file. Python reads the existing ROS parameter once to
select that same canonical file before allowing edits; recorded-camera playback
uses the workspace default.

Before the first movement, execution preflight converts every original arm
trajectory waypoint in the complete task or piece batch using
`motor_angles = nominal_angles + correction(FK(nominal_angles).xy)`. Conversion
preserves the original waypoints and uses their existing velocities and
accelerations as motor spline boundary conditions, without adding samples.
Every waypoint, including each stage's start and end, receives its calibrated
motor position; controller interpolation between waypoints may deviate from the
nominal path. Conversion checks motor position, velocity, and acceleration limits
at waypoints and along the controller splines, and slows the trajectory when
needed. Preflight discards the converted outputs. Each arm-stage executor then
converts its owned planned trajectory once and uses that motor trajectory for
submission and execution checks against fresh raw arm-controller feedback.
Runtime replanned approaches and direct arm moves follow the same conversion
path. MTC solutions and planning scenes remain nominal for planning and
replanning. Raw motor feedback on `/motor/joint_states` is inverted through the
same map and published as nominal `/joint_states` for MoveIt and RViz. Gripper
positions pass through unchanged. Current telemetry, emergency cancellation,
and motor hold commands remain in raw motor coordinates.

Feedback and home-position inversion repeatedly subtract map offsets from the
input motor angles, using the current nominal guess to select the map's XY
position. The initial guess is the previous nominal feedback position when
available, or the motor angles otherwise. Conversion allows up to 40 iterations
and verifies the result through the forward map with a maximum per-joint error
of `1e-8` radians; non-converging or non-finite results are rejected. The Jacobian
is used only to convert measured velocities into nominal feedback velocities.

C++ loads calibration once at startup. Each custom service request includes
`reload_joint_calibration`, defaulting to `false`. Game requests keep the cached
map. Calibration-tool requests set it to `true`: C++ validates and replaces the
map before handling the request and waits for nominal feedback using that map.
Reloads serialize with robot motion and wait for active calibration calculations
to finish. `JointCalibrationMap` owns one current set of samples and interpolation
geometry. Each conversion reads that map under a shared lock; prepared plans do
not retain calibration versions. Invalid YAML returns an error while keeping
the previous active map. `/discard_plans` always discards/preempts first. Its
optional reload requires idle motion; the client leaves its flag off so cancellation
remains immediate. Safety stop/reset keep their standard ROS interfaces.

Changing or reloading calibration does not invalidate prepared plans. Normal
start-state and motor-limit checks still apply. Camera overlays read sample
positions and triangle or segment edges directly from the local YAML and update
when the file changes. Successful pickup-only `MovePieceExecute` and `RollDiceExecute`
responses, and successful `MoveArmSimple` responses, return
`joint_offsets_r` interpolated by C++ at the requested nominal target.
Calibration controls display these offsets as soon as the movement succeeds.
Calibration has no custom state or feedback topics.

Calibration edits are saved before the requested trial movement. **Restore
settings** writes back the snapshot captured before editing; C++ reads it on
the next calibration request with reloading enabled. There is no calibration
management service and C++ never writes this YAML. Configured Home remains the
same physical motor pose; its nominal planning target comes from the inverse map.

Mock hardware bypasses joint compensation and republishes feedback unchanged.
MoveGroup trajectory execution is disabled: game and calibration services use
the C++ execution conversion. Direct commands to the raw arm controller and
vendor startup homing remain raw motor commands. Rebuild/install and restart
both ROS and Python after this interface change.

# Independent motion planning

Complete dice rolls and piece-move sequences return the arm to the configured
motor-space `default_joint_positions`, leaving the gripper at its last release opening.
The explicit Home command also moves only the arm. Pickup-only calibration moves
stop at the requested pickup pose.

Planning services default `use_home_start_state` to `true`. Game lookahead uses
that home state: piece plans start with the 30 mm opening left by dice release,
and dice plans with the 14 mm opening left by piece release. Every outcome uses
the same board observation. Immediate game plans
(including the first roll and use-current-dice) and manual calibration use the live
arm and gripper state instead. Execution checks the arm against the plan's
expected start. If the gripper opening differs from the preplanned approach,
that approach alone is replanned with the actual opening and original
`speed_scaling`. The gripper receives its opening command only after the approach.
Gripper completion uses the normal controller action result and `reached_goal`
field, without an additional measured-position check. Contact stops while
closing keep their existing behavior.

### Automatic motion stopping

Game and calibration motions have a robot-side current watchdog. If a motor's
absolute current exceeds its configured limit continuously for 150 ms, it latches
a torque-off stop, cancels arm and gripper action goals, and immediately requests
`SetBool(false)` from `dynamixel_hardware_interface/set_dxl_torque`. This disables
motor torque for all motors controlled by that driver. The arm loses active
support and can fall; the gripper can release its load. No holding goals are sent
after the torque-off latch, and old requests cannot resume movement.

The torque-off request is independent of action-controller availability and is
retried at most once per second while latched. The driver's successful service
reply acknowledges the request, not completion of physical torque removal. The
status therefore explicitly says the physical motor state is unconfirmed. This
software path depends on the ROS process, hardware driver, communication bus, and
power state; it is not an independent hardware emergency stop.

Torque-off stops cannot be cleared with **Reset stop**. The watchdog never sends
a torque-enable request. Safely support the arm and clear its workspace before
manual robot recovery or restarting the real-robot launch, which can re-enable
motors and run startup homing.

**Stop motion** remains a manual cancel-and-hold action. A manual hold stop can be
reset once old requests have finished, cancellation and holding are confirmed,
and fresh feedback shows stationary motors with currents within their limits.
Excessive current during that manual hold escalates to the torque-off stop above.
Reset does not resume a cancelled sequence; choose **Initialize** to continue the
game. Cached plans created before a stop are rejected.

Joint-position differences do not trigger this watchdog. Missing or invalid
current feedback does not trigger a current stop or count as evidence of high
current. Fresh position feedback is required before starting motion and when
establishing or resetting a manual position hold. Current supervision runs
separately from motion-service callbacks and the Python UI and stays active
between operations after the first monitored movement. Normal controller errors
and operation timeouts use the existing motion-result/error handling.

Arm and gripper goal-acceptance waits are limited to two seconds. An unanswered
request latches a cancel-and-hold stop and returns an error to the caller. The
goal-response callback keeps the submission reserved until acceptance or rejection
arrives, so a late goal triggers a fresh cancellation/holding cycle before reset
is allowed. If the controller never responds, reset stays blocked; recover the
controller and relaunch rather than treating the unresolved goal as cancelled.

Manual arm, Home, and gripper requests carry `motion_safety_generation`, obtained
from the transient-local `/motion_safety/generation` topic. The supplied Python
client fills it automatically; other clients must copy the current value. This
rejects manual commands queued before a stop instead of executing them after
reset. Restart clients after rebuilding because these service request types changed.

Configure thresholds in `config/motion_safety.yaml`. `current_limits_ma` contains
absolute current limits for joints 1–4 and the gripper, in that order. The built-in
fallback limits are 1000 mA for the arm and 530 mA for the gripper; the launch uses
the values in the YAML file. Zero disables an individual threshold. Current
monitoring uses fresh published feedback and never polls the DYNAMIXEL read
service. Motor operating modes, gains, and startup targets are unchanged.

This protection covers motions executed by `ludo_player`, including game and
calibration operations. Vendor startup homing and commands sent directly by other
clients are outside its automatic monitoring scope. Current thresholds are not
calibrated contact-force limits; obstructions below a configured limit remain
undetected. The stock gripper current target is about 538 mA. A threshold above
that target may never trip during a gripper jam; a lower threshold can also trip
on normal gripping and needs tuning under supervised use.

Arm movements use 5-degree start and completion tolerances by default,
including home, lift, transfer and pickup approach movements.
Piece pickup lowering requires 0.5-degree completion. Piece placement, dice pickup
and release, and manual calibration moves require 1-degree completion through a
per-goal controller override. Set
`require_precise_completion=true` in the arm stage's precision configuration for that accuracy.
The additional precise-goal check compares the calibrated motor target against
fresh raw arm-controller feedback.
Stopped-velocity checks and the goal grace period are unchanged. Gripper
stages command their target opening independently of the preplanned start;
slow release starts from the measured gripper position.

Arm and gripper stage factories take one `speed_scaling` argument after the
target. The same factor scales planner velocity and acceleration limits and
the calibrated arm converter's motor velocity and acceleration limits.
`add_arm_propagator()` then takes `const ArmStagePrecision& arm_stage_precision = {}`.
This object passes intact through planning and execution. Its fields, in order,
default to
`require_precise_completion=false`, `require_precise_start=false`,
`completion_tolerance_d=1.0`, and `start_tolerance_d=1.0`.
The flags are independent: `ArmStagePrecision{true}` enables precise completion
only, while `ArmStagePrecision{false, true}` enables precise start only.
Piece pickup lowering uses `ArmStagePrecision{true, true, 0.5, 0.5}`; dice pickup
lowering uses `ArmStagePrecision{true, true}` with the default 1-degree tolerances.
Stage names are display labels and do not select behavior.
Precise start waits for fresh raw motor feedback within the configured tolerance
of the calibrated start target, polling every 20 ms for up to 10 seconds.
With precise start disabled, the configured 5-degree start guard rejects a
mismatch immediately.

Dice and piece pickup approaches use the loose 5-degree completion tolerance so the arm can
continue settling while the gripper gradually opens. Piece pickup approach uses
`speed_scaling=0.1`; dice approach uses `speed_scaling=0.25`.
Opening uses `speed_scaling=0.2`
(about 2 seconds for a 14-to-30 mm gap change, or the reverse). Before lowering to a pickup, execution
uses the precise-start wait to check the calibrated approach target and stops
if the arm does not settle. Lowering completes within
0.5 degrees for pieces or 1 degree for dice.

`MovePiecePlan.piece_moves` contains one to four `PieceMove` entries. A capture puts
the opponent's return move first and the player's move second; game resets can
group up to four pieces. Each move starts
from the preceding move's end state; only the last complete move returns the
arm home. Pickup-only calibration is a single-entry request. The complete batch
must plan successfully before execution; a failed batch reports its zero-based
`failed_move_index` so callers can defer that piece. Failures outside an individual
move report `-1`.

Each planner builds a private scene directly from its own inputs:

- Piece planning uses the ceiling, detected pieces, transfer floor, and grasp-point transfer constraints.
- Dice planning uses the ceiling and the calibrated bowl and extensions.

**Move to lifted destination** ends at `TRANSFER_LIFT_FRACTION` (currently 0.45)
of the joint-angle difference from the release pose to the full lifted destination,
matching the partial pickup lift. **Lower to destination** then reaches the final
release pose at `speed_scaling=0.025` before opening the gripper.
The approach, pickup, and pickup lift have no transfer floor. After lifting,
the selected transfer route adds its floor, aligned between the physical piece poses
at the partial pickup and destination lifts, including their nominal tilt. The
floor clears both endpoint cylinders by at least 0.1 mm along its normal.
If planning this route fails, **Move to destination** is tried as a fallback,
going directly to the release pose without the lifted waypoint or separate
lowering stage. Its transfer floor aligns to the final release pose instead.
The transfer `Fallbacks` container lists full-radius lifted and direct routes
first, followed by direct-only routes with piece radii at 90%, 80%, down to 0%.
It does not nest a second route fallback inside each radius alternative or repeat
the lifted route with reduced radii. Each candidate sets its own piece radii;
its starting multiplier does not depend on the pickup alternative that succeeded.
Both route types retain the remaining obstacle checks and require 1-degree
completion. The floor is removed before lowering or release, and on interrupted-task cleanup.
Both transfer stages constrain the `piece_grasp_frame` origin to a box fitted
around the pickup and their destination XY coordinates, with 5 cm of padding on each
horizontal side. The permitted height extends from Z = 0 to the ceiling. This
constraint checks the grasp point rather than containing the whole gripper.
During execution, its exact region appears as a green box at 30% opacity in
RViz's **Scene markers** display and disappears after the transfer. Transfer
stages are explicitly registered by stage pointer for this overlay, independently
of their display labels.
The ceiling and bowl geometry appear through RViz's **PlanningScene** display.

During piece release and **Lift after release**, the task temporarily allows
collisions between all listed robot links and scene objects. This intentionally
favors releasing the piece and lifting away despite modeled contact. The task
enables these permissions first, then restores full world and attached piece radii
before opening the gripper and detaching the piece. Normal collision permissions
are restored after the lift. Motor-current monitoring
remains active as a reactive stop; contact can still displace pieces and require
correction afterward.

Planning never reads another operation's mutable execution scene. Intermediate
steps of a piece sequence share their own predicted state; no scene or state
is passed between dice and piece services. The active task installs its private
scene into MoveIt when execution starts. Dice execution verifies that its bowl
calibration still matches the plan. Piece observations are verified by the game.

| Service | Purpose |
| --- | --- |
| `/move_piece_plan` | Prepare a complete piece move sequence. |
| `/move_piece_execute` | Execute one prepared piece plan. |
| `/roll_dice_plan` | Prepare a full dice roll or pickup-only motion. |
| `/roll_dice_execute` | Execute one prepared dice plan using only `plan_id`. |
| `/discard_plans` | Discard ready plans and cancel queued or running planning by ID. |

Python generates a fresh UUID for every planning request. The server requires
this nonempty, unique `plan_id` and uses it unchanged; it does not generate IDs
or check for duplicate caller IDs. The ID allows cancellation before the
planning response arrives. Execution consumes a plan once, including when
validation or execution fails. Discarding
a plan does not stop an executing motion. Cancellation markers cover requests
still queued in ROS; they expire after 30 minutes.

`game/game_controller.py` owns turn scheduling: initial homing, overlapping outcome
planning with dice execution, selecting a candidate, preparing the next dice roll
during piece execution, and waiting for successful completion before executing it.
`game/robot/game_planning.py` owns the prepared plans, reuse, cancellation, and
deadlines. The C++ planner owns pickup and transfer alternatives within each request.
`game/robot/robot_client.py` transports those requests; its manual
controls retain single-motion plan-and-execute convenience.
Dice outcomes with identical game moves and complete ROS move messages share one
planning request, future, and plan ID. Once the dice value is confirmed, the game
cancels unused requests before board verification or waiting for the selected plan.
It retains any request shared with the selected outcome. Planning requests are
processed one at a time; cancelling unused work frees the queue for the selected plan.

There is no exported snapshot, snapshot registry, or predecessor-plan lookup.
Rebuild/install `ludo_player` and restart the node and Python clients together
when updating these service interfaces.
