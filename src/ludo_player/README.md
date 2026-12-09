# Independent motion planning

Complete dice rolls and piece-move sequences return to the same home state:
the configured `default_joint_positions` for the arm and a 23 mm gripper gap
(encoder zero, the `home` entry in `GRIPPER_POSE_GAPS_MM`). The explicit Home
command also returns both the arm and gripper. Pickup-only calibration moves
stop at the requested pickup pose.

Game planning uses `start_from_home=true`. Every outcome starts from that fixed
state and the same board observation. Manual calibration helpers use the live
robot joint positions instead. Execution checks arm and gripper positions
against the plan's expected start before moving.

`MovePiecePlan.moves` contains one or two `PieceMove` entries. A capture puts
the opponent's return move first and the player's move second. Each move starts
from the preceding move's end state; only the last complete move returns the
arm and gripper home. Pickup-only calibration is a single-entry request.

Each planner builds a private scene directly from its own inputs:

- Piece planning uses the ceiling, detected pieces, and the transfer floor.
- Dice planning uses the ceiling and the calibrated bowl and extensions.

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
| `/roll_dice` | Execute one prepared dice plan using only `plan_id`. |
| `/discard_plans` | Discard ready plans and cancel queued or running planning by ID. |

Python generates a fresh UUID for every planning request. The server requires
this nonempty, unique `plan_id` and uses it unchanged; it does not generate IDs
or check for duplicate caller IDs. The ID allows cancellation before the
planning response arrives. Execution consumes a plan once, including when
validation or execution fails. Discarding
a plan does not stop an executing motion. Cancellation markers cover requests
still queued in ROS; they expire after 30 minutes.

`game/game.py` owns turn scheduling: initial homing, overlapping outcome
planning with dice execution, selecting a candidate, cancelling unused work,
preparing the next dice roll during piece execution, and waiting for successful
completion before executing it. `game/ros_scene.py` transports those requests;
its manual controls retain single-motion plan-and-execute convenience.

There is no exported snapshot, snapshot registry, or predecessor-plan lookup.
Rebuild/install `ludo_player` and restart the node and Python clients together
when updating these service interfaces.
