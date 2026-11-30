"""Send world positions in metres and convert tilt and arm offsets to ROS radians."""

import copy
import time
import pathlib
import types
import xml.etree.ElementTree

import numpy

TILT_MARGIN_DEGREES = 0.1


class PieceSender:
    def __init__(self):
        self.node = None
        self.context = None
        self.pending = None
        self.roll_client = None
        self.pending_client = None
        self.pending_kind = "Request"
        self.pending_phase = None
        self.pending_on_planned = None
        self.pending_plan_request = None
        self.prepared_moves = {}
        self.continuing_plan_id = None
        self.attempt_logger = None
        self.pending_attempt = None
        self.pending_started = None
        self.joint_state = None
        self.joint_state_received = None
        self.gripper_goal = None
        self.last_move_position = None
        self.joint_offsets = None
        self.tilt_heights = None
        self.tilt_ranges = None
        self.zero_tilt_distances = {}
        self.tilt_pending = None
        self.tilt_error = "waiting for the robot"
        self.error = ""
        try:
            import rclpy
            import rclpy.context
            import rclpy.executors
            import rclpy.node
            import rclpy.action
            import rclpy.task
            import rclpy.qos
            import sensor_msgs.msg
            import control_msgs.action
            import ludo_player.srv
        except ImportError:
            self.error = "ROS scene unavailable. Source ludo_ws/install/setup.bash before starting the game."
            return
        if not all(hasattr(ludo_player.srv, name) for name in ("MovePiecePlan", "MovePieceExecute", "MoveArmToPosition", "MoveArmHome", "GetTiltRangeTables")):
            self.error = "Planning interfaces unavailable. Rebuild ludo_player and source install/setup.bash."
            return
        self.context = rclpy.context.Context()
        rclpy.init(args=[], context=self.context)
        self.node = rclpy.node.Node("ludo_camera", context=self.context)
        self.executor = rclpy.executors.SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.node.create_subscription(
            sensor_msgs.msg.JointState, "/joint_states", self.update_joint_state,
            rclpy.qos.qos_profile_sensor_data)
        self.move_arm_client = self.node.create_client(ludo_player.srv.MoveArmToPosition, "/move_arm_to_position")
        self.gripper_client = rclpy.action.ActionClient(
            self.node, control_msgs.action.GripperCommand, "/gripper_controller/gripper_cmd")
        self.home_client = self.node.create_client(ludo_player.srv.MoveArmHome, "/move_arm_home")
        self.plan_client = self.node.create_client(ludo_player.srv.MovePiecePlan, "/move_piece_plan")
        self.execute_client = self.node.create_client(ludo_player.srv.MovePieceExecute, "/move_piece_execute")
        self.tilt_client = self.node.create_client(ludo_player.srv.GetTiltRangeTables, "/get_tilt_range_tables")

    def update_joint_state(self, message):
        self.joint_state = {
            "stamp": {"sec": message.header.stamp.sec, "nanosec": message.header.stamp.nanosec},
            "positions_rad": {name: float(value) if numpy.isfinite(value) else None
                              for name, value in zip(message.name, message.position)},
        }
        self.joint_state_received = time.monotonic()

    def finish_attempt(self, success, message):
        if self.pending_attempt is not None:
            self.attempt_logger.finish_attempt(
                self.pending_attempt, success, message, time.monotonic() - self.pending_started)
            self.pending_attempt = None

    def submit_move(self, request, kind="Move piece", *, client, continue_attempt=False,
                    attempt_request=None):
        import ludo_player.srv

        arm_move = isinstance(request, ludo_player.srv.MoveArmToPosition.Request)
        self.pending_kind = kind
        self.pending_phase = self.pending_on_planned = self.pending_plan_request = None
        if not arm_move:
            self.last_move_position = self.joint_offsets = None
        if not continue_attempt:
            self.pending_started = time.monotonic()
            self.pending_attempt = None
        if self.attempt_logger is not None and not continue_attempt:
            import rosidl_runtime_py.convert

            state = None if self.joint_state is None else dict(
                self.joint_state, age_seconds=self.pending_started - self.joint_state_received)
            self.pending_attempt = self.attempt_logger.start_attempt(
                rosidl_runtime_py.convert.message_to_ordereddict(
                    request if attempt_request is None else attempt_request), state,
                command=f"{kind}: {client.srv_name}")
        try:
            self.pending = client.call_async(request)
        except Exception as error:
            self.finish_attempt(False, str(error))
            return f"{kind} failed: {error}"
        self.pending_client = client
        self.deadline = time.monotonic() + (120.0 if arm_move else 180.0)
        return None

    def submit_plan(self, request, kind, on_planned=None):
        error = self.submit_move(request, kind, client=self.plan_client)
        if error is None:
            self.pending_phase = "plan"
            self.pending_on_planned = on_planned
            self.pending_plan_request = request
        return error

    def run_again(self, record):
        if self.node is None:
            return self.error
        try:
            parameters = copy.deepcopy(dict(record["parameters"]))
            if "just_move_to" in parameters:
                parameters.setdefault("move_to_pickup_only", parameters.pop("just_move_to"))
            for fields in (parameters, *parameters.get("pieces", [])):
                for old_name, new_name in (
                        ("bend", "gripper_tilt_radians"),
                        ("pickup_bend", "pickup_tilt_radians"),
                        ("lifted_bend", "lifted_tilt_radians"),
                        ("destination_bend", "destination_tilt_radians"),
                        ("lifted_destination_bend", "lifted_destination_tilt_radians")):
                    if old_name in fields:
                        fields.setdefault(new_name, fields.pop(old_name))
        except (KeyError, TypeError, ValueError) as error:
            return f"Cannot repeat attempt: {error}"
        if record["command"].endswith(": /roll_dice"):
            try:
                position = parameters["pickup_position"]
                offsets = numpy.rad2deg(parameters["joint_offsets"])
                return self.roll_dice([position[axis] for axis in ("x", "y", "z")],
                                      joint_offsets=offsets, move_to_pickup_only=parameters["move_to_pickup_only"])
            except (KeyError, TypeError, ValueError) as error:
                return f"Cannot repeat attempt: {error}"
        arm_move = record["command"].endswith((": /move_arm_to_position", ": /jog_grasp"))
        error = self.request_error(self.move_arm_client if arm_move else self.plan_client)
        if error:
            return error
        import ludo_player.srv
        import rosidl_runtime_py.set_message

        try:
            request = (ludo_player.srv.MoveArmToPosition if arm_move else ludo_player.srv.MovePiecePlan).Request()
            # Ordinary saved attempts used to include this field too.
            if not arm_move and parameters.pop("no_pieces", False):
                return "Cannot repeat an attempt from the removed no-pieces mode. Record a new movement."
            if (not arm_move and not parameters.pop("has_destination", "destination_position" in parameters)
                    and not parameters.get("move_to_pickup_only", False)):
                return "Cannot repeat a pickup-and-return attempt. Choose a destination field for a new movement."
            rosidl_runtime_py.set_message.set_message_fields(request, parameters)
        except Exception as error:
            return f"Cannot repeat attempt: {error}"
        move_to_pickup_only = not arm_move and request.move_to_pickup_only
        if arm_move or move_to_pickup_only:
            target = request.target if arm_move else request.pickup_position
            self.pending_target = numpy.array([target.x, target.y, target.z])
            self.pending_joint_offsets = numpy.rad2deg(request.joint_offsets)
            self.last_move_position = self.joint_offsets = None
        kind = "Move robot" if arm_move or move_to_pickup_only else "Move piece"
        error = (self.submit_move(request, kind, client=self.move_arm_client) if arm_move else
                 self.submit_plan(request, kind, self.execute))
        return error or "Running saved movement attempt…"

    def prepare_tilt_ranges(self, heights):
        self.tilt_heights = tuple(heights)
        self.tilt_ranges = None
        self.zero_tilt_distances = {}
        self.tilt_error = "waiting for the robot"

    def refresh_tilt_ranges(self):
        if self.tilt_heights is None or self.tilt_ranges is not None:
            return None
        if self.tilt_pending is None:
            if not self.tilt_client.service_is_ready():
                return None
            import ludo_player.srv

            request = ludo_player.srv.GetTiltRangeTables.Request()
            request.pickup_height, request.lifted_height = self.tilt_heights
            print(f"sending service /get_tilt_range_tables: pickup_height={request.pickup_height}, lifted_height={request.lifted_height} (world m)", flush=True)
            self.tilt_pending = self.tilt_client.call_async(request)
            self.tilt_deadline = time.monotonic() + 120.0
            self.tilt_error = "calculating…"
        if self.tilt_pending.done():
            future, self.tilt_pending = self.tilt_pending, None
            try:
                response = future.result()
                if not response.success:
                    raise RuntimeError(response.message)
                self.tilt_ranges = response
                for row in response.ranges:
                    if any(low_tilt_radians <= 0 <= high_tilt_radians for low_tilt_radians, high_tilt_radians in zip(row.min_tilts_radians, row.max_tilts_radians)):
                        self.zero_tilt_distances[row.height] = max(
                            self.zero_tilt_distances.get(row.height, 0.0), row.distance)
                return "Tilt ranges ready."
            except Exception as error:
                self.tilt_error = f"unavailable: {error}"
                self.tilt_heights = None
                return "Tilt range calculation failed: " + str(error)
        if time.monotonic() >= self.tilt_deadline:
            self.tilt_client.remove_pending_request(self.tilt_pending)
            self.tilt_pending.cancel()
            self.tilt_pending = self.tilt_heights = None
            self.tilt_error = "calculation timed out"
            return "Tilt range calculation timed out."
        return None

    def robot_distance(self, position):
        if position is None or self.tilt_ranges is None:
            return None
        shoulder = self.tilt_ranges.shoulder
        return float(numpy.hypot(position[0] - shoulder.x, position[1] - shoulder.y))

    def tilt_range_row(self, position, height):
        if position is None:
            raise ValueError("position unavailable")
        if self.tilt_ranges is None:
            raise ValueError(self.tilt_error if self.node is not None else self.error)
        distance = self.robot_distance(position)
        rows = [row for row in self.tilt_ranges.ranges if abs(row.height - height) < 1e-9]
        if not rows:
            raise ValueError("height unavailable")
        if distance < rows[0].distance - 1e-9 or distance > rows[-1].distance + 1e-9:
            raise ValueError("outside the 20–400 mm table")
        # Round up to the next sampled distance, tolerating floating-point noise at grid points.
        return next(row for row in rows if row.distance >= distance - 1e-9)

    def automatic_tilt_degrees(self, position, height):
        row = self.tilt_range_row(position, height)
        if self.robot_distance(position) <= self.zero_tilt_distances.get(height, 0.0) + 1e-9:
            return 0.0
        if not row.min_tilts_radians:
            raise ValueError("position is unreachable")
        candidate_tilts_radians = []
        for low_tilt_radians, high_tilt_radians in zip(row.min_tilts_radians, row.max_tilts_radians):
            margin_radians = min(numpy.deg2rad(TILT_MARGIN_DEGREES), (high_tilt_radians - low_tilt_radians) / 2)
            candidate_tilts_radians.append(numpy.clip(0.0, low_tilt_radians + margin_radians, high_tilt_radians - margin_radians))
        return float(numpy.rad2deg(min(candidate_tilts_radians, key=abs)))

    def common_tilt_degrees(self, positions):
        """Choose the tilt nearest zero in the intersection of all requested ranges."""
        if not positions:
            raise ValueError("No positions supplied for a common tilt.")
        tilt_intervals_radians = [(-numpy.inf, numpy.inf)]
        for position, height in positions:
            row = self.tilt_range_row(position, height)
            tilt_intervals_radians = [
                (max(low_tilt_radians, other_low_tilt_radians), min(high_tilt_radians, other_high_tilt_radians))
                for low_tilt_radians, high_tilt_radians in tilt_intervals_radians
                for other_low_tilt_radians, other_high_tilt_radians in zip(row.min_tilts_radians, row.max_tilts_radians)
                if max(low_tilt_radians, other_low_tilt_radians) <= min(high_tilt_radians, other_high_tilt_radians)]
            if not tilt_intervals_radians:
                raise ValueError("No common tilt is reachable at these positions.")
        return float(numpy.rad2deg(min(
            (numpy.clip(0.0, low_tilt_radians, high_tilt_radians)
             for low_tilt_radians, high_tilt_radians in tilt_intervals_radians), key=abs)))

    def tilt_range_text(self, position, height):
        try:
            row = self.tilt_range_row(position, height)
        except ValueError as error:
            return str(error)
        if not row.min_tilts_radians:
            return "unreachable"
        return " or ".join(f"{numpy.rad2deg(low_tilt_radians):.1f}° to {numpy.rad2deg(high_tilt_radians):.1f}°"
                           for low_tilt_radians, high_tilt_radians in zip(row.min_tilts_radians, row.max_tilts_radians))

    def request_error(self, client):
        if self.pending is not None:
            return "Waiting for the previous scene request."
        if not client.service_is_ready():
            return "Scene unavailable. Start the ludo_player simulation.launch.py or real_robot.launch.py launch."
        return None

    def plan(self, pickup_position, lifted_position, *, pickup_tilt_degrees, lifted_tilt_degrees, joint_offsets=None,
             move_to_pickup_only=False, destination_position=None, lifted_destination_position=None,
             destination_tilt_degrees=0.0, lifted_destination_tilt_degrees=0.0, destination_joint_offsets=None,
             pieces=(), grasp_height=None, on_planned=None):
        """Prepare a move without moving; optionally call on_planned(plan_id) on success."""
        if self.node is None:
            return self.error
        error = self.request_error(self.plan_client)
        if error:
            return error
        import ludo_player.srv

        pickup = numpy.asarray(pickup_position, dtype=numpy.float64)
        lifted = numpy.asarray(lifted_position, dtype=numpy.float64)
        if any(position.shape != (3,) or not numpy.isfinite(position).all() for position in (pickup, lifted)):
            return "Pickup and lifted positions must contain three finite world coordinates."
        if not numpy.isfinite([pickup_tilt_degrees, lifted_tilt_degrees]).all():
            return "Supply finite pickup and lifted tilt angles in degrees."
        offsets = numpy.zeros(4) if joint_offsets is None else numpy.asarray(joint_offsets, dtype=float)
        if offsets.shape != (4,) or not numpy.isfinite(offsets).all():
            return "Supply four finite joint offsets in degrees (joint1 through joint4)."
        request = ludo_player.srv.MovePiecePlan.Request()
        if (not hasattr(request, "pieces") or not hasattr(request, "move_to_pickup_only")
                or not hasattr(request, "pickup_tilt_radians")):
            return "MovePiecePlan interface outdated. Rebuild ludo_player and source install/setup.bash."
        if not move_to_pickup_only and not pieces:
            return "Pickup requires a camera snapshot with the selected piece first."
        if pieces:
            if grasp_height is None or not numpy.isfinite(grasp_height) or grasp_height <= 0:
                return "Grasp height must be a positive finite distance in metres."
            import ludo_player.msg

            for piece, piece_offsets, piece_tilt_degrees in pieces:
                position = numpy.asarray(piece.board_position, dtype=float)
                piece_offsets = numpy.asarray(piece_offsets, dtype=float)
                if position.shape != (3,) or not numpy.isfinite(position).all():
                    return "Every piece needs three finite measured world coordinates."
                if (piece_offsets.shape != (4,) or not numpy.isfinite(piece_offsets).all()
                        or not numpy.isfinite(piece_tilt_degrees)):
                    return "Every piece needs four finite joint offsets and a finite tilt in degrees."
                entry = ludo_player.msg.DetectedPiece()
                entry.color = piece.color
                entry.base.header.frame_id = "world"
                entry.base.point.x, entry.base.point.y, entry.base.point.z = map(float, position)
                entry.joint_offsets = numpy.deg2rad(piece_offsets).tolist()
                entry.gripper_tilt_radians = float(numpy.deg2rad(piece_tilt_degrees))
                entry.grasp_height = float(grasp_height)
                request.pieces.append(entry)
        request.move_to_pickup_only = move_to_pickup_only
        request.pickup_tilt_radians = float(numpy.deg2rad(pickup_tilt_degrees))
        request.lifted_tilt_radians = float(numpy.deg2rad(lifted_tilt_degrees))
        request.joint_offsets = numpy.deg2rad(offsets).tolist()
        request.pickup_position.x, request.pickup_position.y, request.pickup_position.z = map(float, pickup)
        request.lifted_position.x, request.lifted_position.y, request.lifted_position.z = map(float, lifted)
        if not move_to_pickup_only:
            destination = numpy.asarray(destination_position, dtype=float)
            lifted_destination = numpy.asarray(lifted_destination_position, dtype=float)
            destination_offsets = (numpy.zeros(4) if destination_joint_offsets is None
                                   else numpy.asarray(destination_joint_offsets, dtype=float))
            if any(point.shape != (3,) or not numpy.isfinite(point).all()
                   for point in (destination, lifted_destination)):
                return "Destination and lifted destination must contain three finite world coordinates."
            if not numpy.isfinite([destination_tilt_degrees, lifted_destination_tilt_degrees]).all():
                return "Supply finite destination tilt angles in degrees."
            if destination_offsets.shape != (4,) or not numpy.isfinite(destination_offsets).all():
                return "Supply four finite destination joint offsets in degrees."
            request.destination_position.x, request.destination_position.y, request.destination_position.z = map(float, destination)
            request.lifted_destination_position.x, request.lifted_destination_position.y, request.lifted_destination_position.z = map(float, lifted_destination)
            request.destination_tilt_radians = float(numpy.deg2rad(destination_tilt_degrees))
            request.lifted_destination_tilt_radians = float(numpy.deg2rad(lifted_destination_tilt_degrees))
            request.destination_joint_offsets = numpy.deg2rad(destination_offsets).tolist()
        print(f"sending service /move_piece_plan: pickup={pickup.tolist()}, lifted={lifted.tolist()} (world m), "
              f"pickup_tilt_degrees={pickup_tilt_degrees}, lifted_tilt_degrees={lifted_tilt_degrees}, "
              f"joint_offsets_deg={offsets.tolist()}, move_to_pickup_only={move_to_pickup_only}, "
              f"destination={destination_position}, pieces={len(request.pieces)}", flush=True)
        if move_to_pickup_only:
            self.pending_target = pickup.copy()
            self.pending_joint_offsets = offsets.copy()
        error = self.submit_plan(request, "Move robot" if move_to_pickup_only else "Move piece", on_planned)
        return error or "Planning complete robot movement…"

    def execute(self, plan_id):
        """Execute a previously prepared plan without calculating another path."""
        if self.node is None:
            return self.error
        error = self.request_error(self.execute_client)
        if error:
            if self.continuing_plan_id == plan_id:
                self.finish_attempt(False, error)
            return error
        if not isinstance(plan_id, str) or not plan_id:
            return "Supply a prepared movement's plan ID."
        import ludo_player.srv

        request = ludo_player.srv.MovePieceExecute.Request()
        request.plan_id = plan_id
        prepared = self.prepared_moves.get(plan_id)
        kind = "Move piece" if prepared is None else prepared["kind"]
        if prepared is not None and kind == "Move robot":
            self.pending_target = prepared["target"].copy()
            self.pending_joint_offsets = prepared["offsets"].copy()
        print(f"sending service /move_piece_execute: plan_id={plan_id}", flush=True)
        error = self.submit_move(
            request, kind, client=self.execute_client,
            continue_attempt=self.continuing_plan_id == plan_id,
            attempt_request=None if prepared is None else prepared["request"])
        if error is None:
            self.prepared_moves.pop(plan_id, None)
        return error or "Executing prepared robot movement…"

    def roll_dice(self, pickup_position, *, joint_offsets=None, move_to_pickup_only=False):
        if self.node is None:
            return self.error
        import ludo_player.srv

        if not hasattr(ludo_player.srv, "RollDice"):
            return "RollDice service interface unavailable. Rebuild ludo_player and source install/setup.bash."
        request = ludo_player.srv.RollDice.Request()
        if not hasattr(request, "move_to_pickup_only") or not hasattr(request, "joint_offsets"):
            return "RollDice service interface outdated. Rebuild ludo_player and source install/setup.bash."
        if self.roll_client is None:
            self.roll_client = self.node.create_client(ludo_player.srv.RollDice, "/roll_dice")
        error = self.request_error(self.roll_client)
        if error:
            return error
        position = numpy.asarray(pickup_position, dtype=numpy.float64)
        if position.shape != (3,) or not numpy.isfinite(position).all():
            return "Dice grasp position must contain three finite world coordinates."
        offsets = numpy.zeros(4) if joint_offsets is None else numpy.asarray(joint_offsets, dtype=float)
        if offsets.shape != (4,) or not numpy.isfinite(offsets).all():
            return "Supply four finite joint offsets in degrees (joint1 through joint4)."
        request.move_to_pickup_only = move_to_pickup_only
        request.joint_offsets = numpy.deg2rad(offsets).tolist()
        request.pickup_position.x, request.pickup_position.y, request.pickup_position.z = map(float, position)
        if move_to_pickup_only:
            self.pending_target = position.copy()
            self.pending_joint_offsets = offsets.copy()
        print(f"sending service /roll_dice: pickup={position.tolist()} (world m), "
              f"joint_offsets_deg={offsets.tolist()}, move_to_pickup_only={move_to_pickup_only}", flush=True)
        error = self.submit_move(request, "Move robot" if move_to_pickup_only else "Roll dice", client=self.roll_client)
        return error or ("Moving to dice…" if move_to_pickup_only else "Rolling dice…")

    def adjust(self, target, *, gripper_tilt_degrees, joint_offsets=None):
        if self.node is None:
            return self.error
        error = self.request_error(self.move_arm_client)
        if error:
            return error
        import ludo_player.srv

        position = numpy.asarray(target, dtype=numpy.float64)
        if position.shape != (3,) or not numpy.isfinite(position).all():
            return "Grasp target must contain three finite coordinates."
        if not numpy.isfinite(gripper_tilt_degrees):
            return "Supply a finite tilt angle in degrees."
        offsets = numpy.zeros(4) if joint_offsets is None else numpy.asarray(joint_offsets, dtype=float)
        if offsets.shape != (4,) or not numpy.isfinite(offsets).all():
            return "Supply four finite joint offsets in degrees (joint1 through joint4)."
        request = ludo_player.srv.MoveArmToPosition.Request()
        request.gripper_tilt_radians = float(numpy.deg2rad(gripper_tilt_degrees))
        request.joint_offsets = numpy.deg2rad(offsets).tolist()
        self.pending_joint_offsets = offsets.copy()
        request.target.x, request.target.y, request.target.z = map(float, position)
        self.joint_offsets = None
        print(f"sending service /move_arm_to_position: target={position.tolist()} (world m), "
              f"gripper_tilt_degrees={gripper_tilt_degrees}, joint_offsets_deg={offsets.tolist()}", flush=True)
        error = self.submit_move(request, "Offset", client=self.move_arm_client)
        return error or "Adjusting joint offsets…"

    def move_arm_home(self):
        if self.node is None:
            return self.error
        error = self.request_error(self.home_client)
        if error:
            return error
        import ludo_player.srv

        request = ludo_player.srv.MoveArmHome.Request()
        print("sending service /move_arm_home", flush=True)
        self.pending = self.home_client.call_async(request)
        self.pending_client = self.home_client
        self.pending_kind = "Home"
        self.deadline = time.monotonic() + 120.0
        return "Moving robot to its initial position…"

    def gripper(self, posture):
        if self.node is None:
            return self.error
        if self.pending is not None:
            return "Waiting for the previous robot request."
        if not self.gripper_client.server_is_ready():
            return "Gripper controller unavailable. Start the robot launch."
        import ament_index_python.packages
        import control_msgs.action
        import rclpy.task
        import xacro

        try:
            config = pathlib.Path(ament_index_python.packages.get_package_share_directory("ludo_player")) / "config"
            semantic = xml.etree.ElementTree.fromstring(
                xacro.process_file(str(config / "open_manipulator_x_overrides.srdf.xacro")).toxml())
            joint = semantic.find(f"group_state[@name='{posture}'][@group='gripper']/joint")
            goal = control_msgs.action.GripperCommand.Goal()
            goal.command.position = float(joint.get("value"))
        except Exception as error:
            return f"Cannot read gripper target: {error}"
        pending = rclpy.task.Future()
        self.pending, self.pending_client = pending, self.gripper_client
        self.pending_kind = "Gripper"
        self.deadline = time.monotonic() + 30.0
        print(f"sending action /gripper_controller/gripper_cmd: posture={posture}, "
              f"position={goal.command.position} m", flush=True)
        try:
            self.gripper_client.send_goal_async(goal).add_done_callback(
                lambda future: self.gripper_sent(future, pending))
        except Exception as error:
            pending.set_exception(error)
        return f"Moving gripper to {posture}…"

    def gripper_sent(self, future, pending):
        try:
            handle = future.result()
            if pending.done() or pending.cancelled():
                if handle.accepted:
                    print("sending action cancellation /gripper_controller/gripper_cmd", flush=True)
                    handle.cancel_goal_async()
                return
            if not handle.accepted:
                raise RuntimeError("Gripper command was rejected.")
            self.gripper_goal = handle
            handle.get_result_async().add_done_callback(lambda future: self.gripper_finished(future, pending))
        except Exception as error:
            if not pending.done() and not pending.cancelled():
                pending.set_exception(error)

    def gripper_finished(self, future, pending):
        if pending.done() or pending.cancelled():
            return
        self.gripper_goal = None
        try:
            import action_msgs.msg

            result = future.result()
            success = result.status == action_msgs.msg.GoalStatus.STATUS_SUCCEEDED and result.result.reached_goal
            pending.set_result(types.SimpleNamespace(
                success=success, message="Gripper target reached." if success else "Gripper target was not reached."))
        except Exception as error:
            pending.set_exception(error)

    def cancel_pending(self, message="Request cancelled locally; robot outcome unknown."):
        if self.pending_client == self.gripper_client:
            if self.gripper_goal is not None:
                print("sending action cancellation /gripper_controller/gripper_cmd", flush=True)
                self.gripper_goal.cancel_goal_async()
                self.gripper_goal = None
        else:
            self.pending_client.remove_pending_request(self.pending)
        self.pending.cancel()
        self.pending = None
        self.pending_phase = self.pending_on_planned = self.pending_plan_request = None
        self.finish_attempt(None, message)

    def plan_finished(self, response):
        if not response.plan_id:
            raise RuntimeError("Planning succeeded without a plan ID.")
        request, callback = self.pending_plan_request, self.pending_on_planned
        self.pending_phase = self.pending_on_planned = self.pending_plan_request = None
        self.prepared_moves[response.plan_id] = {
            "kind": self.pending_kind,
            "request": request,
            "target": numpy.array([request.pickup_position.x, request.pickup_position.y,
                                   request.pickup_position.z]),
            "offsets": numpy.rad2deg(request.joint_offsets),
        }
        if callback is None:
            self.finish_attempt(True, response.message)
            return response.message
        self.continuing_plan_id = response.plan_id
        try:
            message = callback(response.plan_id)
        finally:
            self.continuing_plan_id = None
        if self.pending is None:
            self.finish_attempt(True, response.message)
        return message or response.message

    def check_updates(self):
        if self.node is None:
            return None
        self.executor.spin_once(timeout_sec=0.0)
        tilt_message = self.refresh_tilt_ranges()
        if self.pending is None:
            return tilt_message
        if self.pending.done():
            future, self.pending = self.pending, None
            try:
                response = future.result()
                if response.success and self.pending_phase == "plan":
                    return self.plan_finished(response)
                self.pending_phase = self.pending_on_planned = self.pending_plan_request = None
                self.finish_attempt(bool(response.success), response.message)
                if response.success and self.pending_kind == "Move robot":
                    self.last_move_position = self.pending_target.copy()
                    self.joint_offsets = self.pending_joint_offsets.copy()
                elif response.success and self.pending_kind == "Offset":
                    self.joint_offsets = self.pending_joint_offsets.copy()
                elif response.success and self.pending_kind == "Home":
                    self.last_move_position = self.joint_offsets = None
                return response.message if response.success else self.pending_kind + " failed: " + response.message
            except Exception as error:
                self.pending_phase = self.pending_on_planned = self.pending_plan_request = None
                self.finish_attempt(False, str(error))
                return f"{self.pending_kind} failed: {error}"
        if time.monotonic() >= self.deadline:
            if self.pending_kind == "Roll dice":
                self.deadline = time.monotonic() + 180.0
                return "Still waiting for the dice-roll result; another roll is blocked until it finishes."
            message = "Scene request timed out. Check the robot; a requested move may still be running."
            self.cancel_pending(message)
            return message
        return None

    def close(self):
        if self.node is not None:
            if self.tilt_pending is not None:
                self.tilt_client.remove_pending_request(self.tilt_pending)
                self.tilt_pending.cancel()
            if self.pending is not None:
                self.cancel_pending()
            self.executor.shutdown()
            self.gripper_client.destroy()
            self.node.destroy_node()
            self.context.try_shutdown()
