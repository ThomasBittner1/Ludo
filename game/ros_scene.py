"""Send world positions in metres and convert bend and arm offsets to ROS radians."""

import time
import pathlib
import types
import xml.etree.ElementTree

import numpy

BEND_MARGIN_DEGREES = 0.1
PIECE_MATCH_DISTANCE = 0.005


class PieceSender:
    def __init__(self):
        self.node = None
        self.context = None
        self.pending = None
        self.roll_client = None
        self.update_pieces_client = None
        self.synced_pieces = {}
        self.pending_pieces = None
        self.pending_client = None
        self.pending_kind = "Request"
        self.attempt_logger = None
        self.pending_attempt = None
        self.pending_started = None
        self.joint_state = None
        self.joint_state_received = None
        self.gripper_goal = None
        self.last_move_position = None
        self.joint_offsets = None
        self.bend_heights = None
        self.bend_ranges = None
        self.zero_bend_distances = {}
        self.bend_pending = None
        self.bend_error = "waiting for the robot"
        self.available_ids = []
        self.ids_pending = None
        self.refresh_at = 0.0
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
        self.context = rclpy.context.Context()
        rclpy.init(args=[], context=self.context)
        self.node = rclpy.node.Node("ludo_camera", context=self.context)
        self.executor = rclpy.executors.SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.joint_subscription = self.node.create_subscription(
            sensor_msgs.msg.JointState, "/joint_states", self.update_joint_state,
            rclpy.qos.qos_profile_sensor_data)
        self.client = self.node.create_client(ludo_player.srv.AddPiece, "/add_piece")
        self.jog_client = self.node.create_client(ludo_player.srv.JogGrasp, "/jog_grasp")
        self.gripper_client = rclpy.action.ActionClient(
            self.node, control_msgs.action.GripperCommand, "/gripper_controller/gripper_cmd")
        self.default_client = self.node.create_client(ludo_player.srv.DefaultPose, "/default_pose")
        self.move_client = self.node.create_client(ludo_player.srv.MovePiece, "/move_piece")
        self.pieces_client = self.node.create_client(ludo_player.srv.GetPieces, "/get_pieces")
        self.bend_client = self.node.create_client(ludo_player.srv.GetBendRanges, "/get_bend_ranges")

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

    def submit_move(self, request, kind="Move piece", *, client=None):
        import ludo_player.srv

        jog = isinstance(request, ludo_player.srv.JogGrasp.Request)
        if client is None:
            client = self.jog_client if jog else self.move_client
        self.pending_kind = kind
        if not jog:
            self.last_move_position = self.joint_offsets = None
        self.pending_started = time.monotonic()
        self.pending_attempt = None
        if self.attempt_logger is not None:
            import rosidl_runtime_py.convert

            state = None if self.joint_state is None else dict(
                self.joint_state, age_seconds=self.pending_started - self.joint_state_received)
            self.pending_attempt = self.attempt_logger.start_attempt(
                rosidl_runtime_py.convert.message_to_ordereddict(request), state,
                command=f"{kind}: {client.srv_name}")
        try:
            self.pending = client.call_async(request)
        except Exception as error:
            self.finish_attempt(False, str(error))
            return f"{kind} failed: {error}"
        self.pending_client = client
        self.deadline = time.monotonic() + (120.0 if jog else 180.0)
        return None

    def run_again(self, record):
        if self.node is None:
            return self.error
        jog = record["command"].endswith(": /jog_grasp")
        error = self.request_error(self.jog_client if jog else self.move_client)
        if error:
            return error
        import ludo_player.srv
        import rosidl_runtime_py.set_message

        try:
            request = (ludo_player.srv.JogGrasp if jog else ludo_player.srv.MovePiece).Request()
            rosidl_runtime_py.set_message.set_message_fields(request, record["parameters"])
        except Exception as error:
            return f"Cannot repeat attempt: {error}"
        just_move_to = not jog and request.just_move_to
        if jog or just_move_to:
            target = request.target if jog else request.pickup_position
            self.pending_target = numpy.array([target.x, target.y, target.z])
            self.pending_joint_offsets = numpy.rad2deg(request.joint_offsets)
            self.last_move_position = self.joint_offsets = None
        error = self.submit_move(request, "Move robot" if jog or just_move_to else "Move piece")
        return error or "Running saved movement attempt…"

    def prepare_bend_ranges(self, heights):
        self.bend_heights = tuple(heights)
        self.bend_ranges = None
        self.zero_bend_distances = {}
        self.bend_error = "waiting for the robot"

    def refresh_bend_ranges(self):
        if self.bend_heights is None or self.bend_ranges is not None:
            return None
        if self.bend_pending is None:
            if not self.bend_client.service_is_ready():
                return None
            import ludo_player.srv

            request = ludo_player.srv.GetBendRanges.Request()
            request.heights = self.bend_heights
            print(f"sending service /get_bend_ranges: heights={list(self.bend_heights)} (world m)", flush=True)
            self.bend_pending = self.bend_client.call_async(request)
            self.bend_deadline = time.monotonic() + 120.0
            self.bend_error = "calculating…"
        if self.bend_pending.done():
            future, self.bend_pending = self.bend_pending, None
            try:
                response = future.result()
                if not response.success:
                    raise RuntimeError(response.message)
                self.bend_ranges = response
                for row in response.ranges:
                    if any(low <= 0 <= high for low, high in zip(row.min_bends, row.max_bends)):
                        self.zero_bend_distances[row.height] = max(
                            self.zero_bend_distances.get(row.height, 0.0), row.distance)
                return "Bend ranges ready."
            except Exception as error:
                self.bend_error = f"unavailable: {error}"
                self.bend_heights = None
                return "Bend range calculation failed: " + str(error)
        if time.monotonic() >= self.bend_deadline:
            self.bend_client.remove_pending_request(self.bend_pending)
            self.bend_pending.cancel()
            self.bend_pending = self.bend_heights = None
            self.bend_error = "calculation timed out"
            return "Bend range calculation timed out."
        return None

    def robot_distance(self, position):
        if position is None or self.bend_ranges is None:
            return None
        shoulder = self.bend_ranges.shoulder
        return float(numpy.hypot(position[0] - shoulder.x, position[1] - shoulder.y))

    def bend_range_row(self, position, height):
        if position is None:
            raise ValueError("position unavailable")
        if self.bend_ranges is None:
            raise ValueError(self.bend_error if self.node is not None else self.error)
        distance = self.robot_distance(position)
        rows = [row for row in self.bend_ranges.ranges if abs(row.height - height) < 1e-9]
        if not rows:
            raise ValueError("height unavailable")
        if distance < rows[0].distance - 1e-9 or distance > rows[-1].distance + 1e-9:
            raise ValueError("outside the 20–400 mm table")
        # Round up to the next sampled distance, tolerating floating-point noise at grid points.
        return next(row for row in rows if row.distance >= distance - 1e-9)

    def automatic_bend_degrees(self, position, height):
        row = self.bend_range_row(position, height)
        if self.robot_distance(position) <= self.zero_bend_distances.get(height, 0.0) + 1e-9:
            return 0.0
        if not row.min_bends:
            raise ValueError("position is unreachable")
        candidates = []
        for low, high in zip(row.min_bends, row.max_bends):
            margin = min(numpy.deg2rad(BEND_MARGIN_DEGREES), (high - low) / 2)
            candidates.append(numpy.clip(0.0, low + margin, high - margin))
        return float(numpy.rad2deg(min(candidates, key=abs)))

    def common_bend_degrees(self, positions):
        """Choose the bend nearest zero in the intersection of all requested ranges."""
        if not positions:
            raise ValueError("No positions supplied for a common bend.")
        ranges = [(-numpy.inf, numpy.inf)]
        for position, height in positions:
            row = self.bend_range_row(position, height)
            ranges = [(max(low, other_low), min(high, other_high))
                      for low, high in ranges
                      for other_low, other_high in zip(row.min_bends, row.max_bends)
                      if max(low, other_low) <= min(high, other_high)]
            if not ranges:
                raise ValueError("No common bend is reachable at these positions.")
        return float(numpy.rad2deg(min((numpy.clip(0.0, low, high) for low, high in ranges), key=abs)))

    def bend_range_text(self, position, height):
        try:
            row = self.bend_range_row(position, height)
        except ValueError as error:
            return str(error)
        if not row.min_bends:
            return "unreachable"
        return " or ".join(f"{numpy.rad2deg(low):.1f}° to {numpy.rad2deg(high):.1f}°"
                           for low, high in zip(row.min_bends, row.max_bends))

    def request_error(self, client):
        if self.pending is not None:
            return "Waiting for the previous scene request."
        if not client.service_is_ready():
            return "Scene unavailable. Start the ludo_player simulation.launch.py or real_robot.launch.py launch."
        return None

    def send(self, piece):
        if piece.board_position is None:
            return "Piece has no valid 3D position. Keep the ArUco markers visible."
        if self.node is None:
            return self.error
        error = self.request_error(self.client)
        if error:
            return error
        import ludo_player.srv

        position = numpy.asarray(piece.board_position, dtype=numpy.float64)
        if position.shape != (3,) or not numpy.isfinite(position).all():
            raise ValueError("Piece position must contain three finite coordinates.")
        request = ludo_player.srv.AddPiece.Request()
        request.base.header.frame_id = "world"
        request.base.point.x, request.base.point.y, request.base.point.z = map(float, position)
        request.color = piece.color
        request.id = piece.index
        print(f"sending service /add_piece: id={request.id}, color={request.color}, "
              f"position={position.tolist()} (world m)", flush=True)
        self.pending = self.client.call_async(request)
        self.pending_client = self.client
        self.pending_kind = "Send"
        self.deadline = time.monotonic() + 5.0
        return f"Sending piece {piece.index}…"

    def update_pieces(self, pieces, *, joint_offsets, bends, grasp_height):
        """Replace the scene from a measured snapshot; ROS computes calibrated poses."""
        if self.node is None:
            return self.error
        import ludo_player.msg
        import ludo_player.srv

        if not hasattr(ludo_player.srv, "UpdatePieces") or not hasattr(ludo_player.msg, "DetectedPiece"):
            return "UpdatePieces interface unavailable. Rebuild ludo_player and source install/setup.bash."
        if self.update_pieces_client is None:
            self.update_pieces_client = self.node.create_client(ludo_player.srv.UpdatePieces, "/update_pieces")
        error = self.request_error(self.update_pieces_client)
        if error:
            return error
        if len(pieces) != len(joint_offsets) or len(pieces) != len(bends):
            return "Each piece needs joint offsets and a grasp bend."
        if not numpy.isfinite(grasp_height) or grasp_height <= 0:
            return "Grasp height must be a positive finite distance in metres."
        request = ludo_player.srv.UpdatePieces.Request()
        snapshot = {}
        for piece, offsets, bend in zip(pieces, joint_offsets, bends):
            position = numpy.asarray(piece.board_position, dtype=float)
            offsets = numpy.asarray(offsets, dtype=float)
            if position.shape != (3,) or not numpy.isfinite(position).all():
                return "Every piece needs three finite measured world coordinates."
            if offsets.shape != (4,) or not numpy.isfinite(offsets).all() or not numpy.isfinite(bend):
                return "Every piece needs four finite joint offsets and a finite bend in degrees."
            if type(piece.index) is not int or piece.index < 0 or piece.index in snapshot:
                return "Piece IDs must be distinct nonnegative integers."
            entry = ludo_player.msg.DetectedPiece()
            entry.id, entry.color = piece.index, piece.color
            entry.base.header.frame_id = "world"
            entry.base.point.x, entry.base.point.y, entry.base.point.z = map(float, position)
            entry.joint_offsets = numpy.deg2rad(offsets).tolist()
            entry.bend = float(numpy.deg2rad(bend))
            entry.grasp_height = float(grasp_height)
            request.pieces.append(entry)
            snapshot[piece.index] = {"color": piece.color, "position": position.copy()}
        try:
            future = self.update_pieces_client.call_async(request)
        except Exception as error:
            self.synced_pieces = {}
            return f"Update ROS pieces failed: {error}"
        self.pending = future
        self.pending_client = self.update_pieces_client
        self.pending_kind = "Update ROS pieces"
        self.pending_pieces = snapshot
        self.deadline = time.monotonic() + 30.0
        print(f"sending service /update_pieces: {len(request.pieces)} measured pieces with joint offsets", flush=True)
        return f"Updating {len(request.pieces)} ROS pieces…"

    def synced_piece_id(self, piece):
        """Match the measured piece, rather than its unstable per-frame contour ID."""
        if piece.board_position is None:
            return None
        candidates = [(float(numpy.linalg.norm(record["position"] - piece.board_position)), piece_id)
                      for piece_id, record in self.synced_pieces.items()
                      if record["color"] == piece.color and piece_id in self.available_ids]
        if not candidates:
            return None
        distance, piece_id = min(candidates)
        return piece_id if distance <= PIECE_MATCH_DISTANCE else None

    def move(self, pickup_position, lifted_position, *, pickup_bend, lifted_bend, joint_offsets=None,
             just_move_to=False, destination_position=None, lifted_destination_position=None,
             destination_bend=0.0, lifted_destination_bend=0.0, destination_joint_offsets=None,
             piece_id=None):
        if self.node is None:
            return self.error
        error = self.request_error(self.move_client)
        if error:
            return error
        import ludo_player.srv

        pickup = numpy.asarray(pickup_position, dtype=numpy.float64)
        lifted = numpy.asarray(lifted_position, dtype=numpy.float64)
        if any(position.shape != (3,) or not numpy.isfinite(position).all() for position in (pickup, lifted)):
            return "Pickup and lifted positions must contain three finite world coordinates."
        if not numpy.isfinite([pickup_bend, lifted_bend]).all():
            return "Supply finite pickup and lifted bend angles in degrees."
        offsets = numpy.zeros(4) if joint_offsets is None else numpy.asarray(joint_offsets, dtype=float)
        if offsets.shape != (4,) or not numpy.isfinite(offsets).all():
            return "Supply four finite joint offsets in degrees (joint1 through joint4)."
        request = ludo_player.srv.MovePiece.Request()
        if piece_id is not None:
            if not hasattr(request, "has_piece") or not hasattr(request, "piece_id"):
                return "MovePiece interface outdated. Rebuild ludo_player and source install/setup.bash."
            if type(piece_id) is not int or piece_id < 0:
                return "Piece ID must be a nonnegative integer."
            request.has_piece = True
            request.piece_id = piece_id
        request.just_move_to = just_move_to
        request.pickup_bend = float(numpy.deg2rad(pickup_bend))
        request.lifted_bend = float(numpy.deg2rad(lifted_bend))
        request.joint_offsets = numpy.deg2rad(offsets).tolist()
        request.pickup_position.x, request.pickup_position.y, request.pickup_position.z = map(float, pickup)
        request.lifted_position.x, request.lifted_position.y, request.lifted_position.z = map(float, lifted)
        if destination_position is not None:
            destination = numpy.asarray(destination_position, dtype=float)
            lifted_destination = numpy.asarray(lifted_destination_position, dtype=float)
            destination_offsets = (numpy.zeros(4) if destination_joint_offsets is None
                                   else numpy.asarray(destination_joint_offsets, dtype=float))
            if any(point.shape != (3,) or not numpy.isfinite(point).all()
                   for point in (destination, lifted_destination)):
                return "Destination and lifted destination must contain three finite world coordinates."
            if not numpy.isfinite([destination_bend, lifted_destination_bend]).all():
                return "Supply finite destination bend angles in degrees."
            if destination_offsets.shape != (4,) or not numpy.isfinite(destination_offsets).all():
                return "Supply four finite destination joint offsets in degrees."
            request.has_destination = True
            request.destination_position.x, request.destination_position.y, request.destination_position.z = map(float, destination)
            request.lifted_destination_position.x, request.lifted_destination_position.y, request.lifted_destination_position.z = map(float, lifted_destination)
            request.destination_bend = float(numpy.deg2rad(destination_bend))
            request.lifted_destination_bend = float(numpy.deg2rad(lifted_destination_bend))
            request.destination_joint_offsets = numpy.deg2rad(destination_offsets).tolist()
        print(f"sending service /move_piece: pickup={pickup.tolist()}, lifted={lifted.tolist()} (world m), "
              f"pickup_bend_deg={pickup_bend}, lifted_bend_deg={lifted_bend}, "
              f"joint_offsets_deg={offsets.tolist()}, just_move_to={just_move_to}, "
              f"destination={destination_position}", flush=True)
        if just_move_to:
            self.pending_target = pickup.copy()
            self.pending_joint_offsets = offsets.copy()
        error = self.submit_move(request, "Move robot" if just_move_to else "Move piece")
        return error or ("Moving robot to position…" if just_move_to else
                         "Moving piece to destination…" if request.has_destination else "Running pickup-and-return motion…")

    def roll_dice(self, pickup_position, *, joint_offsets=None, just_move_to=False):
        if self.node is None:
            return self.error
        import ludo_player.srv

        if not hasattr(ludo_player.srv, "RollDice"):
            return "RollDice service interface unavailable. Rebuild ludo_player and source install/setup.bash."
        request = ludo_player.srv.RollDice.Request()
        if not hasattr(request, "just_move_to") or not hasattr(request, "joint_offsets"):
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
        request.just_move_to = just_move_to
        request.joint_offsets = numpy.deg2rad(offsets).tolist()
        request.pickup_position.x, request.pickup_position.y, request.pickup_position.z = map(float, position)
        if just_move_to:
            self.pending_target = position.copy()
            self.pending_joint_offsets = offsets.copy()
        print(f"sending service /roll_dice: pickup={position.tolist()} (world m), "
              f"joint_offsets_deg={offsets.tolist()}, just_move_to={just_move_to}", flush=True)
        error = self.submit_move(request, "Move robot" if just_move_to else "Roll dice", client=self.roll_client)
        return error or ("Moving to dice…" if just_move_to else "Rolling dice…")

    def adjust(self, target, *, bend, joint_offsets=None, new_reference=False):
        if self.node is None:
            return self.error
        error = self.request_error(self.jog_client)
        if error:
            return error
        import ludo_player.srv

        position = numpy.asarray(target, dtype=numpy.float64)
        if position.shape != (3,) or not numpy.isfinite(position).all():
            return "Grasp target must contain three finite coordinates."
        if not numpy.isfinite(bend):
            return "Supply a finite bend angle in degrees."
        offsets = numpy.zeros(4) if joint_offsets is None else numpy.asarray(joint_offsets, dtype=float)
        if offsets.shape != (4,) or not numpy.isfinite(offsets).all():
            return "Supply four finite joint offsets in degrees (joint1 through joint4)."
        request = ludo_player.srv.JogGrasp.Request()
        request.bend = float(numpy.deg2rad(bend))
        request.joint_offsets = numpy.deg2rad(offsets).tolist()
        self.pending_joint_offsets = offsets.copy()
        request.target.x, request.target.y, request.target.z = map(float, position)
        self.pending_target = position.copy()
        if new_reference:
            self.last_move_position = None
        self.joint_offsets = None
        print(f"sending service /jog_grasp: target={position.tolist()} (world m), "
              f"bend_deg={bend}, joint_offsets_deg={offsets.tolist()}, new_reference={new_reference}", flush=True)
        error = self.submit_move(request, "Move robot" if new_reference else "Offset")
        return error or ("Moving robot to position…" if new_reference else "Adjusting joint offsets…")

    def default_pose(self):
        if self.node is None:
            return self.error
        error = self.request_error(self.default_client)
        if error:
            return error
        import ludo_player.srv

        request = ludo_player.srv.DefaultPose.Request()
        print("sending service /default_pose", flush=True)
        self.pending = self.default_client.call_async(request)
        self.pending_client = self.default_client
        self.pending_kind = "Default"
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
        if self.pending_kind == "Update ROS pieces":
            self.synced_pieces = {}
            self.pending_pieces = None
        if self.pending_client == self.gripper_client:
            if self.gripper_goal is not None:
                print("sending action cancellation /gripper_controller/gripper_cmd", flush=True)
                self.gripper_goal.cancel_goal_async()
                self.gripper_goal = None
        else:
            self.pending_client.remove_pending_request(self.pending)
        self.pending.cancel()
        self.pending = None
        self.finish_attempt(None, message)

    def refresh_pieces(self):
        if self.pending is not None and self.pending_client != self.client:
            return
        if not self.pieces_client.service_is_ready():
            self.available_ids = []
            self.synced_pieces = {}
            return
        now = time.monotonic()
        if self.ids_pending is not None:
            if self.ids_pending.done():
                future, self.ids_pending = self.ids_pending, None
                try:
                    self.available_ids = sorted(future.result().ids)
                except Exception:
                    self.available_ids = []
            elif now >= self.ids_deadline:
                self.pieces_client.remove_pending_request(self.ids_pending)
                self.ids_pending.cancel()
                self.ids_pending = None
                self.available_ids = []
        if self.ids_pending is None and now >= self.refresh_at:
            import ludo_player.srv

            print("sending service /get_pieces", flush=True)
            self.ids_pending = self.pieces_client.call_async(ludo_player.srv.GetPieces.Request())
            self.ids_deadline = now + 5.0
            self.refresh_at = now + 1.0

    def check_updates(self):
        if self.node is None:
            return None
        self.executor.spin_once(timeout_sec=0.0)
        bend_message = self.refresh_bend_ranges()
        self.refresh_pieces()
        if self.pending is None:
            return bend_message
        if self.pending.done():
            future, self.pending = self.pending, None
            try:
                response = future.result()
                self.finish_attempt(bool(response.success), response.message)
                self.refresh_at = 0.0
                if self.pending_kind == "Update ROS pieces":
                    if response.success:
                        if self.ids_pending is not None:
                            if not self.ids_pending.done():
                                self.pieces_client.remove_pending_request(self.ids_pending)
                                self.ids_pending.cancel()
                            self.ids_pending = None
                        self.synced_pieces = self.pending_pieces
                        self.available_ids = sorted(self.synced_pieces)
                    self.pending_pieces = None
                if response.success and self.pending_kind == "Move robot":
                    self.last_move_position = self.pending_target.copy()
                    self.joint_offsets = self.pending_joint_offsets.copy()
                elif response.success and self.pending_kind == "Offset":
                    self.joint_offsets = self.pending_joint_offsets.copy()
                elif response.success and self.pending_kind == "Default":
                    self.last_move_position = self.joint_offsets = None
                return response.message if response.success else self.pending_kind + " failed: " + response.message
            except Exception as error:
                if self.pending_kind == "Update ROS pieces":
                    self.synced_pieces = {}
                    self.pending_pieces = None
                self.finish_attempt(False, str(error))
                return f"{self.pending_kind} failed: {error}"
        if time.monotonic() >= self.deadline:
            if self.pending_kind == "Roll dice":
                self.deadline = time.monotonic() + 180.0
                return "Still waiting for the dice-roll result; another roll is blocked until it finishes."
            message = ("ROS piece update timed out; the scene update may still complete."
                       if self.pending_kind == "Update ROS pieces" else
                       "Scene request timed out. Check the robot; a requested move may still be running.")
            self.cancel_pending(message)
            return message
        return None

    def close(self):
        if self.node is not None:
            if self.bend_pending is not None:
                self.bend_client.remove_pending_request(self.bend_pending)
                self.bend_pending.cancel()
            if self.pending is not None:
                self.cancel_pending()
            if self.ids_pending is not None:
                self.pieces_client.remove_pending_request(self.ids_pending)
                self.ids_pending.cancel()
            self.executor.shutdown()
            self.gripper_client.destroy()
            self.node.destroy_node()
            self.context.try_shutdown()
