"""Send world positions in metres and convert tilt and arm offsets to ROS radians."""

import time
import types

import numpy

TILT_MARGIN_DEGREES = 0.1
GRIPPER_POSE_NAMES = ("open_piece", "open_dice", "close_piece", "close_dice", "release_piece")
MOTOR_CURRENT_LABELS = (("joint1", "Joint 1"), ("joint2", "Joint 2"),
                        ("joint3", "Joint 3"), ("joint4", "Joint 4"),
                        ("gripper_left_joint", "Gripper"))
MOTOR_CURRENT_INTERFACES = {f"dxl{index}": joint
                            for index, (joint, _label) in enumerate(MOTOR_CURRENT_LABELS, 1)}
# The installed XM430-W350 driver exports Present Current as signed raw counts.
# https://emanual.robotis.com/docs/en/dxl/x/xm430-w350/#present-current126
MOTOR_CURRENT_MA_PER_COUNT = 2.69
MOTOR_CURRENT_TIMEOUT_SECONDS = 1.0


class PieceSender:
    def __init__(self):
        self.node = None
        self.context = None
        self.pending = None
        self.client_rollDice = None
        self.client_rollDicePlan = None
        self.client_selectPiecePlan = None
        self.pending_client = None
        self.pending_kind = "Request"
        self.pending_description = ""
        self.result_sequence = 0
        self.last_result = None
        self.planning_futures = []
        self.dice_planning_futures = []
        self.piece_selection_futures = []
        self.last_move_position = None
        self.joint_offsets = None
        self.tilt_ranges = None
        self.zero_tilt_distances = {}
        self.future_getTiltRangeTables = None
        self.tilt_request_heights = None
        self.tilt_error = "not requested"
        self.error = ""
        self.motor_currents = {}
        self.motor_current_received_at = None
        try:
            import rclpy.context
            import rclpy.executors
            import rclpy.node
            import rclpy.qos
            import control_msgs.msg
            import ludo_player.srv
        except ImportError:
            self.error = "ROS scene unavailable. Source ludo_ws/install/setup.bash before starting the game."
            return
        self.context = rclpy.context.Context()
        rclpy.init(args=[], context=self.context)
        self.node = rclpy.node.Node("ludo_camera", context=self.context)
        self.executor = rclpy.executors.SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.motor_current_subscription = self.node.create_subscription(
            control_msgs.msg.DynamicJointState, "/dynamic_joint_states", self.receive_motor_currents,
            rclpy.qos.QoSProfile(depth=1, reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT))
        self.client_moveArmSimple = self.node.create_client(ludo_player.srv.MoveArmSimple, "/move_arm_simple")
        self.client_moveGripper = self.node.create_client(ludo_player.srv.MoveGripper, "/move_gripper")
        self.client_moveArmHome = self.node.create_client(ludo_player.srv.MoveArmHome, "/move_arm_home")
        self.client_movePiecePlan = self.node.create_client(ludo_player.srv.MovePiecePlan, "/move_piece_plan")
        self.client_movePieceExecute = self.node.create_client(ludo_player.srv.MovePieceExecute, "/move_piece_execute")
        self.client_selectPiecePlan = self.node.create_client(ludo_player.srv.SelectPiecePlan, "/select_piece_plan")
        self.client_rollDicePlan = self.node.create_client(ludo_player.srv.RollDicePlan, "/roll_dice_plan")
        self.client_getTiltRangeTables = self.node.create_client(ludo_player.srv.GetTiltRangeTables, "/get_tilt_range_tables")

    def receive_motor_currents(self, message):
        currents = {}
        for name, interfaces in zip(message.joint_names, message.interface_values):
            joint = MOTOR_CURRENT_INTERFACES.get(name)
            if joint is None:
                continue
            for interface, value in zip(interfaces.interface_names, interfaces.values):
                if interface == "Present Current" and numpy.isfinite(value):
                    currents[joint] = float(value) * MOTOR_CURRENT_MA_PER_COUNT
                    break
        self.motor_currents = currents
        self.motor_current_received_at = time.monotonic()

    def motor_current_values(self):
        """Return signed milliamps; missing or stale feedback remains unavailable."""
        fresh = (self.motor_current_received_at is not None
                 and time.monotonic() - self.motor_current_received_at <= MOTOR_CURRENT_TIMEOUT_SECONDS)
        return {joint: self.motor_currents.get(joint) if fresh else None
                for joint, _label in MOTOR_CURRENT_LABELS}

    def finish_request(self, success, message, completed_moves=0):
        """Publish a terminal request result for controllers without interpreting status text."""
        self.result_sequence += 1
        if self.pending_description:
            message = f"{self.pending_description}: {message}"
        self.last_result = types.SimpleNamespace(success=success, message=message, completed_moves=completed_moves)

    def submit_move(self, request, kind, *, client, description=""):
        import ludo_player.srv

        direct_move = isinstance(request, (ludo_player.srv.MoveArmSimple.Request,
                                          ludo_player.srv.MoveArmHome.Request))
        gripper_move = isinstance(request, ludo_player.srv.MoveGripper.Request)
        self.pending_kind = kind
        self.pending_description = description
        if not direct_move and not gripper_move:
            self.last_move_position = self.joint_offsets = None
        try:
            self.pending = client.call_async(request)
        except Exception as error:
            message = f"{kind} failed: {error}"
            self.finish_request(False, message)
            return message
        self.pending_client = client
        timeout = 30.0 if gripper_move else (120.0 if direct_move else 180.0)
        self.deadline = time.monotonic() + timeout
        return None

    def request_tilt_ranges(self, heights):
        """Request tilt tables, queuing the heights until ROS discovers the service."""
        if self.node is None:
            return self.error
        if self.future_getTiltRangeTables is not None or self.tilt_request_heights is not None:
            return "Tilt range calculation already in progress."
        self.tilt_ranges = None
        self.zero_tilt_distances = {}
        if not self.client_getTiltRangeTables.service_is_ready():
            self.tilt_request_heights = tuple(heights)
            self.tilt_error = "Waiting for tilt range service /get_tilt_range_tables… Retrying automatically."
            return self.tilt_error
        import ludo_player.srv

        request = ludo_player.srv.GetTiltRangeTables.Request()
        request.pickup_height, request.lifted_height = heights
        print(f"sending service /get_tilt_range_tables: pickup_height={request.pickup_height}, lifted_height={request.lifted_height} (world m)", flush=True)
        try:
            self.future_getTiltRangeTables = self.client_getTiltRangeTables.call_async(request)
        except Exception as error:
            self.tilt_error = f"unavailable: {error}"
            return "Tilt range request failed: " + str(error)
        self.tilt_deadline = time.monotonic() + 120.0
        self.tilt_error = "calculating…"
        return None

    def refresh_tilt_ranges(self):
        """Send a queued request after discovery, then collect its result or timeout."""
        if self.tilt_request_heights is not None:
            if not self.client_getTiltRangeTables.service_is_ready():
                return None
            heights, self.tilt_request_heights = self.tilt_request_heights, None
            return self.request_tilt_ranges(heights) or "Calculating tilt ranges…"
        if self.future_getTiltRangeTables is None:
            return None
        if self.future_getTiltRangeTables.done():
            future, self.future_getTiltRangeTables = self.future_getTiltRangeTables, None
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
                return "Tilt range calculation failed: " + str(error)
        if time.monotonic() >= self.tilt_deadline:
            self.client_getTiltRangeTables.remove_pending_request(self.future_getTiltRangeTables)
            self.future_getTiltRangeTables.cancel()
            self.future_getTiltRangeTables = None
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

    def piece_plan_request(self, pickup_position, lifted_position, *, pickup_tilt_degrees, lifted_tilt_degrees,
             joint_offsets, pieces, grasp_height,
             move_to_pickup_only=False,
             destination_position=None, lifted_destination_position=None,
             destination_tilt_degrees=None, lifted_destination_tilt_degrees=None, destination_joint_offsets=None,
             description=""):
        """Build a validated request without submitting or executing it."""
        import ludo_player.srv

        pickup = numpy.asarray(pickup_position, dtype=numpy.float64)
        lifted = numpy.asarray(lifted_position, dtype=numpy.float64)
        if any(position.shape != (3,) or not numpy.isfinite(position).all() for position in (pickup, lifted)):
            raise ValueError("Pickup and lifted positions must contain three finite world coordinates.")
        if not numpy.isfinite([pickup_tilt_degrees, lifted_tilt_degrees]).all():
            raise ValueError("Supply finite pickup and lifted tilt angles in degrees.")
        offsets = numpy.asarray(joint_offsets, dtype=float)
        if offsets.shape != (4,) or not numpy.isfinite(offsets).all():
            raise ValueError("Supply four finite joint offsets in degrees (joint1 through joint4).")
        request = ludo_player.srv.MovePiecePlan.Request()
        if not move_to_pickup_only and not pieces:
            raise ValueError("Pickup requires a camera snapshot with the selected piece first.")
        if pieces:
            if grasp_height is None or not numpy.isfinite(grasp_height) or grasp_height <= 0:
                raise ValueError("Grasp height must be a positive finite distance in metres.")
            import ludo_player.msg

            for piece, piece_offsets, piece_tilt_degrees in pieces:
                position = numpy.asarray(piece.board_position, dtype=float)
                piece_offsets = numpy.asarray(piece_offsets, dtype=float)
                if position.shape != (3,) or not numpy.isfinite(position).all():
                    raise ValueError("Every piece needs three finite measured world coordinates.")
                if (piece_offsets.shape != (4,) or not numpy.isfinite(piece_offsets).all()
                        or not numpy.isfinite(piece_tilt_degrees)):
                    raise ValueError("Every piece needs four finite joint offsets and a finite tilt in degrees.")
                piece_msg = ludo_player.msg.DetectedPiece()
                piece_msg.color = piece.color
                piece_msg.base.header.frame_id = "world"
                piece_msg.base.point.x, piece_msg.base.point.y, piece_msg.base.point.z = map(float, position)
                piece_msg.joint_offsets = numpy.deg2rad(piece_offsets).tolist()
                piece_msg.gripper_tilt_radians = float(numpy.deg2rad(piece_tilt_degrees))
                piece_msg.grasp_height = float(grasp_height)
                request.pieces.append(piece_msg)
        request.move_to_pickup_only = move_to_pickup_only
        request.pickup_tilt_radians = float(numpy.deg2rad(pickup_tilt_degrees))
        request.lifted_tilt_radians = float(numpy.deg2rad(lifted_tilt_degrees))
        request.joint_offsets = numpy.deg2rad(offsets).tolist()
        request.pickup_position.x, request.pickup_position.y, request.pickup_position.z = map(float, pickup)
        request.lifted_position.x, request.lifted_position.y, request.lifted_position.z = map(float, lifted)
        if not move_to_pickup_only:
            destination = numpy.asarray(destination_position, dtype=float)
            lifted_destination = numpy.asarray(lifted_destination_position, dtype=float)
            destination_offsets = numpy.asarray(destination_joint_offsets, dtype=float)
            if any(point.shape != (3,) or not numpy.isfinite(point).all()
                   for point in (destination, lifted_destination)):
                raise ValueError("Destination and lifted destination must contain three finite world coordinates.")
            if (destination_tilt_degrees is None or lifted_destination_tilt_degrees is None
                    or not numpy.isfinite([destination_tilt_degrees, lifted_destination_tilt_degrees]).all()):
                raise ValueError("Supply finite destination tilt angles in degrees.")
            if destination_offsets.shape != (4,) or not numpy.isfinite(destination_offsets).all():
                raise ValueError("Supply four finite destination joint offsets in degrees.")
            request.destination_position.x, request.destination_position.y, request.destination_position.z = map(float, destination)
            request.lifted_destination_position.x, request.lifted_destination_position.y, request.lifted_destination_position.z = map(float, lifted_destination)
            request.destination_tilt_radians = float(numpy.deg2rad(destination_tilt_degrees))
            request.lifted_destination_tilt_radians = float(numpy.deg2rad(lifted_destination_tilt_degrees))
            request.destination_joint_offsets = numpy.deg2rad(destination_offsets).tolist()
        return request

    def plan(self, pickup_position, lifted_position, **parameters):
        """Plan a move and execute it automatically when planning succeeds."""
        description = parameters.get("description", "")
        if self.node is None:
            return f"{description}: {self.error}" if description else self.error
        error = self.request_error(self.client_movePiecePlan)
        if error:
            return f"{description}: {error}" if description else error
        try:
            request = self.piece_plan_request(pickup_position, lifted_position, **parameters)
        except ValueError as error:
            return f"{description}: {error}" if description else str(error)
        if request.move_to_pickup_only:
            self.pending_target = numpy.asarray(pickup_position, dtype=float).copy()
            self.pending_joint_offsets = numpy.asarray(parameters["joint_offsets"], dtype=float).copy()
        print(f"sending service /move_piece_plan: pickup={pickup_position}, "
              f"destination={parameters.get('destination_position')}, pieces={len(request.pieces)}", flush=True)
        error = self.submit_move(request, "Move robot" if request.move_to_pickup_only else "Move piece",
                                 client=self.client_movePiecePlan, description=description)
        return self.last_result.message if error else (description + ": planning…" if description else "Planning complete robot movement…")

    def prepare_piece_plan(self, *, dice_roll_id, following_moves=(), **parameters):
        """Submit a speculative plan independently of the active robot request."""
        if self.node is None:
            raise RuntimeError(self.error)
        if not self.client_movePiecePlan.service_is_ready():
            raise RuntimeError("The piece planning service is unavailable.")
        import ludo_player.msg

        request = self.piece_plan_request(**parameters)
        request.dice_roll_id = dice_roll_id
        for parameters in following_moves:
            following = self.piece_plan_request(**parameters)
            move = ludo_player.msg.PieceMove()
            for name in move.get_fields_and_field_types():
                setattr(move, name, getattr(following, name))
            request.following_moves.append(move)
        future = self.client_movePiecePlan.call_async(request)
        self.planning_futures.append(future)
        return future

    def cancel_piece_plan(self, future):
        if not future.done():
            self.client_movePiecePlan.remove_pending_request(future)
            future.cancel()
        self.planning_futures = [pending for pending in self.planning_futures if pending is not future]

    def select_piece_plan(self, dice_roll_id, plan_id):
        """Keep the required ready plan and stop the other speculative outcomes."""
        if self.node is None:
            raise RuntimeError(self.error)
        if not self.client_selectPiecePlan.service_is_ready():
            raise RuntimeError("The piece-plan selection service is unavailable.")
        if not dice_roll_id or not plan_id:
            raise ValueError("Selecting a piece plan needs the matching dice-roll and plan IDs.")
        import ludo_player.srv

        request = ludo_player.srv.SelectPiecePlan.Request()
        request.dice_roll_id = dice_roll_id
        request.plan_id = plan_id
        print(f"sending service /select_piece_plan: dice_roll_id={dice_roll_id}, plan_id={plan_id}", flush=True)
        future = self.client_selectPiecePlan.call_async(request)
        self.piece_selection_futures.append(future)
        return future

    def cancel_piece_selection(self, future):
        if not future.done():
            self.client_selectPiecePlan.remove_pending_request(future)
            future.cancel()
        self.piece_selection_futures = [pending for pending in self.piece_selection_futures if pending is not future]

    def prepare_dice_plan(self, piece_plan_id, pickup_position, *, joint_offsets):
        """Plan the next roll independently of the piece move currently executing."""
        if self.node is None:
            raise RuntimeError(self.error)
        import ludo_player.srv

        if self.client_rollDicePlan is None:
            self.client_rollDicePlan = self.node.create_client(ludo_player.srv.RollDicePlan, "/roll_dice_plan")
        if not self.client_rollDicePlan.service_is_ready():
            raise RuntimeError("The dice planning service is unavailable.")
        if not piece_plan_id:
            raise ValueError("Planning the next dice roll needs the piece plan being executed.")
        position = numpy.asarray(pickup_position, dtype=float)
        offsets = numpy.asarray(joint_offsets, dtype=float)
        if position.shape != (3,) or not numpy.isfinite(position).all():
            raise ValueError("Dice pickup must contain three finite world coordinates.")
        if offsets.shape != (4,) or not numpy.isfinite(offsets).all():
            raise ValueError("Supply four finite dice joint offsets in degrees.")
        request = ludo_player.srv.RollDicePlan.Request()
        request.piece_plan_id = piece_plan_id
        request.pickup_position.x, request.pickup_position.y, request.pickup_position.z = map(float, position)
        request.joint_offsets = numpy.deg2rad(offsets).tolist()
        print(f"sending service /roll_dice_plan: piece_plan_id={piece_plan_id}, "
              f"pickup={position.tolist()} (world m)", flush=True)
        future = self.client_rollDicePlan.call_async(request)
        self.dice_planning_futures.append(future)
        return future

    def cancel_dice_plan(self, future):
        if not future.done():
            self.client_rollDicePlan.remove_pending_request(future)
            future.cancel()
        self.dice_planning_futures = [pending for pending in self.dice_planning_futures if pending is not future]

    def roll_dice(self, pickup_position, *, joint_offsets, move_to_pickup_only, dice_roll_id="", plan_id=""):
        if self.node is None:
            return self.error
        import ludo_player.srv

        request = ludo_player.srv.RollDice.Request()
        request.dice_roll_id = dice_roll_id
        request.plan_id = plan_id
        if self.client_rollDice is None:
            self.client_rollDice = self.node.create_client(ludo_player.srv.RollDice, "/roll_dice")
        error = self.request_error(self.client_rollDice)
        if error:
            return error
        position = numpy.asarray(pickup_position, dtype=numpy.float64)
        if position.shape != (3,) or not numpy.isfinite(position).all():
            return "Dice grasp position must contain three finite world coordinates."
        offsets = numpy.asarray(joint_offsets, dtype=float)
        if offsets.shape != (4,) or not numpy.isfinite(offsets).all():
            return "Supply four finite joint offsets in degrees (joint1 through joint4)."
        request.move_to_pickup_only = move_to_pickup_only
        request.joint_offsets = numpy.deg2rad(offsets).tolist()
        request.pickup_position.x, request.pickup_position.y, request.pickup_position.z = map(float, position)
        if move_to_pickup_only:
            self.pending_target = position.copy()
            self.pending_joint_offsets = offsets.copy()
        print(f"sending service /roll_dice: pickup={position.tolist()} (world m), "
              f"joint_offsets_deg={offsets.tolist()}, move_to_pickup_only={move_to_pickup_only}, "
              f"plan_id={plan_id}", flush=True)
        error = self.submit_move(request, "Move robot" if move_to_pickup_only else "Roll dice", client=self.client_rollDice)
        return error or ("Moving to dice…" if move_to_pickup_only else
                         "Executing prepared dice roll…" if plan_id else "Rolling dice…")

    def adjust(self, target, *, gripper_tilt_degrees, joint_offsets):
        if self.node is None:
            return self.error
        error = self.request_error(self.client_moveArmSimple)
        if error:
            return error
        import ludo_player.srv

        position = numpy.asarray(target, dtype=numpy.float64)
        if position.shape != (3,) or not numpy.isfinite(position).all():
            return "Grasp target must contain three finite coordinates."
        if not numpy.isfinite(gripper_tilt_degrees):
            return "Supply a finite tilt angle in degrees."
        offsets = numpy.asarray(joint_offsets, dtype=float)
        if offsets.shape != (4,) or not numpy.isfinite(offsets).all():
            return "Supply four finite joint offsets in degrees (joint1 through joint4)."
        request = ludo_player.srv.MoveArmSimple.Request()
        request.gripper_tilt_radians = float(numpy.deg2rad(gripper_tilt_degrees))
        request.joint_offsets = numpy.deg2rad(offsets).tolist()
        self.pending_joint_offsets = offsets.copy()
        request.target.x, request.target.y, request.target.z = map(float, position)
        self.joint_offsets = None
        print(f"sending service /move_arm_simple: target={position.tolist()} (world m), "
              f"gripper_tilt_degrees={gripper_tilt_degrees}, joint_offsets_deg={offsets.tolist()}", flush=True)
        error = self.submit_move(request, "Offset", client=self.client_moveArmSimple)
        return error or "Adjusting joint offsets…"

    def move_arm_home(self):
        if self.node is None:
            return self.error
        error = self.request_error(self.client_moveArmHome)
        if error:
            return error
        import ludo_player.srv

        request = ludo_player.srv.MoveArmHome.Request()
        print("sending service /move_arm_home", flush=True)
        error = self.submit_move(request, "Home", client=self.client_moveArmHome)
        return error or "Moving robot to its initial position…"

    def gripper(self, pose_name):
        if self.node is None:
            return self.error
        error = self.request_error(self.client_moveGripper)
        if error:
            return error
        import ludo_player.srv

        request = ludo_player.srv.MoveGripper.Request()
        request.pose = pose_name
        print(f"sending service /move_gripper: pose={pose_name}", flush=True)
        error = self.submit_move(request, "Gripper", client=self.client_moveGripper)
        return error or f"Moving gripper to {pose_name}…"

    def cancel_pending(self, message="Request cancelled locally; robot outcome unknown."):
        self.pending.cancel()
        self.pending_client.remove_pending_request(self.pending)
        self.pending = None
        self.finish_request(None, message)

    def plan_finished(self, response):
        return self.execute_piece_plan(response.plan_id, kind=self.pending_kind, description=self.pending_description)

    def execute_piece_plan(self, plan_id, *, kind="Move piece", description=""):
        """Execute a cached task without making another planning request."""
        if self.node is None:
            return self.error
        if not plan_id:
            raise RuntimeError("Planning succeeded without a plan ID.")
        if self.pending is None:
            self.pending_description = description
        error = self.request_error(self.client_movePieceExecute)
        if error:
            self.finish_request(False, error)
            return self.last_result.message
        import ludo_player.srv

        request = ludo_player.srv.MovePieceExecute.Request()
        request.plan_id = plan_id
        print(f"sending service /move_piece_execute: plan_id={plan_id}", flush=True)
        error = self.submit_move(request, kind, client=self.client_movePieceExecute, description=description)
        return self.last_result.message if error else (description + ": executing…" if description else "Executing prepared robot movement…")

    def process_ros_events(self):
        if self.node is None:
            return None
        self.executor.spin_once(timeout_sec=0.0)
        self.planning_futures = [future for future in self.planning_futures if not future.done()]
        self.dice_planning_futures = [future for future in self.dice_planning_futures if not future.done()]
        self.piece_selection_futures = [future for future in self.piece_selection_futures if not future.done()]
        tilt_message = self.refresh_tilt_ranges()
        if self.pending is None:
            return tilt_message
        if self.pending.done():
            future, self.pending = self.pending, None
            try:
                response = future.result()
                if response.success and self.pending_client == self.client_movePiecePlan:
                    return self.plan_finished(response)
                if response.success and self.pending_kind == "Move robot":
                    self.last_move_position = self.pending_target.copy()
                    self.joint_offsets = self.pending_joint_offsets.copy()
                elif response.success and self.pending_kind == "Offset":
                    self.joint_offsets = self.pending_joint_offsets.copy()
                elif response.success and self.pending_kind == "Home":
                    self.last_move_position = self.joint_offsets = None
                message = response.message if response.success else self.pending_kind + " failed: " + response.message
                self.finish_request(response.success, message, getattr(response, "completed_moves", 0))
                return self.last_result.message
            except Exception as error:
                message = f"{self.pending_kind} failed: {error}"
                self.finish_request(False, message)
                return self.last_result.message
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
            for future in tuple(self.planning_futures):
                self.cancel_piece_plan(future)
            for future in tuple(self.dice_planning_futures):
                self.cancel_dice_plan(future)
            for future in tuple(self.piece_selection_futures):
                self.cancel_piece_selection(future)
            if self.future_getTiltRangeTables is not None:
                self.client_getTiltRangeTables.remove_pending_request(self.future_getTiltRangeTables)
                self.future_getTiltRangeTables.cancel()
            if self.pending is not None:
                self.cancel_pending()
            self.executor.shutdown()
            self.node.destroy_node()
            self.context.try_shutdown()
