"""Send world positions in metres and convert tilt and arm offsets to ROS radians."""

import time
import types
import uuid

import numpy

import helpers
from helpers import has_value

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
        self.pending_operation_future = None
        self.client_rollDice = None
        self.client_rollDicePlan = None
        self.pending_client = None
        self.pending_kind = "Request"
        self.pending_description = ""
        self.operation_result_counter = 0
        self.last_operation_result = None
        self.planning_futures = []
        self.dice_planning_futures = []
        self.discard_futures = []
        self.discarded_planning_futures = set()
        self.owned_plan_ids = set()
        self.pending_plan_ids = {}
        self.discard_error = None
        self.last_move_position = None
        self.joint_offsets = None
        self.tilt_ranges = None
        self.zero_tilt_distances = {}
        self.tilt_range_tables_future = None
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
        else:  # ROS imports succeeded; create the transport and service clients.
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
            self.client_discardPlans = self.node.create_client(
                ludo_player.srv.DiscardPlans, "/discard_plans")
            self.client_rollDicePlan = self.node.create_client(ludo_player.srv.RollDicePlan, "/roll_dice_plan")
            self.client_getTiltRangeTables = self.node.create_client(ludo_player.srv.GetTiltRangeTables, "/get_tilt_range_tables")


    def receive_motor_currents(self, message):
        currents = {}
        for name, interfaces in zip(message.joint_names, message.interface_values):
            joint = MOTOR_CURRENT_INTERFACES.get(name)
            if has_value(joint):
                for interface, value in zip(interfaces.interface_names, interfaces.values):
                    if interface == "Present Current" and numpy.isfinite(value):
                        currents[joint] = float(value) * MOTOR_CURRENT_MA_PER_COUNT
                        break
        self.motor_currents = currents
        self.motor_current_received_at = time.monotonic()

    def motor_current_values(self):
        """Return signed milliamps; missing or stale feedback remains unavailable."""
        fresh = helpers.is_timestamp_recent(self.motor_current_received_at, MOTOR_CURRENT_TIMEOUT_SECONDS)
        return {joint: self.motor_currents.get(joint) if fresh else None
                for joint, _label in MOTOR_CURRENT_LABELS}

    def finish_request(self, success, message, completed_moves=0):
        """Publish a terminal request result for controllers without interpreting status text."""
        self.operation_result_counter += 1
        if self.pending_description:
            message = f"{self.pending_description}: {message}"
        self.last_operation_result = types.SimpleNamespace(success=success, message=message, completed_moves=completed_moves)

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
            self.pending_operation_future = client.call_async(request)
            if client in (self.client_movePiecePlan, self.client_rollDicePlan):
                self.pending_operation_future = self.track_plan_future(self.pending_operation_future, request.plan_id)
        except Exception as error:
            message = f"{kind} failed: {error}"
            self.finish_request(False, message)
            return message
        else:  # Submission succeeded; start tracking its timeout.
            self.pending_client = client
            timeout = 30.0 if gripper_move else (120.0 if direct_move else 180.0)
            self.deadline = time.monotonic() + timeout
            return None

    def request_tilt_ranges(self, heights):
        """Request tilt tables, queuing the heights until ROS discovers the service."""
        if has_value(self.node):
            if helpers.has_no_value(self.tilt_range_tables_future) and helpers.has_no_value(self.tilt_request_heights):
                self.tilt_ranges = None
                self.zero_tilt_distances = {}
                if self.client_getTiltRangeTables.service_is_ready():
                    import ludo_player.srv

                    request = ludo_player.srv.GetTiltRangeTables.Request()
                    request.pickup_height, request.lifted_height = heights
                    print(f"sending service /get_tilt_range_tables: pickup_height={request.pickup_height}, "
                          f"lifted_height={request.lifted_height} (world m)", flush=True)
                    try:
                        self.tilt_range_tables_future = self.client_getTiltRangeTables.call_async(request)
                    except Exception as error:
                        self.tilt_error = f"unavailable: {error}"
                        message = "Tilt range request failed: " + str(error)
                    else:  # The request was accepted; wait for its response.
                        self.tilt_deadline = time.monotonic() + 120.0
                        self.tilt_error = "calculating…"
                        message = None
                else:  # Queue the heights until the tilt-table service is ready.
                    self.tilt_request_heights = tuple(heights)
                    self.tilt_error = "Waiting for tilt range service /get_tilt_range_tables… Retrying automatically."
                    message = self.tilt_error
            else:  # A tilt-table request is already active or queued.
                message = "Tilt range calculation already in progress."
        else:  # ROS is unavailable; report the connection error.
            message = self.error
        return message

    def refresh_tilt_ranges(self):
        """Send a queued request after discovery, then collect its result or timeout."""
        message = None
        if has_value(self.tilt_request_heights):
            if self.client_getTiltRangeTables.service_is_ready():
                heights, self.tilt_request_heights = self.tilt_request_heights, None
                message = self.request_tilt_ranges(heights) or "Calculating tilt ranges…"
        elif has_value(self.tilt_range_tables_future):
            if self.tilt_range_tables_future.done():
                future, self.tilt_range_tables_future = self.tilt_range_tables_future, None
                try:
                    response = future.result()
                    if not response.success:
                        raise RuntimeError(response.message)
                    self.tilt_ranges = response
                    for row in response.ranges:
                        if any(low_tilt_radians <= 0 <= high_tilt_radians
                               for low_tilt_radians, high_tilt_radians
                               in zip(row.min_tilts_radians, row.max_tilts_radians)):
                            self.zero_tilt_distances[row.height] = max(
                                self.zero_tilt_distances.get(row.height, 0.0), row.distance)
                    message = "Tilt ranges ready."
                except Exception as error:
                    self.tilt_error = f"unavailable: {error}"
                    message = "Tilt range calculation failed: " + str(error)
            elif helpers.has_timed_out(self.tilt_deadline):
                self.client_getTiltRangeTables.remove_pending_request(self.tilt_range_tables_future)
                self.tilt_range_tables_future.cancel()
                self.tilt_range_tables_future = None
                self.tilt_error = "calculation timed out"
                message = "Tilt range calculation timed out."
        return message

    def robot_distance(self, position):
        distance = None
        if has_value(position) and has_value(self.tilt_ranges):
            shoulder = self.tilt_ranges.shoulder
            distance = float(numpy.hypot(position[0] - shoulder.x, position[1] - shoulder.y))
        return distance

    def tilt_range_row(self, position, height):
        if helpers.has_no_value(position):
            raise ValueError("position unavailable")
        if helpers.has_no_value(self.tilt_ranges):
            raise ValueError(self.tilt_error if has_value(self.node) else self.error)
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
            tilt_degrees = 0.0
        elif row.min_tilts_radians:
            candidate_tilts_radians = []
            for low_tilt_radians, high_tilt_radians in zip(row.min_tilts_radians, row.max_tilts_radians):
                margin_radians = min(numpy.deg2rad(TILT_MARGIN_DEGREES), (high_tilt_radians - low_tilt_radians) / 2)
                candidate_tilts_radians.append(
                    numpy.clip(0.0, low_tilt_radians + margin_radians, high_tilt_radians - margin_radians))
            tilt_degrees = float(numpy.rad2deg(min(candidate_tilts_radians, key=abs)))
        else:  # No reachable tilt interval exists for this position.
            raise ValueError("position is unreachable")
        return tilt_degrees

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
            message = str(error)
        else:  # A table row is available; describe its reachable tilt intervals.
            if row.min_tilts_radians:
                message = " or ".join(
                    f"{numpy.rad2deg(low_tilt_radians):.1f}° to {numpy.rad2deg(high_tilt_radians):.1f}°"
                    for low_tilt_radians, high_tilt_radians in zip(row.min_tilts_radians, row.max_tilts_radians))
            else:  # The table row has no reachable tilt intervals.
                message = "unreachable"
        return message

    def request_error(self, client):
        if helpers.has_no_value(self.pending_operation_future):
            if client.service_is_ready():
                message = None
            else:  # The requested service is unavailable.
                message = "Scene unavailable. Start the ludo_player simulation.launch.py or real_robot.launch.py launch."
        else:  # Another operation is still pending.
            message = "Waiting for the previous scene request."
        return message

    def build_piece_move(self, pickup_position, lifted_position, *, pickup_tilt_degrees, lifted_tilt_degrees,
             joint_offsets, pieces, grasp_height,
             move_to_pickup_only=False,
             destination_position=None, lifted_destination_position=None,
             destination_tilt_degrees=None, lifted_destination_tilt_degrees=None, destination_joint_offsets=None,
             description=""):
        """Build one ROS PieceMove: world positions in metres, angles in radians."""
        import ludo_player.msg

        # UI arguments use world metres and degree angles/offsets.
        pickup = numpy.asarray(pickup_position, dtype=numpy.float64)
        lifted = numpy.asarray(lifted_position, dtype=numpy.float64)
        if any(not helpers.is_finite_vector(position, 3) for position in (pickup, lifted)):
            raise ValueError("Pickup and lifted positions must contain three finite world coordinates.")
        if not numpy.isfinite([pickup_tilt_degrees, lifted_tilt_degrees]).all():
            raise ValueError("Supply finite pickup and lifted tilt angles in degrees.")
        offsets = numpy.asarray(joint_offsets, dtype=float)
        if not helpers.is_finite_vector(offsets, 4):
            raise ValueError("Supply four finite joint offsets in degrees (joint1 through joint4).")
        move_message = ludo_player.msg.PieceMove()
        if not move_to_pickup_only and not pieces:
            raise ValueError("Pickup requires a camera snapshot with the selected piece first.")
        if pieces:
            if helpers.has_no_value(grasp_height) or not numpy.isfinite(grasp_height) or grasp_height <= 0:
                raise ValueError("Grasp height must be a positive finite distance in metres.")
            for piece, piece_offsets, piece_tilt_degrees in pieces:
                position = numpy.asarray(piece.board_position, dtype=float)
                piece_offsets = numpy.asarray(piece_offsets, dtype=float)
                if not helpers.is_finite_vector(position, 3):
                    raise ValueError("Every piece needs three finite measured world coordinates.")
                if (not helpers.is_finite_vector(piece_offsets, 4)
                        or not numpy.isfinite(piece_tilt_degrees)):
                    raise ValueError("Every piece needs four finite joint offsets and a finite tilt in degrees.")
                piece_message = ludo_player.msg.DetectedPiece()
                piece_message.color = piece.color
                piece_message.base.header.frame_id = "world"
                piece_message.base.point.x, piece_message.base.point.y, piece_message.base.point.z = map(float, position)
                # Convert calibration angles to ROS radians exactly once.
                piece_message.joint_offsets = numpy.deg2rad(piece_offsets).tolist()
                piece_message.gripper_tilt_radians = float(numpy.deg2rad(piece_tilt_degrees))
                piece_message.grasp_height = float(grasp_height)
                move_message.pieces.append(piece_message)
        # Positions stay in metres; outgoing angle fields are converted to radians.
        move_message.move_to_pickup_only = move_to_pickup_only
        move_message.pickup_tilt_radians = float(numpy.deg2rad(pickup_tilt_degrees))
        move_message.lifted_tilt_radians = float(numpy.deg2rad(lifted_tilt_degrees))
        move_message.joint_offsets = numpy.deg2rad(offsets).tolist()
        move_message.pickup_position.x, move_message.pickup_position.y, move_message.pickup_position.z = map(float, pickup)
        move_message.lifted_position.x, move_message.lifted_position.y, move_message.lifted_position.z = map(float, lifted)
        if not move_to_pickup_only:
            destination = numpy.asarray(destination_position, dtype=float)
            lifted_destination = numpy.asarray(lifted_destination_position, dtype=float)
            destination_offsets = numpy.asarray(destination_joint_offsets, dtype=float)
            if any(not helpers.is_finite_vector(point, 3) for point in (destination, lifted_destination)):
                raise ValueError("Destination and lifted destination must contain three finite world coordinates.")
            if (helpers.has_no_value(destination_tilt_degrees) or helpers.has_no_value(lifted_destination_tilt_degrees)
                    or not numpy.isfinite([destination_tilt_degrees, lifted_destination_tilt_degrees]).all()):
                raise ValueError("Supply finite destination tilt angles in degrees.")
            if not helpers.is_finite_vector(destination_offsets, 4):
                raise ValueError("Supply four finite destination joint offsets in degrees.")
            move_message.destination_position.x, move_message.destination_position.y, move_message.destination_position.z = map(float, destination)
            move_message.lifted_destination_position.x, move_message.lifted_destination_position.y, move_message.lifted_destination_position.z = map(float, lifted_destination)
            move_message.destination_tilt_radians = float(numpy.deg2rad(destination_tilt_degrees))
            move_message.lifted_destination_tilt_radians = float(numpy.deg2rad(lifted_destination_tilt_degrees))
            move_message.destination_joint_offsets = numpy.deg2rad(destination_offsets).tolist()
        return move_message

    def plan(self, pickup_position, lifted_position, **move_arguments):
        """Manual control: build one move, plan it, then execute on success."""
        description = move_arguments.get("description", "")
        if has_value(self.node):
            error = self.request_error(self.client_movePiecePlan)
            if not error:
                try:
                    move_message = self.build_piece_move(pickup_position, lifted_position, **move_arguments)
                except ValueError as error:
                    message = f"{description}: {error}" if description else str(error)
                else:  # The move is valid; submit its planning request.
                    import ludo_player.srv

                    plan_request = ludo_player.srv.MovePiecePlan.Request()
                    plan_request.plan_id = uuid.uuid4().hex
                    plan_request.start_from_home = False  # Manual calibration starts at the live robot position.
                    plan_request.moves = [move_message]
                    if move_message.move_to_pickup_only:
                        self.pending_target = numpy.asarray(pickup_position, dtype=float).copy()
                        self.pending_joint_offsets = numpy.asarray(move_arguments["joint_offsets"], dtype=float).copy()
                    print(f"sending service /move_piece_plan: pickup={pickup_position}, "
                          f"destination={move_arguments.get('destination_position')}, "
                          f"pieces={len(move_message.pieces)}", flush=True)
                    error = self.submit_move(
                        plan_request, "Move robot" if move_message.move_to_pickup_only else "Move piece",
                        client=self.client_movePiecePlan, description=description)
                    message = (self.last_operation_result.message if error else
                               (description + ": planning…" if description else "Planning complete robot movement…"))
            else:  # The planning request cannot be submitted yet.
                message = f"{description}: {error}" if description else error
        else:  # ROS is unavailable; report the connection error.
            message = f"{description}: {self.error}" if description else self.error
        return message

    def submit_piece_plan(self, move_messages):
        """Send one or two already-built PieceMove messages; return the planning future."""
        if helpers.has_no_value(self.node):
            raise RuntimeError(self.error)
        if not self.client_movePiecePlan.service_is_ready():
            raise RuntimeError("The piece planning service is unavailable.")
        if not 1 <= len(move_messages) <= 2:
            raise ValueError("A piece plan must contain one or two moves.")
        if len(move_messages) > 1 and any(move_message.move_to_pickup_only for move_message in move_messages):
            raise ValueError("A pickup-only calibration move must be requested on its own.")
        import ludo_player.srv

        plan_request = ludo_player.srv.MovePiecePlan.Request()
        plan_request.plan_id = uuid.uuid4().hex
        plan_request.start_from_home = True
        # Messages already contain ROS units. Submit them without rebuilding or converting.
        plan_request.moves = move_messages
        plan_future = self.client_movePiecePlan.call_async(plan_request)
        plan_future = self.track_plan_future(plan_future, plan_request.plan_id)
        self.planning_futures.append(plan_future)
        return plan_future

    def track_plan_future(self, raw_plan_future, plan_id):
        """Keep the caller's plan ID available while its service request is pending."""
        import rclpy.task

        plan_future = rclpy.task.Future(executor=self.executor)
        self.pending_plan_ids[plan_future] = plan_id
        self.owned_plan_ids.add(plan_id)

        def planned(completed_plan_future):
            self.pending_plan_ids.pop(plan_future, None)
            if not completed_plan_future.cancelled():
                try:
                    plan_response = completed_plan_future.result()
                    if helpers.has_no_value(plan_response) or not plan_response.success:
                        self.owned_plan_ids.discard(plan_id)
                except Exception as error:
                    self.owned_plan_ids.discard(plan_id)
                    plan_future.set_exception(error)
                else:  # The future returned a response, which may report planning failure.
                    plan_future.set_result(plan_response)
            else:  # The planning future was cancelled; discard its ownership.
                self.owned_plan_ids.discard(plan_id)
                plan_future.cancel()

        raw_plan_future.add_done_callback(planned)
        return plan_future

    def discard_plans(self, *, plan_ids=()):
        """Discard ready or pending plans chosen by the game."""
        plans = set(filter(None, plan_ids)) & self.owned_plan_ids
        if plans:
            if helpers.has_no_value(self.node) or not self.client_discardPlans.service_is_ready():
                raise RuntimeError("The plan-discard service is unavailable.")
            import ludo_player.srv

            request = ludo_player.srv.DiscardPlans.Request()
            request.plan_ids = sorted(plans)
            future = self.client_discardPlans.call_async(request)
            self.owned_plan_ids.difference_update(plans)

            def discarded(completed):
                try:
                    response = completed.result()
                    if helpers.has_no_value(response) or not response.success:
                        raise RuntimeError(response.message if has_value(response) else "No plan-discard response.")
                except Exception as error:
                    self.owned_plan_ids.update(plans)
                    self.discard_error = f"Discarding plans failed: {error}"

            future.add_done_callback(discarded)
            self.discard_futures.append(future)

    def discard_plan(self, plan_future):
        if plan_future not in self.discarded_planning_futures:
            plan_id = self.pending_plan_ids.get(plan_future)
            if helpers.has_no_value(plan_id) and plan_future.done() and not plan_future.cancelled():
                try:
                    plan_response = plan_future.result()
                    if has_value(plan_response) and plan_response.success:
                        plan_id = plan_response.plan_id
                except Exception:
                    pass
            self.discard_plans(plan_ids=(plan_id,))
            if not plan_future.done():
                self.discarded_planning_futures.add(plan_future)
                plan_future.add_done_callback(self.discarded_planning_futures.discard)

    def cancel_piece_plan(self, plan_future):
        self.discard_plan(plan_future)
        self.planning_futures = [pending for pending in self.planning_futures if pending is not plan_future]

    def build_dice_plan_request(self, pickup_position, *, joint_offsets, move_to_pickup_only=False, start_from_home=False):
        import ludo_player.srv

        position = numpy.asarray(pickup_position, dtype=float)
        offsets = numpy.asarray(joint_offsets, dtype=float)
        if not helpers.is_finite_vector(position, 3):
            raise ValueError("Dice pickup must contain three finite world coordinates.")
        if not helpers.is_finite_vector(offsets, 4):
            raise ValueError("Supply four finite dice joint offsets in degrees.")
        plan_request = ludo_player.srv.RollDicePlan.Request()
        plan_request.plan_id = uuid.uuid4().hex
        plan_request.start_from_home = start_from_home
        plan_request.move_to_pickup_only = move_to_pickup_only
        plan_request.pickup_position.x, plan_request.pickup_position.y, plan_request.pickup_position.z = map(float, position)
        # Keep world positions in metres and convert degree offsets to ROS radians.
        plan_request.joint_offsets = numpy.deg2rad(offsets).tolist()
        return plan_request

    def submit_dice_plan(self, pickup_position, *, joint_offsets):
        """Plan a dice motion from home without executing it."""
        if helpers.has_no_value(self.node):
            raise RuntimeError(self.error)
        if not self.client_rollDicePlan.service_is_ready():
            raise RuntimeError("The dice planning service is unavailable.")
        plan_request = self.build_dice_plan_request(pickup_position, joint_offsets=joint_offsets,
                                                    start_from_home=True)
        print(f"sending service /roll_dice_plan: plan_id={plan_request.plan_id}, "
              f"pickup={list(pickup_position)} (world m)", flush=True)
        plan_future = self.client_rollDicePlan.call_async(plan_request)
        plan_future = self.track_plan_future(plan_future, plan_request.plan_id)
        self.dice_planning_futures.append(plan_future)
        return plan_future

    def cancel_dice_plan(self, plan_future):
        self.discard_plan(plan_future)
        self.dice_planning_futures = [pending for pending in self.dice_planning_futures if pending is not plan_future]

    def roll_dice(self, pickup_position, *, joint_offsets, move_to_pickup_only):
        """Manual calibration convenience: plan this motion, then execute it."""
        if has_value(self.node):
            error = self.request_error(self.client_rollDicePlan)
            if not error:
                try:
                    plan_request = self.build_dice_plan_request(
                        pickup_position, joint_offsets=joint_offsets, move_to_pickup_only=move_to_pickup_only)
                except ValueError as error:
                    message = str(error)
                else:  # The request is valid; submit it for planning.
                    if move_to_pickup_only:
                        self.pending_target = numpy.asarray(pickup_position, dtype=float).copy()
                        self.pending_joint_offsets = numpy.asarray(joint_offsets, dtype=float).copy()
                    error = self.submit_move(plan_request, "Move robot" if move_to_pickup_only else "Roll dice",
                                             client=self.client_rollDicePlan)
                    message = error or "Planning dice movement…"
            else:  # The dice planning request cannot be submitted yet.
                message = error
        else:  # ROS is unavailable; report the connection error.
            message = self.error
        return message

    def execute_dice_plan(self, plan_id, *, kind="Roll dice", description=""):
        """Execute a cached dice task without making another planning request."""
        if has_value(self.node):
            if not plan_id:
                raise RuntimeError("Planning succeeded without a plan ID.")
            import ludo_player.srv

            if helpers.has_no_value(self.client_rollDice):
                self.client_rollDice = self.node.create_client(ludo_player.srv.RollDice, "/roll_dice")
            error = self.request_error(self.client_rollDice)
            if not error:
                request = ludo_player.srv.RollDice.Request()
                request.plan_id = plan_id
                print(f"sending service /roll_dice: plan_id={plan_id}", flush=True)
                error = self.submit_move(request, kind, client=self.client_rollDice, description=description)
                if helpers.has_no_value(error):
                    self.owned_plan_ids.discard(plan_id)
                message = error or "Executing prepared dice movement…"
            else:  # Execution cannot start; publish the failed operation result.
                self.finish_request(False, error)
                message = self.last_operation_result.message
        else:  # ROS is unavailable; report the connection error.
            message = self.error
        return message

    def adjust(self, target, *, gripper_tilt_degrees, joint_offsets):
        if has_value(self.node):
            error = self.request_error(self.client_moveArmSimple)
            if not error:
                import ludo_player.srv

                position = numpy.asarray(target, dtype=numpy.float64)
                if helpers.is_finite_vector(position, 3):
                    if numpy.isfinite(gripper_tilt_degrees):
                        offsets = numpy.asarray(joint_offsets, dtype=float)
                        if helpers.is_finite_vector(offsets, 4):
                            request = ludo_player.srv.MoveArmSimple.Request()
                            request.gripper_tilt_radians = float(numpy.deg2rad(gripper_tilt_degrees))
                            request.joint_offsets = numpy.deg2rad(offsets).tolist()
                            self.pending_joint_offsets = offsets.copy()
                            request.target.x, request.target.y, request.target.z = map(float, position)
                            self.joint_offsets = None
                            print(f"sending service /move_arm_simple: target={position.tolist()} (world m), "
                                  f"gripper_tilt_degrees={gripper_tilt_degrees}, "
                                  f"joint_offsets_deg={offsets.tolist()}", flush=True)
                            error = self.submit_move(request, "Offset", client=self.client_moveArmSimple)
                            message = error or "Adjusting joint offsets…"
                        else:  # Four finite joint offsets are required.
                            message = "Supply four finite joint offsets in degrees (joint1 through joint4)."
                    else:  # The requested tilt angle is not finite.
                        message = "Supply a finite tilt angle in degrees."
                else:  # The grasp target has invalid coordinates.
                    message = "Grasp target must contain three finite coordinates."
            else:  # The adjustment request cannot be submitted yet.
                message = error
        else:  # ROS is unavailable; report the connection error.
            message = self.error
        return message

    def move_arm_home(self):
        if has_value(self.node):
            error = self.request_error(self.client_moveArmHome)
            if not error:
                import ludo_player.srv

                request = ludo_player.srv.MoveArmHome.Request()
                print("sending service /move_arm_home", flush=True)
                error = self.submit_move(request, "Home", client=self.client_moveArmHome)
                message = error or "Moving robot to its initial position…"
            else:  # The homing request cannot be submitted yet.
                message = error
        else:  # ROS is unavailable; report the connection error.
            message = self.error
        return message

    def gripper(self, pose_name):
        if has_value(self.node):
            error = self.request_error(self.client_moveGripper)
            if not error:
                import ludo_player.srv

                request = ludo_player.srv.MoveGripper.Request()
                request.pose = pose_name
                print(f"sending service /move_gripper: pose={pose_name}", flush=True)
                error = self.submit_move(request, "Gripper", client=self.client_moveGripper)
                message = error or f"Moving gripper to {pose_name}…"
            else:  # The gripper request cannot be submitted yet.
                message = error
        else:  # ROS is unavailable; report the connection error.
            message = self.error
        return message

    def cancel_pending(self, message="Request cancelled locally; robot outcome unknown."):
        if self.pending_client in (self.client_movePiecePlan, self.client_rollDicePlan):
            self.discard_plan(self.pending_operation_future)
        else:  # Direct execution has no cached plan to discard; detach its service future.
            self.pending_operation_future.cancel()
            self.pending_client.remove_pending_request(self.pending_operation_future)
        self.pending_operation_future = None
        self.finish_request(None, message)

    def plan_finished(self, plan_response):
        execute = (self.execute_piece_plan if self.pending_client == self.client_movePiecePlan
                   else self.execute_dice_plan)
        return execute(plan_response.plan_id, kind=self.pending_kind, description=self.pending_description)

    def execute_piece_plan(self, plan_id, *, kind="Move piece", description=""):
        """Execute a cached task without making another planning request."""
        if has_value(self.node):
            if not plan_id:
                raise RuntimeError("Planning succeeded without a plan ID.")
            if helpers.has_no_value(self.pending_operation_future):
                self.pending_description = description
            error = self.request_error(self.client_movePieceExecute)
            if not error:
                import ludo_player.srv

                request = ludo_player.srv.MovePieceExecute.Request()
                request.plan_id = plan_id
                print(f"sending service /move_piece_execute: plan_id={plan_id}", flush=True)
                error = self.submit_move(request, kind, client=self.client_movePieceExecute, description=description)
                if helpers.has_no_value(error):
                    self.owned_plan_ids.discard(plan_id)
                message = (self.last_operation_result.message if error else
                           (description + ": executing…" if description else "Executing prepared robot movement…"))
            else:  # Execution cannot start; publish the failed operation result.
                self.finish_request(False, error)
                message = self.last_operation_result.message
        else:  # ROS is unavailable; report the connection error.
            message = self.error
        return message

    def process_ros_events(self):
        message = None
        if has_value(self.node):
            self.executor.spin_once(timeout_sec=0.0)
            self.planning_futures = [future for future in self.planning_futures if not future.done()]
            self.dice_planning_futures = [future for future in self.dice_planning_futures if not future.done()]
            self.discard_futures = [future for future in self.discard_futures if not future.done()]
            tilt_message = self.refresh_tilt_ranges()
            if has_value(self.pending_operation_future):
                if self.pending_operation_future.done():
                    message = self.process_completed_operation()
                elif helpers.has_timed_out(self.deadline):
                    if self.pending_client == self.client_rollDice:
                        self.deadline = time.monotonic() + 180.0
                        message = "Still waiting for the dice-roll result; another roll is blocked until it finishes."
                    else:  # Another operation timed out; cancel local tracking and report the uncertainty.
                        message = "Scene request timed out. Check the robot; a requested move may still be running."
                        self.cancel_pending(message)
            else:  # No operation is pending; report background status.
                message, self.discard_error = self.discard_error, None
                message = message or tilt_message
        return message

    def process_completed_operation(self):
        """Collect a finished service future, continuing plan-and-execute operations when needed."""
        service_future, self.pending_operation_future = self.pending_operation_future, None
        try:
            service_response = service_future.result()
            if service_response.success and self.pending_client in (self.client_movePiecePlan, self.client_rollDicePlan):
                message = self.plan_finished(service_response)
            else:  # Execution finished, or planning failed; publish the terminal operation result.
                if service_response.success and self.pending_kind == "Move robot":
                    self.last_move_position = self.pending_target.copy()
                    self.joint_offsets = self.pending_joint_offsets.copy()
                elif service_response.success and self.pending_kind == "Offset":
                    self.joint_offsets = self.pending_joint_offsets.copy()
                elif service_response.success and self.pending_kind == "Home":
                    self.last_move_position = self.joint_offsets = None
                message = (service_response.message if service_response.success else
                           self.pending_kind + " failed: " + service_response.message)
                self.finish_request(service_response.success, message, getattr(service_response, "completed_moves", 0))
                message = self.last_operation_result.message
        except Exception as error:
            message = f"{self.pending_kind} failed: {error}"
            self.finish_request(False, message)
            message = self.last_operation_result.message
        return message

    def close(self):
        if has_value(self.node):
            for future in tuple(self.planning_futures):
                self.cancel_piece_plan(future)
            for future in tuple(self.dice_planning_futures):
                self.cancel_dice_plan(future)
            if has_value(self.pending_operation_future):
                self.cancel_pending()
            try:
                self.discard_plans(plan_ids=self.owned_plan_ids)
                # Give plan cancellation and pending responses a short chance
                # to finish before tearing down the ROS transport.
                until = time.monotonic() + 12.0
                while not helpers.has_timed_out(until) and (self.discard_futures or self.discarded_planning_futures):
                    self.executor.spin_once(timeout_sec=0.05)
                    self.discard_futures = [future for future in self.discard_futures if not future.done()]
                    self.planning_futures = [future for future in self.planning_futures if not future.done()]
                    self.dice_planning_futures = [future for future in self.dice_planning_futures if not future.done()]
            except RuntimeError as error:
                self.discard_error = str(error)
            if has_value(self.tilt_range_tables_future):
                self.client_getTiltRangeTables.remove_pending_request(self.tilt_range_tables_future)
                self.tilt_range_tables_future.cancel()
            self.executor.shutdown()
            self.node.destroy_node()
            self.context.try_shutdown()
