"""Request robot motion over ROS, track results and safety, and receive motor feedback."""

import copy
import datetime
import time
import types
import uuid

import numpy

import helpers
import robot.joint_calibration
from helpers import has_no_value
from helpers import has_value

TILT_MARGIN_DEGREES = 0.1
# Match the startup table cutoff in src/ludo_player/src/robot_services.cpp.
TILT_SELF_COLLISION_CHECK_MAX_DISTANCE = 0.075
GRIPPER_POSE_NAMES = ("open_piece", "open_dice", "close_piece", "close_dice", "release_piece")
MOTOR_LABELS = (("joint1", "Joint 1"), ("joint2", "Joint 2"),
                ("joint3", "Joint 3"), ("joint4", "Joint 4"),
                ("gripper_left_joint", "Gripper"))
JOINT_NAME_BY_MOTOR_NAME = {f"dxl{index}": joint
                            for index, (joint, _label) in enumerate(MOTOR_LABELS, 1)}
# The installed XM430-W350 driver exports Present Current as signed raw counts.
# https://emanual.robotis.com/docs/en/dxl/x/xm430-w350/#present-current126
MOTOR_CURRENT_MA_PER_COUNT = 2.69
MOTOR_CURRENT_MAX_AGE_SECONDS = 1.0
MOTOR_TEMPERATURE_MAX_AGE_SECONDS = 1.0


class NoCommonTiltError(ValueError):
    """The requested positions have no shared reachable gripper tilt."""


class RobotClient:
    def __init__(self, *, connect_to_ros=True):
        self.node = None
        self.context = None
        self.pending_operation_future = None
        self.dice_execute_client = None
        self.dice_plan_client = None
        self.pending_operation_client = None
        self.pending_operation_type = "Request"
        self.pending_operation_description = ""
        self.operation_result_counter = 0
        self.last_operation_result = None
        self.piece_plan_futures = []
        self.dice_plan_futures = []
        self.plan_discard_futures = []
        self.discard_requested_plan_futures = set()
        self.client_owned_plan_ids = set()
        self.plan_id_by_pending_future = {}
        self.plan_discard_error = None
        self.last_successful_calibration_target = None
        self.confirmed_joint_offsets_degrees = None
        self.reload_joint_calibration = False
        self.joint_calibration_settings = robot.joint_calibration.JointCalibrationSettings()
        self.joint_calibration_path_confirmed = not connect_to_ros
        self.joint_calibration_path_future = None
        self.joint_calibration_path_error = None
        self.calibration_group = ""
        self.calibration_field_index = -1
        self.calibration_sample_id = ""
        self.tilt_range_tables = None
        self.zero_tilt_radius_by_height = {}
        self.tilt_range_tables_future = None
        self.queued_tilt_table_heights = None
        self.tilt_table_status_message = "not requested"
        self.ros_initialization_error = ""
        self.motor_currents_ma = {}
        self.motor_current_received_timestamp = None
        self.motor_temperatures_celsius = {}
        self.motor_temperature_received_timestamps = {}
        self.motion_safety_status_received = False
        self.motion_safety_generation = None
        self.motion_stop_reason = ""
        self.motion_torque_off_latched = False
        self.motion_stop_requested_locally = False
        self.motion_stop_counter = 0
        self.pending_operation_motion_stop_counter = 0
        self.motion_safety_request_future = None
        self.motion_safety_request_type = ""
        self.motion_safety_message = None
        if connect_to_ros:
            self.initialize_ros()
        else:  # Recorded calibration uses the shared controls without creating a robot connection.
            self.ros_initialization_error = "Recorded camera playback: robot commands are unavailable."

    def initialize_ros(self):
        """Create the ROS transport and service clients for live operation."""
        try:
            import rclpy.context
            import rclpy.executors
            import rclpy.node
            import rclpy.qos
            import rcl_interfaces.srv
            import control_msgs.msg
            import ludo_player.srv
            import std_msgs.msg
            import std_srvs.srv
        except ImportError:
            self.ros_initialization_error = "ROS scene unavailable. Source ludo_ws/install/setup.bash before starting the game."
        else:  # ROS imports succeeded; create the transport and service clients.
            self.context = rclpy.context.Context()
            rclpy.init(args=[], context=self.context)
            self.node = rclpy.node.Node("ludo_camera", context=self.context)
            self.executor = rclpy.executors.SingleThreadedExecutor(context=self.context)
            self.executor.add_node(self.node)
            self.motor_feedback_subscription = self.node.create_subscription(
                control_msgs.msg.DynamicJointState, "/dynamic_joint_states", self.receive_motor_feedback,
                rclpy.qos.QoSProfile(depth=1, reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT))
            self.motion_safety_subscription = self.node.create_subscription(
                std_msgs.msg.String, "/motion_safety/status", self.receive_motion_safety_status,
                rclpy.qos.QoSProfile(depth=1, reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
                                    durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL))
            self.motion_safety_generation_subscription = self.node.create_subscription(
                std_msgs.msg.UInt64, "/motion_safety/generation", self.receive_motion_safety_generation,
                rclpy.qos.QoSProfile(depth=1, reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
                                    durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL))
            self.motion_stop_client = self.node.create_client(std_srvs.srv.Trigger, "/motion_safety/stop")
            self.motion_reset_client = self.node.create_client(std_srvs.srv.Trigger, "/motion_safety/reset")
            self.joint_calibration_path_client = self.node.create_client(
                rcl_interfaces.srv.GetParameters, "/ludo_player/get_parameters")
            self.move_arm_simple_client = self.node.create_client(ludo_player.srv.MoveArmSimple, "/move_arm_simple")
            self.move_gripper_client = self.node.create_client(ludo_player.srv.MoveGripper, "/move_gripper")
            self.move_arm_home_client = self.node.create_client(ludo_player.srv.MoveArmHome, "/move_arm_home")
            self.piece_plan_client = self.node.create_client(ludo_player.srv.MovePiecePlan, "/move_piece_plan")
            self.piece_execute_client = self.node.create_client(ludo_player.srv.MovePieceExecute, "/move_piece_execute")
            self.discard_plans_client = self.node.create_client(
                ludo_player.srv.DiscardPlans, "/discard_plans")
            self.dice_plan_client = self.node.create_client(ludo_player.srv.RollDicePlan, "/roll_dice_plan")
            self.tilt_range_tables_client = self.node.create_client(
                ludo_player.srv.GetTiltRangeTables, "/get_tilt_range_tables")

    def receive_motion_safety_generation(self, message):
        """Invalidate old requests when the robot advances its safety generation."""
        if has_value(self.motion_safety_generation) and message.data != self.motion_safety_generation:
            self.motion_stop_counter += 1
            self.last_successful_calibration_target = self.confirmed_joint_offsets_degrees = None
        self.motion_safety_generation = message.data

    def receive_motion_safety_status(self, message):
        """Keep the robot's latched stop state, independently of operation results."""
        stop_reason = message.data
        reset_request_pending = (has_value(self.motion_safety_request_future)
                                 and self.motion_safety_request_type == "reset")
        if stop_reason or not self.motion_stop_requested_locally or reset_request_pending:
            previous_stop_reason = self.motion_stop_reason
            self.motion_safety_status_received = True
            self.motion_stop_requested_locally = False
            self.motion_torque_off_latched = stop_reason.startswith("Torque-off stop: ")
            if stop_reason != previous_stop_reason:
                self.motion_stop_reason = stop_reason
                if stop_reason:
                    self.motion_stop_counter += 1
                    self.last_successful_calibration_target = self.confirmed_joint_offsets_degrees = None
                    self.motion_safety_message = self.motion_safety_block_reason()
                else:  # Reset permits new requests without resuming any previous operation.
                    self.motion_safety_message = "Motion stop reset. Choose Initialize or a new manual movement to continue."

    def motion_safety_block_reason(self):
        if self.motion_torque_off_latched:
            message = (f"Motion blocked: {self.motion_stop_reason} "
                       "Manual recovery and robot relaunch are required; Reset stop is unavailable.")
        elif self.motion_stop_reason:
            message = f"Motion blocked: {self.motion_stop_reason} Clear the obstruction, then reset the stop."
        elif self.motion_safety_status_received and has_value(self.motion_safety_generation):
            message = None
        else:  # Motion stays blocked until the robot-side protection publishes its state.
            message = "Waiting for robot motion protection. Start the updated ludo_player launch."
        return message

    def request_motion_stop(self):
        return self.request_motion_safety_change("stop")

    def request_motion_reset(self):
        return self.request_motion_safety_change("reset")

    def request_motion_safety_change(self, request_type):
        """Submit stop/reset independently, so a running motion cannot block it."""
        if self.motion_torque_off_latched:
            message = self.motion_safety_block_reason()
        elif has_value(self.node):
            if has_no_value(self.motion_safety_request_future):
                service_client = self.motion_stop_client if request_type == "stop" else self.motion_reset_client
                if request_type == "stop":
                    self.motion_stop_requested_locally = True
                    self.motion_stop_reason = "Stop requested; waiting for robot confirmation."
                    self.motion_stop_counter += 1
                    self.last_successful_calibration_target = self.confirmed_joint_offsets_degrees = None
                if service_client.service_is_ready():
                    import std_srvs.srv

                    try:
                        self.motion_safety_request_future = service_client.call_async(std_srvs.srv.Trigger.Request())
                    except Exception as error:
                        message = f"Motion {request_type} request failed: {error}. Robot stop is not confirmed."
                    else:  # The separate safety request is pending; normal motion remains blocked.
                        self.motion_safety_request_type = request_type
                        self.motion_safety_request_deadline_timestamp = time.monotonic() + 5.0
                        message = "Requesting motion stop; torque stays enabled." if request_type == "stop" else "Requesting motion stop reset."
                else:  # An unavailable safety service cannot confirm the physical robot state.
                    message = f"Motion {request_type} service unavailable. Robot stop is not confirmed."
            else:  # Keep a single safety change in flight at a time.
                message = "Waiting for the previous motion safety request."
        else:  # ROS is unavailable; a stop cannot be delivered to the robot.
            message = self.ros_initialization_error
        return message

    def process_motion_safety_request(self):
        message, self.motion_safety_message = self.motion_safety_message, None
        if has_value(self.motion_safety_request_future):
            if self.motion_safety_request_future.done():
                request_type = self.motion_safety_request_type
                completed_safety_future, self.motion_safety_request_future = self.motion_safety_request_future, None
                try:
                    response = completed_safety_future.result()
                    if has_no_value(response) or not response.success:
                        raise RuntimeError(response.message if has_value(response) else "No safety response received.")
                except Exception as error:
                    message = f"Motion {request_type} failed: {error}"
                else:  # The robot accepted the safety change; its latched status remains authoritative.
                    if request_type == "reset":
                        self.motion_stop_requested_locally = False
                    message = response.message
            elif helpers.has_timed_out(self.motion_safety_request_deadline_timestamp):
                service_client = self.motion_stop_client if self.motion_safety_request_type == "stop" else self.motion_reset_client
                service_client.remove_pending_request(self.motion_safety_request_future)
                self.motion_safety_request_future.cancel()
                self.motion_safety_request_future = None
                message = "Motion safety request timed out. Robot stop/reset is not confirmed."
        if self.motion_torque_off_latched and message:
            message = self.motion_safety_block_reason()
        return message

    def receive_motor_feedback(self, message):
        """Consume published sensor state without calling the driver's blocking read service."""
        motor_currents_ma = {}
        motor_temperatures_celsius = {}
        for name, interfaces in zip(message.joint_names, message.interface_values):
            joint = JOINT_NAME_BY_MOTOR_NAME.get(name)
            if has_value(joint):
                for interface, value in zip(interfaces.interface_names, interfaces.values):
                    if interface == "Present Current" and numpy.isfinite(value):
                        motor_currents_ma[joint] = float(value) * MOTOR_CURRENT_MA_PER_COUNT
                    elif interface == "Present Temperature" and numpy.isfinite(value):
                        motor_temperatures_celsius[joint] = float(value)
        feedback_received_timestamp = time.monotonic()
        self.motor_currents_ma = motor_currents_ma
        self.motor_current_received_timestamp = feedback_received_timestamp
        self.motor_temperatures_celsius = motor_temperatures_celsius
        self.motor_temperature_received_timestamps = {
            joint: feedback_received_timestamp for joint in motor_temperatures_celsius}

    def motor_current_values(self):
        """Return signed milliamps; missing or stale feedback remains unavailable."""
        fresh = helpers.is_timestamp_recent(self.motor_current_received_timestamp, MOTOR_CURRENT_MAX_AGE_SECONDS)
        return {joint: self.motor_currents_ma.get(joint) if fresh else None
                for joint, _label in MOTOR_LABELS}

    def motor_temperature_values(self):
        """Return Celsius readings; missing or stale feedback remains unavailable."""
        return {joint: self.motor_temperatures_celsius.get(joint)
                if helpers.is_timestamp_recent(self.motor_temperature_received_timestamps.get(joint),
                                               MOTOR_TEMPERATURE_MAX_AGE_SECONDS) else None
                for joint, _label in MOTOR_LABELS}

    def finish_request(self, success, message, completed_move_count=0):
        """Publish a terminal request result for controllers without interpreting status text."""
        self.operation_result_counter += 1
        if self.pending_operation_description:
            message = f"{self.pending_operation_description}: {message}"
        self.last_operation_result = types.SimpleNamespace(
            success=success, message=message, completed_move_count=completed_move_count,
            operation_completed_timestamp=time.monotonic(),
            operation_completed_timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds"))

    def submit_move(self, request, operation_type, *, service_client, operation_description=""):
        motion_block_reason = self.motion_safety_block_reason()
        if motion_block_reason:
            raise RuntimeError(motion_block_reason)
        import ludo_player.srv

        is_direct_arm_request = isinstance(
            request, (ludo_player.srv.MoveArmSimple.Request, ludo_player.srv.MoveArmHome.Request))
        is_gripper_request = isinstance(request, ludo_player.srv.MoveGripper.Request)
        if is_direct_arm_request or is_gripper_request:
            request.motion_safety_generation = self.motion_safety_generation
        request.reload_joint_calibration = self.reload_joint_calibration
        self.pending_operation_type = operation_type
        self.pending_operation_description = operation_description
        self.pending_operation_motion_stop_counter = self.motion_stop_counter
        if not is_direct_arm_request and not is_gripper_request:
            self.last_successful_calibration_target = self.confirmed_joint_offsets_degrees = None
        try:
            self.pending_operation_future = service_client.call_async(request)
            if service_client in (self.piece_plan_client, self.dice_plan_client):
                self.pending_operation_future = self.track_plan_future(self.pending_operation_future, request.plan_id)
        except Exception as error:
            message = f"{operation_type} failed: {error}"
            if service_client in (self.piece_execute_client, self.dice_execute_client):
                self.finish_request(None, message)
            else:  # A planning or other request failed without submitting a prepared execution.
                self.finish_request(False, message)
            return message
        else:  # Submission succeeded; start tracking its timeout.
            self.pending_operation_client = service_client
            operation_timeout_seconds = 30.0 if is_gripper_request else (120.0 if is_direct_arm_request else 180.0)
            self.operation_deadline_timestamp = time.monotonic() + operation_timeout_seconds
            return None

    def request_tilt_ranges(self, table_heights):
        """Request tilt tables, queuing the heights until ROS discovers the service."""
        if has_value(self.node):
            if has_no_value(self.tilt_range_tables_future) and has_no_value(self.queued_tilt_table_heights):
                self.tilt_range_tables = None
                self.zero_tilt_radius_by_height = {}
                if self.tilt_range_tables_client.service_is_ready():
                    import ludo_player.srv

                    request = ludo_player.srv.GetTiltRangeTables.Request()
                    request.reload_joint_calibration = self.reload_joint_calibration
                    request.pickup_height, request.lifted_height = table_heights
                    print(f"sending service /get_tilt_range_tables: pickup_height={request.pickup_height}, "
                          f"lifted_height={request.lifted_height} (world m)", flush=True)
                    try:
                        self.tilt_range_tables_future = self.tilt_range_tables_client.call_async(request)
                    except Exception as error:
                        self.tilt_table_status_message = f"unavailable: {error}"
                        message = "Tilt range request failed: " + str(error)
                    else:  # The request was accepted; wait for its response.
                        self.tilt_table_deadline_timestamp = time.monotonic() + 120.0
                        self.tilt_table_status_message = "calculating…"
                        message = None
                else:  # Queue the heights until the tilt-table service is ready.
                    self.queued_tilt_table_heights = tuple(table_heights)
                    self.tilt_table_status_message = "Waiting for tilt range service /get_tilt_range_tables… Retrying automatically."
                    message = self.tilt_table_status_message
            else:  # A tilt-table request is already active or queued.
                message = "Tilt range calculation already in progress."
        else:  # ROS is unavailable; report the connection error.
            message = self.ros_initialization_error
        return message

    def refresh_tilt_ranges(self):
        """Send a queued request after discovery, then collect its result or timeout."""
        message = None
        if has_value(self.queued_tilt_table_heights):
            if self.tilt_range_tables_client.service_is_ready():
                table_heights, self.queued_tilt_table_heights = self.queued_tilt_table_heights, None
                message = self.request_tilt_ranges(table_heights) or "Calculating tilt ranges…"
        elif has_value(self.tilt_range_tables_future):
            if self.tilt_range_tables_future.done():
                future, self.tilt_range_tables_future = self.tilt_range_tables_future, None
                try:
                    response = future.result()
                    if not response.success:
                        raise RuntimeError(response.message)
                    self.tilt_range_tables = response
                    # Illustrative rows (distance/height in metres, tilts in radians):
                    # tilt_ranges = [
                    #   TiltRange(shoulder_distance_xy=0.100, world_height=0.020,
                    #             min_tilts_radians=[-0.2, 0.5], max_tilts_radians=[0.1, 0.8]),
                    #   TiltRange(shoulder_distance_xy=0.100, world_height=0.045,
                    #             min_tilts_radians=[-0.3], max_tilts_radians=[0.7]), ...]
                    # Pair matching indices: the first row allows [-0.2, 0.1] or [0.5, 0.8].
                    # Empty min/max lists mean unreachable; response.shoulder_position is the world XYZ origin for distances.
                    for row in response.tilt_ranges:
                        if any(low_tilt_radians <= 0 <= high_tilt_radians
                               for low_tilt_radians, high_tilt_radians
                               in zip(row.min_tilts_radians, row.max_tilts_radians)):
                            self.zero_tilt_radius_by_height[row.world_height] = max(
                                self.zero_tilt_radius_by_height.get(row.world_height, 0.0), row.shoulder_distance_xy)
                    message = "Tilt ranges ready."
                except Exception as error:
                    self.tilt_table_status_message = f"unavailable: {error}"
                    message = "Tilt range calculation failed: " + str(error)
            elif helpers.has_timed_out(self.tilt_table_deadline_timestamp):
                self.tilt_range_tables_client.remove_pending_request(self.tilt_range_tables_future)
                self.tilt_range_tables_future.cancel()
                self.tilt_range_tables_future = None
                self.tilt_table_status_message = "calculation timed out"
                message = "Tilt range calculation timed out."
        return message

    def robot_distance(self, position):
        distance_from_shoulder = None
        if has_value(position) and has_value(self.tilt_range_tables):
            shoulder_position = self.tilt_range_tables.shoulder_position
            distance_from_shoulder = float(numpy.hypot(
                position[0] - shoulder_position.x, position[1] - shoulder_position.y))
        return distance_from_shoulder

    def tilt_range_row(self, position, height):
        if has_no_value(position):
            raise ValueError("position unavailable")
        if has_no_value(self.tilt_range_tables):
            raise ValueError(self.tilt_table_status_message if has_value(self.node) else self.ros_initialization_error)
        distance_from_shoulder = self.robot_distance(position)
        tilt_rows_at_height = [row for row in self.tilt_range_tables.tilt_ranges if abs(row.world_height - height) < 1e-9]
        if not tilt_rows_at_height:
            raise ValueError("height unavailable")
        if (distance_from_shoulder < tilt_rows_at_height[0].shoulder_distance_xy - 1e-9
                or distance_from_shoulder > tilt_rows_at_height[-1].shoulder_distance_xy + 1e-9):
            raise ValueError("outside the 20–400 mm table")
        # Round up to the next sampled distance, tolerating floating-point noise at grid points.
        selected_row_index = next(index for index, row in enumerate(tilt_rows_at_height)
                                  if row.shoulder_distance_xy >= distance_from_shoulder - 1e-9)
        selected_row = tilt_rows_at_height[selected_row_index]
        if (selected_row.shoulder_distance_xy <= TILT_SELF_COLLISION_CHECK_MAX_DISTANCE + 1e-9
                and selected_row_index > 0 and selected_row.shoulder_distance_xy > distance_from_shoulder + 1e-9):
            # A pose between samples must satisfy both neighboring self-collision-filtered rows.
            lower_distance_row = tilt_rows_at_height[selected_row_index - 1]
            common_tilt_intervals_radians = [
                (max(low_tilt_radians, other_low_tilt_radians), min(high_tilt_radians, other_high_tilt_radians))
                for low_tilt_radians, high_tilt_radians in zip(selected_row.min_tilts_radians, selected_row.max_tilts_radians)
                for other_low_tilt_radians, other_high_tilt_radians in zip(
                    lower_distance_row.min_tilts_radians, lower_distance_row.max_tilts_radians)
                if max(low_tilt_radians, other_low_tilt_radians) <= min(high_tilt_radians, other_high_tilt_radians)]
            selected_row = copy.copy(selected_row)
            selected_row.min_tilts_radians = [
                low_tilt_radians for low_tilt_radians, high_tilt_radians in common_tilt_intervals_radians]
            selected_row.max_tilts_radians = [
                high_tilt_radians for low_tilt_radians, high_tilt_radians in common_tilt_intervals_radians]
        return selected_row

    def choose_tilt_degrees(self, positions_and_heights, *, preferred_tilt_degrees=0.0):
        """Choose the tilt nearest the preference, with a margin inside the shared ranges."""
        if not positions_and_heights:
            raise ValueError("No positions supplied for a common tilt.")
        if not numpy.isfinite(preferred_tilt_degrees):
            raise ValueError("Preferred tilt must be a finite angle in degrees.")
        preferred_tilt_radians = numpy.deg2rad(preferred_tilt_degrees)
        tilt_intervals_radians = [(-numpy.inf, numpy.inf)]
        for position, height in positions_and_heights:
            row = self.tilt_range_row(position, height)
            tilt_intervals_radians = [
                (max(low_tilt_radians, other_low_tilt_radians), min(high_tilt_radians, other_high_tilt_radians))
                for low_tilt_radians, high_tilt_radians in tilt_intervals_radians
                for other_low_tilt_radians, other_high_tilt_radians in zip(row.min_tilts_radians, row.max_tilts_radians)
                if max(low_tilt_radians, other_low_tilt_radians) <= min(high_tilt_radians, other_high_tilt_radians)]
            if not tilt_intervals_radians:
                raise NoCommonTiltError("No common tilt is reachable at these positions.")
        candidate_tilts_radians = []
        for low_tilt_radians, high_tilt_radians in tilt_intervals_radians:
            margin_radians = min(numpy.deg2rad(TILT_MARGIN_DEGREES), (high_tilt_radians - low_tilt_radians) / 2)
            candidate_tilts_radians.append(
                numpy.clip(preferred_tilt_radians, low_tilt_radians + margin_radians, high_tilt_radians - margin_radians))
        return float(numpy.rad2deg(min(candidate_tilts_radians,
                                      key=lambda tilt_radians: abs(tilt_radians - preferred_tilt_radians))))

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

    def request_error(self, service_client):
        motion_block_reason = self.motion_safety_block_reason()
        if motion_block_reason:
            message = motion_block_reason
        elif has_no_value(self.pending_operation_future):
            if service_client.service_is_ready():
                message = None
            else:  # The requested service is unavailable.
                message = "Scene unavailable. Start the ludo_player simulation.launch.py or real_robot.launch.py launch."
        else:  # Another operation is still pending.
            message = "Waiting for the previous scene request."
        return message

    def build_piece_move(
            self, pickup_position, lifted_position, *, pickup_tilt_degrees, lifted_tilt_degrees,
            pieces, move_to_pickup_only=False, destination_position=None, lifted_destination_position=None,
            destination_tilt_degrees=None, lifted_destination_tilt_degrees=None):
        """Build a nominal PieceMove using world metres and ROS radians."""
        import ludo_player.msg

        pickup_position = numpy.asarray(pickup_position, dtype=float)
        lifted_position = numpy.asarray(lifted_position, dtype=float)
        if any(not helpers.is_finite_vector(position, 3) for position in (pickup_position, lifted_position)):
            raise ValueError("Pickup and lifted positions must contain three finite world coordinates.")
        if not numpy.isfinite([pickup_tilt_degrees, lifted_tilt_degrees]).all():
            raise ValueError("Supply finite pickup and lifted tilt angles in degrees.")
        move_message = ludo_player.msg.PieceMove()
        if not move_to_pickup_only and not pieces:
            raise ValueError("Pickup requires a camera snapshot with the selected piece first.")
        for piece in pieces:
            observed_piece_position = numpy.asarray(piece.board_position, dtype=float)
            if not helpers.is_finite_vector(observed_piece_position, 3):
                raise ValueError("Every piece needs three finite measured world coordinates.")
            piece_message = ludo_player.msg.DetectedPiece()
            piece_message.color = piece.color
            piece_message.board_contact_position.header.frame_id = "world"
            (piece_message.board_contact_position.point.x, piece_message.board_contact_position.point.y,
             piece_message.board_contact_position.point.z) = map(float, observed_piece_position)
            move_message.observed_pieces.append(piece_message)
        move_message.move_to_pickup_only = move_to_pickup_only
        move_message.pickup_tilt_radians = float(numpy.deg2rad(pickup_tilt_degrees))
        move_message.lifted_pickup_tilt_radians = float(numpy.deg2rad(lifted_tilt_degrees))
        (move_message.pickup_position.x, move_message.pickup_position.y,
         move_message.pickup_position.z) = map(float, pickup_position)
        (move_message.lifted_pickup_position.x, move_message.lifted_pickup_position.y,
         move_message.lifted_pickup_position.z) = map(float, lifted_position)
        if not move_to_pickup_only:
            destination_position = numpy.asarray(destination_position, dtype=float)
            lifted_destination_position = numpy.asarray(lifted_destination_position, dtype=float)
            if any(not helpers.is_finite_vector(position, 3)
                   for position in (destination_position, lifted_destination_position)):
                raise ValueError("Destination and lifted destination must contain three finite world coordinates.")
            if (has_no_value(destination_tilt_degrees) or has_no_value(lifted_destination_tilt_degrees)
                    or not numpy.isfinite([destination_tilt_degrees, lifted_destination_tilt_degrees]).all()):
                raise ValueError("Supply finite destination tilt angles in degrees.")
            (move_message.destination_position.x, move_message.destination_position.y,
             move_message.destination_position.z) = map(float, destination_position)
            (move_message.lifted_destination_position.x, move_message.lifted_destination_position.y,
             move_message.lifted_destination_position.z) = map(float, lifted_destination_position)
            move_message.destination_tilt_radians = float(numpy.deg2rad(destination_tilt_degrees))
            move_message.lifted_destination_tilt_radians = float(numpy.deg2rad(lifted_destination_tilt_degrees))
        return move_message

    def plan(self, pickup_position, lifted_position, *, operation_description="", **move_arguments):
        """Manual control: build one move, plan it, then execute on success."""
        if has_value(self.node):
            request_error_message = self.request_error(self.piece_plan_client)
            if not request_error_message:
                try:
                    move_message = self.build_piece_move(pickup_position, lifted_position, **move_arguments)
                except ValueError as error:
                    message = f"{operation_description}: {error}" if operation_description else str(error)
                else:  # The move is valid; submit its planning request.
                    import ludo_player.srv

                    plan_request = ludo_player.srv.MovePiecePlan.Request()
                    plan_request.reload_joint_calibration = self.reload_joint_calibration
                    plan_request.plan_id = uuid.uuid4().hex
                    plan_request.use_home_start_state = False  # Manual calibration starts at the live robot position.
                    plan_request.initial_pickup_piece_radius_multiplier = 0.5
                    plan_request.piece_moves = [move_message]
                    if move_message.move_to_pickup_only:
                        self.pending_calibration_target = numpy.asarray(pickup_position, dtype=float).copy()
                    print(f"sending service /move_piece_plan: pickup={pickup_position}, "
                          f"destination={move_arguments.get('destination_position')}, "
                          f"pieces={len(move_message.observed_pieces)}", flush=True)
                    request_error_message = self.submit_move(
                        plan_request, "Move robot" if move_message.move_to_pickup_only else "Move piece",
                        service_client=self.piece_plan_client, operation_description=operation_description)
                    message = (self.last_operation_result.message if request_error_message else
                               (operation_description + ": planning…" if operation_description else "Planning complete robot movement…"))
            else:  # The planning request cannot be submitted yet.
                message = f"{operation_description}: {request_error_message}" if operation_description else request_error_message
        else:  # ROS is unavailable; report the connection error.
            message = (f"{operation_description}: {self.ros_initialization_error}"
                       if operation_description else self.ros_initialization_error)
        return message

    def submit_piece_plan(self, move_messages, *, use_home_start_state=True, initial_pickup_piece_radius_multiplier=0.5):
        """Send one to four already-built PieceMove messages; return the planning future."""
        try:
            initial_pickup_piece_radius_multiplier = float(initial_pickup_piece_radius_multiplier)
        except (TypeError, ValueError) as error:
            raise ValueError("The piece collision radius multiplier must be finite and between 0 and 1.") from error
        if not numpy.isfinite(initial_pickup_piece_radius_multiplier) or not 0 <= initial_pickup_piece_radius_multiplier <= 1:
            raise ValueError("The piece collision radius multiplier must be finite and between 0 and 1.")
        motion_block_reason = self.motion_safety_block_reason()
        if motion_block_reason:
            raise RuntimeError(motion_block_reason)
        if has_no_value(self.node):
            raise RuntimeError(self.ros_initialization_error)
        if not self.piece_plan_client.service_is_ready():
            raise RuntimeError("The piece planning service is unavailable.")
        if not 1 <= len(move_messages) <= 4:
            raise ValueError("A piece plan must contain one to four moves.")
        if len(move_messages) > 1 and any(move_message.move_to_pickup_only for move_message in move_messages):
            raise ValueError("A pickup-only calibration move must be requested on its own.")
        import ludo_player.srv

        plan_request = ludo_player.srv.MovePiecePlan.Request()
        plan_request.reload_joint_calibration = self.reload_joint_calibration
        plan_request.plan_id = uuid.uuid4().hex
        plan_request.use_home_start_state = use_home_start_state
        plan_request.initial_pickup_piece_radius_multiplier = initial_pickup_piece_radius_multiplier
        # Messages already contain ROS units. Submit them without rebuilding or converting.
        plan_request.piece_moves = move_messages
        plan_future = self.piece_plan_client.call_async(plan_request)
        plan_future = self.track_plan_future(plan_future, plan_request.plan_id)
        self.piece_plan_futures.append(plan_future)
        return plan_future

    def track_plan_future(self, raw_plan_future, plan_id):
        """Keep the caller's plan ID available while its service request is pending."""
        import rclpy.task

        plan_future = rclpy.task.Future(executor=self.executor)
        self.plan_id_by_pending_future[plan_future] = plan_id
        self.client_owned_plan_ids.add(plan_id)

        def planned(completed_plan_future):
            self.plan_id_by_pending_future.pop(plan_future, None)
            if not completed_plan_future.cancelled():
                try:
                    plan_response = completed_plan_future.result()
                    if has_no_value(plan_response) or not plan_response.success:
                        self.client_owned_plan_ids.discard(plan_id)
                except Exception as error:
                    self.client_owned_plan_ids.discard(plan_id)
                    plan_future.set_exception(error)
                else:  # The future returned a response, which may report planning failure.
                    plan_future.set_result(plan_response)
            else:  # The planning future was cancelled; discard its ownership.
                self.client_owned_plan_ids.discard(plan_id)
                plan_future.cancel()

        raw_plan_future.add_done_callback(planned)
        return plan_future

    def discard_plans(self, *, plan_ids=()):
        """Discard ready or pending plans chosen by the game."""
        plan_ids_to_discard = set(filter(None, plan_ids)) & self.client_owned_plan_ids
        if plan_ids_to_discard:
            if has_no_value(self.node) or not self.discard_plans_client.service_is_ready():
                raise RuntimeError("The plan-discard service is unavailable.")
            import ludo_player.srv

            request = ludo_player.srv.DiscardPlans.Request()
            request.reload_joint_calibration = False
            request.plan_ids = sorted(plan_ids_to_discard)
            future = self.discard_plans_client.call_async(request)
            self.client_owned_plan_ids.difference_update(plan_ids_to_discard)

            def discarded(completed):
                try:
                    response = completed.result()
                    if has_no_value(response) or not response.success:
                        raise RuntimeError(response.message if has_value(response) else "No plan-discard response.")
                except Exception as error:
                    self.client_owned_plan_ids.update(plan_ids_to_discard)
                    self.plan_discard_error = f"Discarding plans failed: {error}"

            future.add_done_callback(discarded)
            self.plan_discard_futures.append(future)

    def discard_plan(self, plan_future):
        if plan_future not in self.discard_requested_plan_futures:
            plan_id = self.plan_id_by_pending_future.get(plan_future)
            if has_no_value(plan_id) and plan_future.done() and not plan_future.cancelled():
                try:
                    plan_response = plan_future.result()
                    if has_value(plan_response) and plan_response.success:
                        plan_id = plan_response.plan_id
                except Exception:
                    pass
            self.discard_plans(plan_ids=(plan_id,))
            if not plan_future.done():
                self.discard_requested_plan_futures.add(plan_future)
                plan_future.add_done_callback(self.discard_requested_plan_futures.discard)

    def cancel_piece_plan(self, plan_future):
        self.discard_plan(plan_future)
        self.piece_plan_futures = [pending for pending in self.piece_plan_futures if pending is not plan_future]

    def build_dice_plan_request(self, pickup_position, *, move_to_pickup_only=False, use_home_start_state=False):
        import ludo_player.srv

        position = numpy.asarray(pickup_position, dtype=float)
        if not helpers.is_finite_vector(position, 3):
            raise ValueError("Dice pickup must contain three finite world coordinates.")
        plan_request = ludo_player.srv.RollDicePlan.Request()
        plan_request.reload_joint_calibration = self.reload_joint_calibration
        plan_request.plan_id = uuid.uuid4().hex
        plan_request.use_home_start_state = use_home_start_state
        plan_request.move_to_pickup_only = move_to_pickup_only
        plan_request.pickup_position.x, plan_request.pickup_position.y, plan_request.pickup_position.z = map(float, position)
        return plan_request

    def submit_dice_plan(self, pickup_position, *, use_home_start_state=True):
        """Plan a dice motion from home or the live state without executing it."""
        motion_block_reason = self.motion_safety_block_reason()
        if motion_block_reason:
            raise RuntimeError(motion_block_reason)
        if has_no_value(self.node):
            raise RuntimeError(self.ros_initialization_error)
        if not self.dice_plan_client.service_is_ready():
            raise RuntimeError("The dice planning service is unavailable.")
        plan_request = self.build_dice_plan_request(pickup_position, use_home_start_state=use_home_start_state)
        print(f"sending service /roll_dice_plan: plan_id={plan_request.plan_id}, "
              f"pickup={list(pickup_position)} (world m)", flush=True)
        plan_future = self.dice_plan_client.call_async(plan_request)
        plan_future = self.track_plan_future(plan_future, plan_request.plan_id)
        self.dice_plan_futures.append(plan_future)
        return plan_future

    def cancel_dice_plan(self, plan_future):
        self.discard_plan(plan_future)
        self.dice_plan_futures = [pending for pending in self.dice_plan_futures if pending is not plan_future]

    def roll_dice(self, pickup_position, *, move_to_pickup_only):
        """Manual calibration convenience: plan this motion, then execute it."""
        if has_value(self.node):
            request_error_message = self.request_error(self.dice_plan_client)
            if not request_error_message:
                try:
                    plan_request = self.build_dice_plan_request(
                        pickup_position, move_to_pickup_only=move_to_pickup_only)
                except ValueError as error:
                    message = str(error)
                else:  # The request is valid; submit it for planning.
                    if move_to_pickup_only:
                        self.pending_calibration_target = numpy.asarray(pickup_position, dtype=float).copy()
                    request_error_message = self.submit_move(plan_request, "Move robot" if move_to_pickup_only else "Roll dice",
                                             service_client=self.dice_plan_client)
                    message = request_error_message or "Planning dice movement…"
            else:  # The dice planning request cannot be submitted yet.
                message = request_error_message
        else:  # ROS is unavailable; report the connection error.
            message = self.ros_initialization_error
        return message

    def execute_dice_plan(self, plan_id, *, operation_type="Roll dice", operation_description=""):
        """Execute a cached dice task without making another planning request."""
        if has_value(self.node):
            if not plan_id:
                raise RuntimeError("Planning succeeded without a plan ID.")
            import ludo_player.srv

            if has_no_value(self.dice_execute_client):
                self.dice_execute_client = self.node.create_client(ludo_player.srv.RollDiceExecute, "/roll_dice_execute")
            request_error_message = self.request_error(self.dice_execute_client)
            if not request_error_message:
                request = ludo_player.srv.RollDiceExecute.Request()
                request.reload_joint_calibration = self.reload_joint_calibration
                request.plan_id = plan_id
                print(f"sending service /roll_dice_execute: plan_id={plan_id}", flush=True)
                request_error_message = self.submit_move(
                    request, operation_type, service_client=self.dice_execute_client,
                    operation_description=operation_description)
                if has_no_value(request_error_message):
                    self.client_owned_plan_ids.discard(plan_id)
                message = request_error_message or "Executing prepared dice movement…"
            else:  # Execution cannot start; publish the failed operation result.
                self.finish_request(False, request_error_message)
                message = self.last_operation_result.message
        else:  # ROS is unavailable; report the connection error.
            message = self.ros_initialization_error
        return message

    def refresh_joint_calibration_path(self):
        """Read the robot's existing path parameter once without blocking the GUI."""
        message = None
        if not self.joint_calibration_path_confirmed and has_no_value(self.joint_calibration_path_error):
            if has_value(self.joint_calibration_path_future):
                if self.joint_calibration_path_future.done():
                    completed_path_future, self.joint_calibration_path_future = self.joint_calibration_path_future, None
                    try:
                        import rcl_interfaces.msg

                        response = completed_path_future.result()
                        if (len(response.values) != 1
                                or response.values[0].type != rcl_interfaces.msg.ParameterType.PARAMETER_STRING
                                or not response.values[0].string_value):
                            raise ValueError("The robot did not return its joint_calibration_yaml path.")
                        self.joint_calibration_settings.set_configuration_path(response.values[0].string_value)
                        self.joint_calibration_path_confirmed = True
                    except Exception as error:
                        self.joint_calibration_path_error = f"Could not read the robot's calibration settings path: {error}"
                        message = self.joint_calibration_path_error
                elif helpers.has_timed_out(self.joint_calibration_path_deadline_timestamp):
                    self.joint_calibration_path_client.remove_pending_request(self.joint_calibration_path_future)
                    self.joint_calibration_path_future.cancel()
                    self.joint_calibration_path_future = None
                    self.joint_calibration_path_error = "Reading the robot's calibration settings path timed out."
                    message = self.joint_calibration_path_error
            elif self.joint_calibration_path_client.service_is_ready():
                import rcl_interfaces.srv

                try:
                    request = rcl_interfaces.srv.GetParameters.Request()
                    request.names = ["joint_calibration_yaml"]
                    self.joint_calibration_path_future = self.joint_calibration_path_client.call_async(request)
                    self.joint_calibration_path_deadline_timestamp = time.monotonic() + 5.0
                except Exception as error:
                    self.joint_calibration_path_error = f"Could not request the robot's calibration settings path: {error}"
                    message = self.joint_calibration_path_error
        return message

    def calibration_settings_error(self):
        if self.joint_calibration_path_confirmed:
            message = None
        else:  # Editing must use the same file that C++ reloads for a calibration move.
            message = self.joint_calibration_path_error or "Waiting for the robot's calibration settings path."
        return message

    def apply_joint_calibration(self, target, *, gripper_tilt_degrees, joint_offsets_degrees):
        message = self.ros_initialization_error
        if has_value(self.node):
            request_error_message = self.request_error(self.move_arm_simple_client) or self.calibration_settings_error()
            if not request_error_message:
                try:
                    position = numpy.asarray(target, dtype=float)
                    offsets_degrees = numpy.asarray(joint_offsets_degrees, dtype=float)
                    if not numpy.isfinite(gripper_tilt_degrees):
                        raise ValueError("Supply a finite gripper tilt in degrees.")
                    self.calibration_sample_id = self.joint_calibration_settings.upsert(
                        sample_id=self.calibration_sample_id, calibration_group=self.calibration_group,
                        field_index=self.calibration_field_index, position=position,
                        joint_offsets_degrees=offsets_degrees)
                    import ludo_player.srv

                    request = ludo_player.srv.MoveArmSimple.Request()
                    request.reload_joint_calibration = self.reload_joint_calibration
                    request.target_position.x, request.target_position.y, request.target_position.z = map(float, position)
                    request.gripper_tilt_radians = float(numpy.deg2rad(gripper_tilt_degrees))
                    self.pending_calibration_target = position.copy()
                    self.confirmed_joint_offsets_degrees = None
                    request_error_message = self.submit_move(request, "Offset", service_client=self.move_arm_simple_client)
                    message = request_error_message or "Offsets saved; moving with the updated calibration…"
                except (OSError, ValueError) as error:
                    message = f"Could not apply calibration settings: {error}"
            else:  # Keep the file unchanged while movement is blocked or another operation is pending.
                message = request_error_message
        return message

    def delete_joint_calibration(self, sample_id):
        settings_error_message = self.calibration_settings_error()
        if settings_error_message:
            message = settings_error_message
        elif has_no_value(self.pending_operation_future):
            try:
                self.joint_calibration_settings.delete(sample_id)
                if sample_id == self.calibration_sample_id:
                    self.last_successful_calibration_target = self.confirmed_joint_offsets_degrees = None
                    self.calibration_sample_id = ""
                message = "Deleted calibration sample. The next calibration request reloads the settings."
            except (OSError, ValueError) as error:
                message = f"Could not delete calibration sample: {error}"
        else:  # Keep edits separate from a running manual movement.
            message = "Wait for the current movement before deleting a calibration sample."
        return message

    def restore_joint_calibration_settings(self):
        settings_error_message = self.calibration_settings_error()
        if settings_error_message:
            message = settings_error_message
        elif has_no_value(self.pending_operation_future):
            try:
                self.joint_calibration_settings.restore()
                self.last_successful_calibration_target = self.confirmed_joint_offsets_degrees = None
                message = "Restored original settings. The next calibration request reloads them."
            except OSError as error:
                message = f"Could not restore calibration settings: {error}"
        else:  # Do not replace the editor's target while its movement is still running.
            message = "Wait for the current movement before restoring settings."
        return message

    def move_arm_home(self):
        if has_value(self.node):
            request_error_message = self.request_error(self.move_arm_home_client)
            if not request_error_message:
                import ludo_player.srv

                request = ludo_player.srv.MoveArmHome.Request()
                request.reload_joint_calibration = self.reload_joint_calibration
                print("sending service /move_arm_home", flush=True)
                request_error_message = self.submit_move(request, "Home", service_client=self.move_arm_home_client)
                message = request_error_message or "Moving robot to its initial position…"
            else:  # The homing request cannot be submitted yet.
                message = request_error_message
        else:  # ROS is unavailable; report the connection error.
            message = self.ros_initialization_error
        return message

    def gripper(self, pose_name):
        if has_value(self.node):
            request_error_message = self.request_error(self.move_gripper_client)
            if not request_error_message:
                import ludo_player.srv

                request = ludo_player.srv.MoveGripper.Request()
                request.reload_joint_calibration = self.reload_joint_calibration
                request.gripper_pose_name = pose_name
                print(f"sending service /move_gripper: pose={pose_name}", flush=True)
                request_error_message = self.submit_move(request, "Gripper", service_client=self.move_gripper_client)
                message = request_error_message or f"Moving gripper to {pose_name}…"
            else:  # The gripper request cannot be submitted yet.
                message = request_error_message
        else:  # ROS is unavailable; report the connection error.
            message = self.ros_initialization_error
        return message

    def cancel_pending(self, message="Request cancelled locally; robot outcome unknown."):
        if self.pending_operation_client in (self.piece_plan_client, self.dice_plan_client):
            self.discard_plan(self.pending_operation_future)
        else:  # Direct execution has no cached plan to discard; detach its service future.
            self.pending_operation_future.cancel()
            self.pending_operation_client.remove_pending_request(self.pending_operation_future)
        self.pending_operation_future = None
        self.finish_request(None, message)

    def plan_finished(self, plan_response):
        execute_planned_operation = (
            self.execute_piece_plan if self.pending_operation_client == self.piece_plan_client
            else self.execute_dice_plan)
        return execute_planned_operation(
            plan_response.plan_id, operation_type=self.pending_operation_type,
            operation_description=self.pending_operation_description)

    def execute_piece_plan(self, plan_id, *, operation_type="Move piece", operation_description=""):
        """Execute a cached task without making another planning request."""
        if has_value(self.node):
            if not plan_id:
                raise RuntimeError("Planning succeeded without a plan ID.")
            if has_no_value(self.pending_operation_future):
                self.pending_operation_description = operation_description
            request_error_message = self.request_error(self.piece_execute_client)
            if not request_error_message:
                import ludo_player.srv

                request = ludo_player.srv.MovePieceExecute.Request()
                request.reload_joint_calibration = self.reload_joint_calibration
                request.plan_id = plan_id
                print(f"sending service /move_piece_execute: plan_id={plan_id}", flush=True)
                request_error_message = self.submit_move(
                    request, operation_type, service_client=self.piece_execute_client,
                    operation_description=operation_description)
                if has_no_value(request_error_message):
                    self.client_owned_plan_ids.discard(plan_id)
                message = (self.last_operation_result.message if request_error_message else
                           (operation_description + ": executing…" if operation_description else "Executing prepared robot movement…"))
            else:  # Execution cannot start; publish the failed operation result.
                self.finish_request(False, request_error_message)
                message = self.last_operation_result.message
        else:  # ROS is unavailable; report the connection error.
            message = self.ros_initialization_error
        return message

    def process_ros_events(self):
        message = None
        if has_value(self.node):
            self.executor.spin_once(timeout_sec=0.0)
            safety_message = self.process_motion_safety_request()
            calibration_path_message = self.refresh_joint_calibration_path()
            self.piece_plan_futures = [future for future in self.piece_plan_futures if not future.done()]
            self.dice_plan_futures = [future for future in self.dice_plan_futures if not future.done()]
            self.plan_discard_futures = [future for future in self.plan_discard_futures if not future.done()]
            tilt_message = self.refresh_tilt_ranges()
            if has_value(self.pending_operation_future):
                if self.pending_operation_future.done():
                    message = self.process_completed_operation()
                elif helpers.has_timed_out(self.operation_deadline_timestamp):
                    if self.pending_operation_client == self.dice_execute_client:
                        self.operation_deadline_timestamp = time.monotonic() + 180.0
                        message = "Still waiting for the dice-roll result; another roll is blocked until it finishes."
                    else:  # Another operation timed out; cancel local tracking and report the uncertainty.
                        message = "Scene request timed out. Check the robot; a requested move may still be running."
                        self.cancel_pending(message)
            else:  # No operation is pending; report background status.
                message, self.plan_discard_error = self.plan_discard_error, None
                message = message or tilt_message
            message = safety_message or message or calibration_path_message
        return message

    def process_completed_operation(self):
        """Collect a finished service future, continuing plan-and-execute operations when needed."""
        completed_operation_future, self.pending_operation_future = self.pending_operation_future, None
        completed_operation_client = self.pending_operation_client
        try:
            operation_response = completed_operation_future.result()
            if self.motion_stop_reason or self.pending_operation_motion_stop_counter != self.motion_stop_counter:
                if self.pending_operation_client in (self.piece_plan_client, self.dice_plan_client):
                    self.discard_plan(completed_operation_future)
                raise RuntimeError(self.motion_stop_reason or "Motion was stopped; submit a new request after reset.")
            if operation_response.success and self.pending_operation_client in (self.piece_plan_client, self.dice_plan_client):
                message = self.plan_finished(operation_response)
            else:  # Execution finished, or planning failed; publish the terminal operation result.
                if operation_response.success and self.pending_operation_type in ("Move robot", "Offset"):
                    if not helpers.is_finite_vector(operation_response.joint_offsets_radians, 4):
                        raise ValueError("The robot returned invalid joint calibration offsets.")
                    self.last_successful_calibration_target = self.pending_calibration_target.copy()
                    self.confirmed_joint_offsets_degrees = numpy.rad2deg(operation_response.joint_offsets_radians)
                elif operation_response.success and self.pending_operation_type == "Home":
                    self.last_successful_calibration_target = self.confirmed_joint_offsets_degrees = None
                message = (operation_response.message if operation_response.success else
                           self.pending_operation_type + " failed: " + operation_response.message)
                self.finish_request(operation_response.success, message, getattr(operation_response, "completed_move_count", 0))
                message = self.last_operation_result.message
        except Exception as error:
            message = f"{self.pending_operation_type} failed: {error}"
            if completed_operation_client in (self.piece_execute_client, self.dice_execute_client):
                self.finish_request(None, message)
            else:  # Failed planning cannot have executed its prepared movement.
                self.finish_request(False, message)
            message = self.last_operation_result.message
        return message

    def close(self):
        if has_value(self.node):
            for future in tuple(self.piece_plan_futures):
                self.cancel_piece_plan(future)
            for future in tuple(self.dice_plan_futures):
                self.cancel_dice_plan(future)
            if has_value(self.pending_operation_future):
                self.cancel_pending()
            try:
                self.discard_plans(plan_ids=self.client_owned_plan_ids)
                # Give plan cancellation and pending responses a short chance
                # to finish before tearing down the ROS transport.
                shutdown_deadline_timestamp = time.monotonic() + 12.0
                while (not helpers.has_timed_out(shutdown_deadline_timestamp)
                       and (self.plan_discard_futures or self.discard_requested_plan_futures)):
                    self.executor.spin_once(timeout_sec=0.05)
                    self.plan_discard_futures = [future for future in self.plan_discard_futures if not future.done()]
                    self.piece_plan_futures = [future for future in self.piece_plan_futures if not future.done()]
                    self.dice_plan_futures = [future for future in self.dice_plan_futures if not future.done()]
            except RuntimeError as error:
                self.plan_discard_error = str(error)
            if has_value(self.tilt_range_tables_future):
                self.tilt_range_tables_client.remove_pending_request(self.tilt_range_tables_future)
                self.tilt_range_tables_future.cancel()
            if has_value(self.joint_calibration_path_future):
                self.joint_calibration_path_client.remove_pending_request(self.joint_calibration_path_future)
                self.joint_calibration_path_future.cancel()
            self.executor.shutdown()
            self.node.destroy_node()
            self.context.try_shutdown()
