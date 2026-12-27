"""Own game state, turn sequencing and robot outcomes independently of the windows."""

import dataclasses
import enum
import logging
import random
import time

import numpy
import scipy.optimize

import game_rules
import helpers
import robot.game_planning
import robot.tilt_ranges
from helpers import has_no_value
from helpers import has_value


FIX_PIECE_THRESHOLD_MM = 8.0


class State(enum.Enum):
    not_initialized = "not_initialized"
    fixing_pieces = "fixing_pieces"
    resetting_game = "resetting_game"
    rolling_dice = "rolling_dice"
    checking_dice = "checking_dice"
    moving_piece = "moving_piece"
    game_over = "game_over"



@dataclasses.dataclass
class PieceMoveBatch:
    """Keep one batch's planning snapshot and result until fresh observations verify it."""

    piece_targets: list
    description: str = ""
    plan_future: object = None
    plan_id: str | None = None
    planning_deadline_timestamp: float | None = None
    piece_positions_at_planning: dict = dataclasses.field(default_factory=dict)
    execution_result: object = None



@dataclasses.dataclass
class BoardCameraObservation:
    """Measured pieces and freshness metadata supplied by the board camera window."""

    pieces: list
    sequence: int
    received_timestamp: float
    has_board_pose: bool
    piece_last_seen_timestamps: dict


@dataclasses.dataclass
class DiceCameraObservation:
    """A pip count from the current, freshly processed dice camera frame."""

    sequence: int
    received_timestamp: float
    dice_value: int | None


class GameController:
    """Sequence the game using observations and explicit presentation methods on the view."""

    def __init__(self, sender, view, *, field_positions, prepare_piece_move, max_observation_age_seconds):
        self.sender = sender
        self.view = view
        self.field_positions = field_positions
        self.max_observation_age_seconds = max_observation_age_seconds
        self.piece_fields_by_color = {
            "yellow": [-1, -1, -1, -1],
            "blue": [-1, -1, -1, -1],
            "green": [-1, -1, -1, -1],
            "red": [-1, -1, -1, -1],
        }
        self.state = State.not_initialized
        self.current_player = None
        self.dice_value = None
        self.use_existing_dice_value = False
        self.finished_player_colors = set()
        self.completed_turn_before_winner_announcement = False
        self.selected_game_moves = None
        self.game_planning = robot.game_planning.GamePlanCoordinator(
            sender, prepare_piece_move, field_positions,
            view.append_service_message, view.show_status_message)
        self.operation_result_counter_before_roll = None
        self.last_checked_dice_sequence = -1
        self.dice_observation_cutoff_timestamp = 0.0
        self.piece_correction_active = False
        # None requests the initial home assignment; an empty list means no targets remain.
        self.pending_piece_targets = None
        self.single_piece_retry_targets = set()
        self.active_piece_batch = None
        self.awaiting_first_roll_after_reset = False
        self.completed_turn_before_piece_correction = False
        self.initial_homing_complete = False
        self.operation_result_counter_before_homing = None
        self.awaiting_piece_move_result = False
        self.operation_result_counter_before_move = None
        self.last_checked_observation_sequence = -1
        self.board_observation_cutoff_timestamp = 0.0
        self.last_handled_motion_stop_counter = 0
        self.awaiting_motion_safety_reset = False
        self.sequencing_active = True
        self.board_observation = None
        self.board_observation_received_timestamp = None
        self.observation_sequence = 0
        self.dice_observation = None
        self.dice_observation_sequence = -1
        self.board_paused = False
        self.board_preview_running = True
        self.dice_paused = False

    def update_observations(self, board_observation, dice_observation, *,
                            board_paused, board_preview_running, dice_paused):
        """Accept current camera snapshots without changing the modeled game fields."""
        self.board_observation = board_observation
        self.board_observation_received_timestamp = None
        if has_value(board_observation):
            self.board_observation_received_timestamp = board_observation.received_timestamp
            self.observation_sequence = board_observation.sequence
        self.dice_observation = dice_observation
        if has_value(dice_observation):
            self.dice_observation_sequence = dice_observation.sequence
        self.board_paused = board_paused
        self.board_preview_running = board_preview_running
        self.dice_paused = dice_paused

    def close(self):
        """Stop sequencing and release every pending or prepared game plan."""
        self.sequencing_active = False
        self.view.stop_winner_announcement()
        self.cancel_queued_piece_moves()
        self.game_planning.discard_piece_plans()
        self.game_planning.discard_next_dice_plan()

    def update_recognition_activity(self):
        """Keep recognition active only while a game phase needs new observations."""
        board_recognition_needed = False
        dice_recognition_needed = False
        if not self.board_paused and not self.sender.motion_stop_reason:
            if (not self.sequencing_active
                    or (self.state in (State.fixing_pieces, State.resetting_game) and not self.piece_correction_active)):
                # Idle board observations keep Initialize and Update Model usable.
                board_recognition_needed = True
            elif self.state is State.not_initialized:
                board_recognition_needed = True
            elif self.state is State.rolling_dice:
                if has_no_value(self.operation_result_counter_before_roll):
                    dice_recognition_needed = True
                else:  # Prepare all piece-move outcomes once while the dice task executes.
                    board_recognition_needed = not self.game_planning.piece_plans_by_dice_value
            elif self.state is State.checking_dice:
                if has_no_value(self.dice_value):
                    dice_recognition_needed = True
                else:  # Field verification needs the board after the dice value is confirmed.
                    board_recognition_needed = True
            elif self.state is State.moving_piece:
                if self.awaiting_piece_move_result:
                    dice_recognition_needed = bool(self.game_planning.selected_piece_plan_id) and has_no_value(self.game_planning.dice_roll_plan)
                else:  # Verify fields immediately before submitting the prepared movement.
                    board_recognition_needed = True
            elif self.state in (State.fixing_pieces, State.resetting_game) and self.piece_correction_active:
                board_recognition_needed = (
                    self.initial_homing_complete and not self.awaiting_piece_move_result
                    and (has_no_value(self.active_piece_batch)
                         or has_no_value(self.active_piece_batch.plan_future)))
        self.view.set_recognition_activity(
            board_recognition_needed and not self.board_paused,
            dice_recognition_needed and not self.board_paused and not self.dice_paused)

    def synchronize_motion_safety(self):
        """Stop game sequencing on a robot-side trip; reset leaves restart to the user."""
        if self.sender.motion_stop_reason:
            if self.last_handled_motion_stop_counter != self.sender.motion_stop_counter:
                self.last_handled_motion_stop_counter = self.sender.motion_stop_counter
                self.sequencing_active = False
                self.view.stop_winner_announcement()
                self.completed_turn_before_winner_announcement = False
                self.selected_game_moves = None
                self.dice_value = None
                self.operation_result_counter_before_roll = None
                self.operation_result_counter_before_move = None
                self.operation_result_counter_before_homing = None
                self.initial_homing_complete = False
                self.set_state(State.not_initialized)
                self.restore_idle_controls(self.sender.motion_safety_block_reason())
                self.awaiting_motion_safety_reset = True
            self.view.set_game_controls_enabled(False)
        elif self.awaiting_motion_safety_reset:
            self.awaiting_motion_safety_reset = False
            self.view.set_game_controls_enabled(True)
            self.view.show_status_message("Motion stop reset. Choose Initialize to restart the game.")

    def set_current_player(self, color):
        self.current_player = color
        self.view.show_current_player(color)

    def set_state(self, state, *, rolling_dice_again=False):
        state_changed = self.state is not state
        self.state = state
        self.view.show_game_state(
            state, state_changed=state_changed, rolling_dice_again=rolling_dice_again,
            selected_move_count=len(self.selected_game_moves or ()))

    def update_model_from_observation(self):
        """Replace the model using field assignments in the currently displayed snapshot."""
        model_updated = False
        if (not self.piece_correction_active
                and (self.state not in (State.rolling_dice, State.checking_dice, State.moving_piece)
                     or not self.sequencing_active)):
            observed_fields_by_color = self.assign_observed_pieces_to_fields()
            if has_value(observed_fields_by_color):
                invalid_piece_count_messages = []
                for color, field_indices in observed_fields_by_color.items():
                    observed_piece_count = sum(field >= 0 for field in field_indices)
                    if observed_piece_count not in (0, game_rules.PIECES_PER_COLOR):
                        invalid_piece_count_messages.append(f"{color.capitalize()}: detected {observed_piece_count}")
                if not invalid_piece_count_messages:
                    self.piece_fields_by_color = observed_fields_by_color
                    self.view.refresh_model()
                    participating_players_text = ", ".join(color.capitalize() for color in self.participating_player_colors())
                    self.view.show_status_message(
                        "Model updated. Players with four pieces: " + (participating_players_text or "none")
                        + ". Colors with zero pieces do not play.")
                    model_updated = True
                else:  # A partial color cannot become a participating player.
                    self.view.show_status_message(
                        "Each color must have 0 or 4 pieces. " + "; ".join(invalid_piece_count_messages) + ".")
        else:  # Model updates are blocked while a correction or turn is active.
            self.view.show_status_message("Model targets stay fixed while a game turn is running.")
        return model_updated

    def participating_player_colors(self):
        """Use the initialized model, so missed detections cannot remove a player."""
        return tuple(color for color in game_rules.PLAYER_ORDER
                     if sum(field >= 0 for field in self.piece_fields_by_color[color]) == game_rules.PIECES_PER_COLOR)

    def assign_observed_pieces_to_fields(self):
        """Return a candidate field model without changing the current model."""
        observed_fields_by_color = None
        if (has_value(self.board_observation)
                and helpers.is_timestamp_recent(
                    self.board_observation_received_timestamp, self.max_observation_age_seconds)):
            pieces = [piece for piece in self.board_observation.pieces if piece.color in self.piece_fields_by_color]
            if all(sum(piece.color == color for piece in pieces) <= game_rules.PIECES_PER_COLOR
                   for color in self.piece_fields_by_color):
                if all(helpers.is_finite_vector(piece.board_position, 3) for piece in pieces):
                    observed_fields_by_color = {color: [] for color in self.piece_fields_by_color}
                    if pieces:
                        observed_piece_positions_xy = numpy.asarray([piece.board_position[:2] for piece in pieces])
                        field_distances = numpy.linalg.norm(
                            observed_piece_positions_xy[:, None, :] - self.field_positions[None, :, :2], axis=2)
                        piece_indices, assigned_field_indices = scipy.optimize.linear_sum_assignment(field_distances)
                        for piece_index, field_index in zip(piece_indices, assigned_field_indices):
                            observed_fields_by_color[pieces[piece_index].color].append(int(field_index))
                    for color, field_indices in observed_fields_by_color.items():
                        observed_fields_by_color[color] = sorted(field_indices) + [-1] * (game_rules.PIECES_PER_COLOR - len(field_indices))
                else:  # Field assignment needs measured board coordinates for every observed piece.
                    self.view.show_status_message("Waiting for measured piece positions. Keep the ArUco markers visible.")
            else:  # An extra detection makes the candidate model unreliable.
                self.view.show_status_message("Waiting to observe at most four pieces of each color.")
        else:  # Field assignment needs a fresh analyzed frame.
            self.view.show_status_message("Waiting for a fresh board observation.")
        return observed_fields_by_color

    def initialize(self):
        motion_block_reason = self.sender.motion_safety_block_reason()
        if not motion_block_reason and not self.piece_correction_active and not self.awaiting_piece_move_result:
            if (self.state not in (State.rolling_dice, State.checking_dice, State.moving_piece)
                    or not self.sequencing_active):
                if not self.board_paused:
                    if has_value(self.board_observation) and self.board_observation.has_board_pose:
                        if self.update_model_from_observation():
                            if any(field >= 0 for field_indices in self.piece_fields_by_color.values() for field in field_indices):
                                if has_no_value(self.sender.pending_operation_future):
                                    if has_value(robot.tilt_ranges.tilt_range_tables) or has_value(self.sender.tilt_range_tables_future):
                                        self.set_current_player(None)
                                        self.dice_value = None
                                        self.use_existing_dice_value = False
                                        self.finished_player_colors.clear()
                                        self.completed_turn_before_winner_announcement = False
                                        self.view.stop_winner_announcement()
                                        self.operation_result_counter_before_roll = None
                                        self.sequencing_active = False
                                        all_pieces_in_home_areas = all(
                                            field_index < 0 or field_index in game_rules.HOME_FIELDS[color]
                                            for color, field_indices in self.piece_fields_by_color.items()
                                            for field_index in field_indices)
                                        if all_pieces_in_home_areas:
                                            self.start_piece_correction()
                                        else:  # Offer a reset when at least one piece is outside its own home area.
                                            if self.view.ask_reset_game():
                                                self.start_game_reset()
                                            else:  # Keep the observed game positions and center them as usual.
                                                self.start_piece_correction()
                                    else:  # No tilt tables or pending tilt-table request are available.
                                        self.view.show_status_message(self.sender.ros_initialization_error or self.sender.tilt_table_status_message)
                                else:  # Wait for the current robot request before initializing.
                                    self.view.show_status_message("Wait for the current robot request before initializing.")
                            else:  # Initialization needs at least one complete participating color.
                                self.view.show_status_message("Initialization needs at least one color with four observed pieces.")
                    else:  # Initialization needs an observed board pose.
                        self.view.show_status_message("Initialization needs a board pose. Keep the ArUco markers visible.")
                else:  # Resume the preview before initializing.
                    self.view.show_status_message("Resume the board preview before initializing.")
            else:  # Wait for the active turn to finish before initializing.
                self.view.show_status_message("Wait for the current turn to finish before initializing.")
        else:  # A latched stop or unavailable protection prevents game initialization.
            if motion_block_reason:
                self.view.show_status_message(motion_block_reason)

    def start_game_reset(self):
        self.start_piece_correction()
        self.set_state(State.resetting_game)

    def restart_finished_game(self):
        motion_block_reason = self.sender.motion_safety_block_reason()
        if not self.board_paused and not motion_block_reason:
            if has_no_value(self.sender.pending_operation_future):
                self.set_current_player(None)
                self.dice_value = None
                self.use_existing_dice_value = False
                self.finished_player_colors.clear()
                self.completed_turn_before_winner_announcement = False
                self.operation_result_counter_before_roll = None
                self.start_game_reset()
                self.view.show_status_message("Starting a new game: returning all pieces to their home areas.")
            else:  # Finish the current robot request before resetting the board.
                self.view.show_status_message("Game over. Waiting for the current robot request before restarting.")
        else:  # Resume only when the preview and motion protection allow movement.
            self.view.show_status_message(motion_block_reason or "Game over. Resume the preview to start a new game.")

    def home_piece_targets(self, observed_pieces, pending_targets):
        """Preserve home occupants and assign the remaining pieces to free home slots."""
        if has_no_value(pending_targets):
            home_targets = []
            for color, field_indices in self.piece_fields_by_color.items():
                occupied_home_fields = set(field_indices) & set(game_rules.HOME_FIELDS[color])
                piece_indices = [index for index, field_index in enumerate(field_indices)
                                 if field_index >= 0 and field_index not in occupied_home_fields]
                free_home_fields = [field_index for field_index in game_rules.HOME_FIELDS[color]
                                    if field_index not in occupied_home_fields]
                if piece_indices:
                    observed_positions_xy = numpy.asarray(
                        [observed_pieces[color, index].board_position[:2] for index in piece_indices])
                    target_positions_xy = self.field_positions[free_home_fields, :2]
                    distances = numpy.linalg.norm(
                        observed_positions_xy[:, None, :] - target_positions_xy[None, :, :], axis=2)
                    assigned_piece_indices, assigned_target_indices = scipy.optimize.linear_sum_assignment(distances)
                    for piece_index, target_index in zip(assigned_piece_indices, assigned_target_indices):
                        target = (color, piece_indices[piece_index], free_home_fields[target_index])
                        home_targets.append(target)
                        self.view.append_service_message(
                            f"Queued {color.capitalize()} #{target[1] + 1} for home field {target[2]}.")
        else:  # Remove placements confirmed by execution; final centering verifies their physical positions.
            home_targets = [target for target in pending_targets
                            if self.piece_fields_by_color[target[0]][target[1]] != target[2]]
        return home_targets

    def finish_game_reset(self):
        self.start_piece_correction()
        self.awaiting_first_roll_after_reset = True
        # Each reset batch already returns home, including the final batch.
        self.initial_homing_complete = True

    def cancel_queued_piece_moves(self):
        try:
            self.cancel_piece_batch_plan()
        except Exception as error:
            self.view.append_service_message(f"Cancelling queued piece planning failed: {error}")
        self.pending_piece_targets = None
        self.single_piece_retry_targets.clear()
        self.active_piece_batch = None

    def cancel_piece_batch_plan(self):
        if has_value(self.active_piece_batch):
            piece_batch = self.active_piece_batch
            if has_value(piece_batch.plan_future):
                self.sender.cancel_piece_plan(piece_batch.plan_future)
                piece_batch.plan_future = None
            if has_value(piece_batch.plan_id):
                self.sender.discard_plans(plan_ids=(piece_batch.plan_id,))
                piece_batch.plan_id = None

    def start_piece_correction(self, *, completed_turn=False):
        self.cancel_queued_piece_moves()
        self.awaiting_first_roll_after_reset = False
        self.selected_game_moves = None
        self.game_planning.discard_piece_plans()
        if not completed_turn:
            self.game_planning.discard_next_dice_plan()
        self.set_state(State.fixing_pieces)
        self.piece_correction_active = True
        self.completed_turn_before_piece_correction = completed_turn
        self.awaiting_piece_move_result = False
        # A completed game move has already returned the arm home.
        self.initial_homing_complete = completed_turn
        self.operation_result_counter_before_homing = None
        self.last_checked_observation_sequence = self.observation_sequence
        self.board_observation_cutoff_timestamp = time.monotonic()
        self.view.set_game_controls_enabled(False)
        self.sequencing_active = True
        self.view.show_status_message("Waiting for a fresh board observation.")

    def resume_current_turn(self):
        self.selected_game_moves = None
        self.game_planning.discard_piece_plans()
        self.game_planning.discard_next_dice_plan()
        self.piece_correction_active = False
        self.awaiting_piece_move_result = False
        self.view.set_game_controls_enabled(False)
        self.set_state(State.checking_dice)
        self.sequencing_active = True
        self.view.show_status_message(f"Continuing {self.current_player.capitalize()}'s turn with dice value {self.dice_value}.")

    def restore_idle_controls(self, message):
        self.view.stop_activity_recordings()
        self.cancel_queued_piece_moves()
        self.awaiting_first_roll_after_reset = False
        self.game_planning.discard_piece_plans()
        self.game_planning.discard_next_dice_plan()
        self.piece_correction_active = False
        self.completed_turn_before_piece_correction = False
        self.awaiting_piece_move_result = False
        self.view.set_game_controls_enabled(True)
        self.view.show_status_message(message)
        logging.info("%s", message)

    def select_first_player(self):
        player_colors = [color for color in self.participating_player_colors()
                         if color not in self.finished_player_colors]
        self.set_current_player(self.view.ask_first_player(player_colors))
        if has_value(self.current_player):
            dice_choice = self.view.ask_first_dice_roll()
            if dice_choice in ("roll", "current"):
                self.use_existing_dice_value = dice_choice == "current"
                self.dice_value = None
                self.operation_result_counter_before_roll = None
                self.view.set_game_controls_enabled(False)
                if self.use_existing_dice_value:
                    self.dice_observation_cutoff_timestamp = time.monotonic()
                    self.last_checked_dice_sequence = -1
                    self.view.reset_dice_tracking()
                    self.set_state(State.checking_dice)
                    self.view.show_status_message("Reading the current dice without rolling.")
                else:  # Start with a new dice roll.
                    self.set_state(State.rolling_dice)
                    self.view.show_status_message(f"Finding dice for {self.current_player.capitalize()}.")
            else:  # The first-roll dialog was cancelled.
                self.set_current_player(None)
                self.view.show_status_message("Game start cancelled.")

    def tick_state_machine(self):
        self.update_recognition_activity()
        if self.sender.motion_stop_reason:
            self.synchronize_motion_safety()
        elif self.board_preview_running:
            try:
                if self.state is State.not_initialized:
                    if (has_value(robot.tilt_ranges.tilt_range_tables)
                            and helpers.is_timestamp_recent(
                                self.board_observation_received_timestamp, self.max_observation_age_seconds)):
                        self.initialize()
                elif self.state in (State.fixing_pieces, State.resetting_game) and self.piece_correction_active:
                    self.handle_queued_piece_moves()
                elif self.state is State.rolling_dice:
                    self.handle_rolling_dice()
                elif self.state is State.checking_dice:
                    self.handle_checking_dice()
                elif self.state is State.moving_piece:
                    self.handle_moving_piece()
                elif self.state is State.game_over:
                    self.restart_finished_game()
            except (OSError, ValueError, RuntimeError) as error:
                self.sequencing_active = False
                self.restore_idle_controls(f"Stopped: {error}")
            finally:
                self.update_recognition_activity()
        else:  # The preview has stopped; stop the game timer and restore controls.
            self.sequencing_active = False
            self.restore_idle_controls(self.view.current_status_message())
            self.update_recognition_activity()

    def has_fresh_dice_observation(self):
        return (not self.board_paused and not self.dice_paused
                and has_value(self.dice_observation)
                and helpers.is_timestamp_recent(
                    self.dice_observation.received_timestamp, self.max_observation_age_seconds))

    def prepare_next_dice_roll(self):
        if has_value(self.game_planning.dice_roll_plan):
            self.game_planning.update_dice_plan_status()
        elif self.game_planning.selected_piece_plan_id:
            player = self.current_player if self.dice_value == 6 else self.next_player()
            dice_plan_requested = False
            try:
                if self.has_fresh_dice_observation():
                    dice_position = self.view.observed_dice_position()
                    if has_value(dice_position):
                        self.game_planning.request_dice_plan(dice_position, planned_in_advance=True, player=player)
                        dice_plan_requested = True
            except Exception as error:
                self.game_planning.dice_roll_plan = robot.game_planning.DiceRollPlan(
                    planned_in_advance=True, planning_result_processed=True,
                    planning_error=str(error), player=player)
                self.view.append_service_message(f"Planning next dice roll failed: {error}. Will plan when rolling.", player=player)
            else:  # Report a request only when a fresh dice position allowed it to be submitted.
                if dice_plan_requested:
                    self.view.append_service_message("Planning next dice roll while moving the piece.", player=player)

    def handle_rolling_dice(self):
        if has_value(self.operation_result_counter_before_roll):  # Dice-roll execution has been requested; wait for its result.
            self.game_planning.report_completed_piece_plans()
            if (has_no_value(self.sender.pending_operation_future)
                    and self.sender.operation_result_counter > self.operation_result_counter_before_roll):
                result = self.sender.last_operation_result
                if has_no_value(result) or result.success is not True:
                    raise RuntimeError(result.message if has_value(result) else "No dice-roll result received.")
                self.view.record_completion_event("dice_roll_completed", result, description="Dice-roll operation completed.")
                self.view.reset_dice_tracking()
                self.dice_observation_cutoff_timestamp = time.monotonic()
                self.last_checked_dice_sequence = self.dice_observation_sequence
                self.set_state(State.checking_dice)
                self.view.show_status_message("Waiting to detect 1 to 6 dice pips.")
            else:  # The dice-roll operation has not produced a new result yet.
                self.view.show_status_message("Waiting for the robot to finish.")
                if not self.game_planning.piece_plans_by_dice_value and self.prepare_piece_moves():
                    # Prepare all outcomes from home while the dice task executes.
                    for dice_value in self.game_planning.piece_plans_by_dice_value:
                        self.game_planning.request_piece_move_plan(
                            dice_value, use_home_start_state=self.state is State.rolling_dice)
        else:  # Prepare and request the dice roll.
            if has_no_value(self.sender.pending_operation_future):
                if self.has_fresh_dice_observation():
                    dice_position = self.view.observed_dice_position()
                    if has_value(dice_position):
                        plan_response = self.game_planning.get_dice_roll_plan(dice_position, player=self.current_player)
                        if has_value(plan_response):
                            operation_result_counter = self.sender.operation_result_counter
                            message = self.sender.execute_dice_plan(plan_response.plan_id)
                            if has_no_value(self.sender.pending_operation_future):
                                raise RuntimeError(message)
                            self.game_planning.dice_roll_plan = None
                            self.operation_result_counter_before_roll = operation_result_counter
                            self.view.reset_dice_tracking()
                            self.view.show_status_message(message)
                    else:  # The dice position cannot be measured yet.
                        self.view.show_status_message("Waiting to locate the dice inside the bowl.")
                else:  # Wait for a live, unpaused dice view.
                    self.view.show_status_message("Waiting for a live, unpaused dice view.")
            else:  # Another robot operation is still pending.
                self.view.show_status_message("Waiting for the current robot request.")

    def handle_checking_dice(self):
        if has_no_value(self.dice_value):  # Accept the shared detector's count after its unchanged interval.
            if (self.has_fresh_dice_observation()
                    and self.dice_observation.received_timestamp > self.dice_observation_cutoff_timestamp):
                if self.dice_observation.sequence > self.last_checked_dice_sequence:
                    self.last_checked_dice_sequence = self.dice_observation.sequence
                    dice_value = self.dice_observation.dice_value
                    if has_value(dice_value) and 1 <= dice_value <= 6:
                        self.dice_value = dice_value
                        self.view.show_dice_value(dice_value)
                    else:  # The pip count is invalid or has not stayed unchanged for the required interval.
                        self.view.show_status_message("Waiting for a stable dice count.")
            else:  # Wait for a dice observation newer than the cutoff.
                self.view.show_status_message("Waiting for a fresh dice observation.")

        if has_value(self.dice_value):
            self.game_planning.retain_piece_plan_for_dice_value(self.dice_value)

        if has_value(self.dice_value) and self.verify_piece_fields_before_move():  # Verify fields, then select the plan.
            if self.game_planning.piece_plans_by_dice_value:
                piece_moves_prepared = True
            else:  # Prepare the selected move if no plans were ready during rolling.
                piece_moves_prepared = self.prepare_piece_moves(dice_values=(self.dice_value,))
                if piece_moves_prepared:
                    self.game_planning.request_piece_move_plan(
                        self.dice_value, use_home_start_state=self.state is State.rolling_dice)

            if piece_moves_prepared:
                self.game_planning.report_completed_piece_plans(required_dice_value=self.dice_value)
                piece_plan = self.game_planning.piece_plans_by_dice_value[self.dice_value]
                if has_value(piece_plan.preparation_error):
                    raise RuntimeError(
                        f"Cannot prepare piece moves for roll {self.dice_value}: {piece_plan.preparation_error}")
                if piece_plan.game_moves:
                    plan_future = piece_plan.plan_future
                    if plan_future.done():
                        try:
                            plan_response = plan_future.result()
                        except Exception as error:
                            plan_response = None
                            planning_error = str(error)
                        else:  # The planning future completed without raising an exception.
                            planning_error = plan_response.message if has_value(plan_response) else "No planning response received."
                        if has_value(plan_response) and plan_response.success and plan_response.plan_id:
                            piece_plan.plan_future = None
                            self.use_existing_dice_value = False
                            self.selected_game_moves = list(piece_plan.game_moves)
                            self.game_planning.selected_piece_plan_id = plan_response.plan_id
                            self.board_observation_cutoff_timestamp = time.monotonic()
                            self.last_checked_observation_sequence = self.observation_sequence
                            self.set_state(State.moving_piece)
                            message = f"{self.current_player.capitalize()} rolled {self.dice_value}."
                            self.view.show_status_message(message)
                            logging.info("%s", message)
                        else:  # The selected planning request failed or returned no usable plan.
                            raise RuntimeError(
                                f"{piece_plan.description}: planning failed for roll {self.dice_value}: "
                                f"{planning_error}")
                    else:  # The selected piece plan is still being calculated.
                        if helpers.has_timed_out(piece_plan.planning_deadline_timestamp):
                            raise RuntimeError(f"{piece_plan.description}: planning timed out for roll {self.dice_value}.")
                        self.view.show_status_message(f"Rolled {self.dice_value}; waiting for its prepared plan.")
                else:  # This roll has no legal move; finish the turn without moving the robot.
                    self.view.append_service_message(f"{self.current_player.capitalize()} rolled {self.dice_value}; no legal move.")
                    self.use_existing_dice_value = False
                    self.finish_turn()

    def winning_player(self):
        return next((color for color, field_indices in self.piece_fields_by_color.items()
                     if color not in self.finished_player_colors and len(field_indices) == game_rules.PIECES_PER_COLOR
                     and all(field in game_rules.FINISH_FIELDS[color] for field in field_indices)), None)

    def declare_winner(self, color, *, completed_turn=False):
        self.finished_player_colors.add(color)
        self.completed_turn_before_winner_announcement |= completed_turn
        self.sequencing_active = False
        self.view.set_game_controls_enabled(False)
        self.view.show_status_message(f"{color.capitalize()} has won!")
        self.view.announce_winner(color)

    def finish_winner_announcement(self):
        winner = self.winning_player()
        if has_value(winner):
            self.declare_winner(winner)
        else:  # Every newly finished player has received their announcement.
            completed_turn = self.completed_turn_before_winner_announcement
            self.completed_turn_before_winner_announcement = False
            remaining_player_colors = set(self.participating_player_colors()) - self.finished_player_colors
            if len(remaining_player_colors) <= 1:
                self.set_state(State.game_over)
                self.restore_idle_controls("Game over. Starting a new game automatically.")
                self.view.show_game_over()
                self.sequencing_active = True
            elif has_no_value(self.current_player):
                self.restore_idle_controls("Pieces are centered. Choose the first player.")
                self.select_first_player()
                if has_value(self.current_player):
                    self.sequencing_active = True
            elif completed_turn or self.current_player in self.finished_player_colors:
                self.finish_turn()
                self.sequencing_active = True
            else:  # Board recovery keeps an unfinished player's current dice value.
                self.set_current_player(self.current_player)
                self.view.show_dice_border(self.dice_value)
                self.resume_current_turn()

    def next_player(self):
        participating_player_colors = self.participating_player_colors()
        current_player_index = participating_player_colors.index(self.current_player)
        next_player_colors = (participating_player_colors[current_player_index + 1:]
                              + participating_player_colors[:current_player_index + 1])
        player = next((color for color in next_player_colors if color not in self.finished_player_colors), None)
        return player

    def finish_turn(self):
        roll_again_after_six = self.dice_value == 6 and self.current_player not in self.finished_player_colors
        if roll_again_after_six:
            message = f"{self.current_player.capitalize()} rolled a six and rolls again."
        else:  # Advance past every player who has already finished.
            self.set_current_player(self.next_player())
            message = f"{self.current_player.capitalize()}'s turn."
        self.dice_value = None
        self.operation_result_counter_before_roll = None
        self.selected_game_moves = None
        self.game_planning.discard_piece_plans()
        if has_value(self.game_planning.dice_roll_plan):
            self.game_planning.dice_roll_plan.player = self.current_player
        self.set_state(State.rolling_dice, rolling_dice_again=roll_again_after_six)
        self.view.show_status_message(message)

    def observe_pieces_for_planning(self):
        """Collect a fresh, complete observation matching the modeled board fields."""
        board_observation_received_timestamp = self.board_observation_received_timestamp
        observed_pieces = None
        observed_fields_by_color = None
        if helpers.is_timestamp_recent(board_observation_received_timestamp, self.max_observation_age_seconds):
            observed_fields_by_color = self.assign_observed_pieces_to_fields()
        if (has_value(observed_fields_by_color) and all(
                set(observed_fields_by_color[color]) == set(field_indices)
                for color, field_indices in self.piece_fields_by_color.items())):
            observed_pieces_by_identity = {}
            all_pieces_observed = True
            for color, field_indices in self.piece_fields_by_color.items():
                for index, field in enumerate(field_indices):
                    if field >= 0:
                        piece = self.observed_piece(color, index)
                        if has_value(piece):
                            observed_pieces_by_identity[color, index] = piece
                        else:  # The modeled piece cannot be observed yet.
                            self.view.show_status_message(f"Waiting to observe {color} at field {field}.")
                            all_pieces_observed = False
                            break
                if not all_pieces_observed:
                    break
            if all_pieces_observed:
                observed_pieces = observed_pieces_by_identity
        else:  # During rolling, defer changed-field recovery until the dice value is confirmed.
            self.view.show_status_message("Waiting for a fresh board observation matching the modeled fields to prepare moves.")
        return observed_pieces

    def prepare_piece_moves(self, dice_values=range(1, 7)):
        observed_pieces = self.observe_pieces_for_planning()
        moves_prepared = has_value(observed_pieces)
        if moves_prepared:
            self.game_planning.prepare_piece_moves(
                self.piece_fields_by_color, self.current_player, observed_pieces, dice_values=dice_values)
        return moves_prepared

    def observed_piece(self, color, index):
        known_piece_indices = [piece_index for piece_index, field in enumerate(self.piece_fields_by_color[color]) if field >= 0]
        pieces = [piece for piece in self.board_observation.pieces if piece.color == color]
        matched_piece = None
        if len(pieces) == len(known_piece_indices) and not any(has_no_value(piece.board_position) for piece in pieces):
            observed_piece_positions = numpy.asarray([piece.board_position for piece in pieces], dtype=float)
            if observed_piece_positions.shape == (len(pieces), 3) and numpy.isfinite(observed_piece_positions).all():
                target_field_positions_xy = self.field_positions[
                    [self.piece_fields_by_color[color][piece_index] for piece_index in known_piece_indices], :2]
                distances = numpy.linalg.norm(
                    observed_piece_positions[:, None, :2] - target_field_positions_xy[None, :, :], axis=2)
                piece_indices, target_indices = scipy.optimize.linear_sum_assignment(distances)
                for piece_index, target_index in zip(piece_indices, target_indices):
                    if known_piece_indices[target_index] == index:
                        matched_piece = pieces[piece_index]
                        break
        return matched_piece

    def handle_moving_piece(self):
        if self.awaiting_piece_move_result:  # Apply the move result, then inspect every modeled piece.
            self.prepare_next_dice_roll()
            if (has_no_value(self.sender.pending_operation_future)
                    and self.sender.operation_result_counter > self.operation_result_counter_before_move):
                result = self.sender.last_operation_result
                if has_no_value(result):
                    raise RuntimeError("No piece-move result received.")
                completed_move_count = result.completed_move_count
                if not 0 <= completed_move_count <= len(self.selected_game_moves):
                    raise RuntimeError("The robot returned an invalid completed-move count.")
                # Apply the completed game moves to the modeled board fields.
                for game_move in self.selected_game_moves[:completed_move_count]:
                    self.piece_fields_by_color[game_move.color][game_move.piece_index] = game_move.destination_field_index
                self.awaiting_piece_move_result = False
                self.view.refresh_model()
                if completed_move_count:
                    move_descriptions = [
                        f"{game_move.color.capitalize()} #{game_move.piece_index + 1}: "
                        f"field {game_move.source_field_index} to {game_move.destination_field_index}"
                        for game_move in self.selected_game_moves[:completed_move_count]]
                    self.view.record_completion_event(
                        "piece_move_completed", result, description="; ".join(move_descriptions),
                        piece_count=completed_move_count)
                if result.success is not True:
                    raise RuntimeError(result.message)
                if completed_move_count != len(self.selected_game_moves):
                    raise RuntimeError("The robot did not complete all prepared moves.")
                self.start_piece_correction(completed_turn=True)
        else:  # Verify the board and request the selected move.
            if not self.board_paused:
                board_observation_received_timestamp = self.board_observation_received_timestamp
                if (has_value(board_observation_received_timestamp)
                        and board_observation_received_timestamp > self.board_observation_cutoff_timestamp
                        and helpers.is_timestamp_recent(board_observation_received_timestamp, self.max_observation_age_seconds)
                        and self.observation_sequence > self.last_checked_observation_sequence
                        and has_no_value(self.sender.pending_operation_future)):
                    self.last_checked_observation_sequence = self.observation_sequence
                    if self.verify_piece_fields_before_move():
                        if not self.game_planning.selected_piece_plan_id or not self.selected_game_moves:
                            raise RuntimeError("No prepared move is available for this dice value.")
                        self.operation_result_counter_before_move = self.sender.operation_result_counter
                        message = self.sender.execute_piece_plan(
                            self.game_planning.selected_piece_plan_id,
                            operation_description=self.game_planning.piece_plans_by_dice_value[self.dice_value].description)
                        if has_no_value(self.sender.pending_operation_future):
                            raise RuntimeError(message)
                        self.awaiting_piece_move_result = True
                        self.game_planning.discard_next_dice_plan()
                        self.prepare_next_dice_roll()
                        self.view.show_status_message(message)
            else:  # Resume the preview before moving.
                self.view.show_status_message("Resume the board preview to move.")

    def verify_piece_fields_before_move(self):
        """Verify field assignments without restarting plans for coordinate changes."""
        fields_verified = False
        if (not self.board_paused
                and helpers.is_timestamp_recent(
                    self.board_observation_received_timestamp, self.max_observation_age_seconds)
                and has_no_value(self.sender.pending_operation_future)):
            observed_fields_by_color = self.assign_observed_pieces_to_fields()
            if has_value(observed_fields_by_color):
                piece_count_mismatch_messages = []
                participating_player_colors = self.participating_player_colors()
                for color in self.piece_fields_by_color:
                    observed_piece_count = sum(field >= 0 for field in observed_fields_by_color[color])
                    expected_piece_count = game_rules.PIECES_PER_COLOR if color in participating_player_colors else 0
                    if observed_piece_count != expected_piece_count:
                        piece_count_mismatch_messages.append(
                            f"{color.capitalize()}: detected {observed_piece_count}, expected {expected_piece_count}")
                if not piece_count_mismatch_messages:
                    field_changes = []
                    model_updated_for_own_zones = False
                    for color, field_indices in self.piece_fields_by_color.items():
                        previous_fields = {field for field in field_indices if field >= 0}
                        observed_fields = {field for field in observed_fields_by_color[color] if field >= 0}
                        for own_zone_field_indices in (game_rules.HOME_FIELDS[color], game_rules.FINISH_FIELDS[color]):
                            previous_zone_field_indices = previous_fields.intersection(own_zone_field_indices)
                            observed_zone_field_indices = observed_fields.intersection(own_zone_field_indices)
                            if len(previous_zone_field_indices) == len(observed_zone_field_indices):
                                removed_field_indices = previous_zone_field_indices - observed_zone_field_indices
                                added_field_indices = sorted(observed_zone_field_indices - previous_zone_field_indices)
                                changed_piece_indices = [index for index, field in enumerate(field_indices)
                                                         if field in removed_field_indices]
                                for piece_index, field_index in zip(changed_piece_indices, added_field_indices):
                                    field_indices[piece_index] = field_index
                                    model_updated_for_own_zones = True
                        previous_fields = {field for field in field_indices if field >= 0}
                        if previous_fields != observed_fields:
                            previous_field_text = ", ".join(str(field) for field in sorted(previous_fields - observed_fields))
                            observed_field_text = ", ".join(str(field) for field in sorted(observed_fields - previous_fields))
                            field_changes.append(f"{color.capitalize()}: fields {previous_field_text} → {observed_field_text}.")
                    if model_updated_for_own_zones:
                        self.game_planning.discard_piece_plans()
                        self.selected_game_moves = None
                        self.view.refresh_model()
                    if field_changes:
                        message = "\n".join(field_changes)
                        self.sequencing_active = False
                        self.restore_idle_controls(f"Board fields changed: {message}")
                        board_choice = self.view.ask_changed_board_fields(message)
                        if board_choice == "fix":
                            self.start_piece_correction()
                        elif board_choice == "current":
                            self.piece_fields_by_color = observed_fields_by_color
                            self.view.refresh_model()
                            winner = self.winning_player()
                            if has_value(winner):
                                self.declare_winner(winner)
                            else:  # Continue the current turn using the newly observed fields.
                                self.resume_current_turn()
                    elif model_updated_for_own_zones and self.state is State.moving_piece:
                        self.set_state(State.checking_dice)
                    else:  # The fields match; prepare a new plan if an own-zone relocation invalidated it.
                        fields_verified = True
                else:  # A missing or extra detection cannot establish a changed board assignment.
                    self.view.show_status_message(
                        "Waiting for matching piece counts. " + "; ".join(piece_count_mismatch_messages) + ".")
        else:  # Wait for a live board observation and an idle robot before checking assignments.
            self.view.show_status_message("Waiting for a fresh board observation and an idle robot to verify fields.")
        return fields_verified

    def handle_queued_piece_moves(self):
        motion_block_reason = self.sender.motion_safety_block_reason()
        if motion_block_reason:
            raise RuntimeError(motion_block_reason)
        if self.initial_homing_complete:
            if has_value(self.sender.node):
                if has_value(robot.tilt_ranges.tilt_range_tables):
                    if self.awaiting_piece_move_result:
                        self.handle_piece_batch_execution_result()
                    elif (has_value(self.active_piece_batch)
                          and has_value(self.active_piece_batch.plan_future)):
                        self.handle_piece_batch_planning_result()
                    else:  # Prepare or execute only from a new, complete board observation.
                        observed_pieces = self.fresh_observed_pieces_for_piece_moves()
                        if has_value(observed_pieces):
                            if has_value(self.active_piece_batch) and has_value(self.active_piece_batch.plan_id):
                                self.execute_piece_batch(observed_pieces)
                            else:  # Refresh targets and verify the previous batch before selecting another.
                                self.refresh_queued_piece_targets(observed_pieces)
                elif has_value(self.sender.tilt_range_tables_future):
                    self.view.show_status_message("Waiting for robot tilt ranges before moving pieces.")
                else:  # Tilt ranges cannot be obtained; stop without attempting movement.
                    raise RuntimeError(self.sender.tilt_table_status_message)
            else:  # ROS is unavailable; stop the queue.
                raise RuntimeError(self.sender.ros_initialization_error)
        else:  # Return home so every pickup can be measured in a clear camera frame.
            self.handle_initial_homing()

    def fresh_observed_pieces_for_piece_moves(self):
        observed_pieces = None
        if (not self.board_paused
                and helpers.is_timestamp_recent(
                    self.board_observation_received_timestamp, self.max_observation_age_seconds)
                and self.board_observation_received_timestamp > self.board_observation_cutoff_timestamp
                and self.observation_sequence > self.last_checked_observation_sequence
                and has_no_value(self.sender.pending_operation_future)):
            self.last_checked_observation_sequence = self.observation_sequence
            corrections = self.measure_piece_corrections()
            if has_value(corrections):
                observed_pieces = {
                    (piece.color, self.piece_fields_by_color[piece.color].index(field_index)): piece
                    for _distance_mm, piece, field_index in corrections
                }
        return observed_pieces

    def require_new_piece_move_observation(self):
        self.board_observation_cutoff_timestamp = time.monotonic()
        self.last_checked_observation_sequence = self.observation_sequence

    def refresh_queued_piece_targets(self, observed_pieces):
        if self.state is State.resetting_game:
            self.pending_piece_targets = self.home_piece_targets(observed_pieces, self.pending_piece_targets)
        else:  # Correction keeps displaced pieces and appends newly observed repairs.
            self.pending_piece_targets = self.piece_correction_targets(observed_pieces, self.pending_piece_targets)
        if has_value(self.active_piece_batch):
            piece_batch = self.active_piece_batch
            verified_targets = [target for target in piece_batch.piece_targets
                                if target not in self.pending_piece_targets]
            if verified_targets and self.state is State.fixing_pieces:
                self.record_fixed_pieces(verified_targets, piece_batch.execution_result)
            self.active_piece_batch = None
        if self.pending_piece_targets:
            self.request_next_piece_batch(observed_pieces)
        elif self.state is State.resetting_game:
            self.finish_game_reset()
        else:  # All correction targets have been verified by the fresh observation.
            self.finish_piece_corrections()

    def defer_failed_piece_moves(self, failed_move_index, message):
        piece_targets = self.active_piece_batch.piece_targets
        if 0 <= failed_move_index < len(piece_targets):
            failed_targets = [piece_targets[failed_move_index]]
        else:  # Without an identified failure, retry each batch member individually.
            failed_targets = piece_targets.copy()
        failed_target_set = set(failed_targets)
        self.pending_piece_targets = [target for target in self.pending_piece_targets
                                      if target not in failed_target_set]
        self.pending_piece_targets.extend(failed_targets)
        self.single_piece_retry_targets.update(failed_targets)
        self.active_piece_batch = None
        self.require_new_piece_move_observation()
        operation_description = "Reset" if self.state is State.resetting_game else "Piece correction"
        self.view.show_status_message(
            f"{operation_description} planning failed; moved {len(failed_targets)} piece(s) "
            f"to the back for individual retries. {message}")

    def request_next_piece_batch(self, observed_pieces):
        piece_batch = PieceMoveBatch(piece_targets=[])
        self.active_piece_batch = piece_batch
        for target in self.pending_piece_targets:
            if piece_batch.piece_targets and (
                    target in self.single_piece_retry_targets or len(piece_batch.piece_targets) == 4):
                break
            piece_batch.piece_targets.append(target)
            if target in self.single_piece_retry_targets:
                break
        game_moves = [game_rules.GameMove(
            color=color, piece_index=index, source_field_index=self.piece_fields_by_color[color][index],
            destination_field_index=destination)
            for color, index, destination in piece_batch.piece_targets]
        try:
            piece_plan = self.game_planning.build_piece_plan_option(game_moves, observed_pieces)
        except robot.game_planning.PieceMovePreparationError as error:
            self.defer_failed_piece_moves(error.failed_move_index, str(error))
        else:  # Every move has a complete snapshot; submit one all-or-nothing batch.
            piece_batch.description = piece_plan.description
            piece_batch.piece_positions_at_planning = {
                identity: numpy.asarray(piece.board_position, dtype=float).copy()
                for identity, piece in observed_pieces.items()
            }
            try:
                piece_batch.plan_future = self.sender.submit_piece_plan(
                    piece_plan.move_messages, use_home_start_state=False)
            except (OSError, ValueError, RuntimeError) as error:
                self.defer_failed_piece_moves(-1, str(error))
            else:  # Wait for the complete batch before starting any physical movement.
                piece_batch.planning_deadline_timestamp = time.monotonic() + robot.game_planning.PREPLAN_TIMEOUT_SECONDS
                self.require_new_piece_move_observation()
                operation_description = "Reset" if self.state is State.resetting_game else "Piece correction"
                self.view.show_status_message(
                    f"Planning {operation_description.lower()} of {len(piece_batch.piece_targets)} piece(s): "
                    f"{piece_batch.description}.")

    def handle_piece_batch_planning_result(self):
        piece_batch = self.active_piece_batch
        operation_description = "Reset" if self.state is State.resetting_game else "Piece correction"
        if piece_batch.plan_future.done():
            completed_plan_future, piece_batch.plan_future = piece_batch.plan_future, None
            try:
                plan_result = completed_plan_future.result()
            except Exception as error:
                self.defer_failed_piece_moves(-1, str(error))
            else:  # The response identifies the failed move when planning reached a piece.
                if has_value(plan_result) and plan_result.success:
                    if not plan_result.plan_id:
                        raise RuntimeError(f"{operation_description} planning succeeded without a plan ID.")
                    piece_batch.plan_id = plan_result.plan_id
                else:  # No move from a failed batch has executed.
                    self.defer_failed_piece_moves(
                        getattr(plan_result, "failed_move_index", -1),
                        plan_result.message if has_value(plan_result) else "No piece planning result received.")
        elif helpers.has_timed_out(piece_batch.planning_deadline_timestamp):
            self.cancel_piece_batch_plan()
            self.defer_failed_piece_moves(-1, f"{operation_description} planning timed out.")

    def execute_piece_batch(self, observed_pieces):
        piece_batch = self.active_piece_batch
        positions_unchanged = observed_pieces.keys() == piece_batch.piece_positions_at_planning.keys() and all(
            numpy.linalg.norm(piece.board_position - piece_batch.piece_positions_at_planning[identity]) * 1000
            <= robot.game_planning.PREPLAN_POSITION_TOLERANCE_MM for identity, piece in observed_pieces.items())
        if positions_unchanged:
            self.operation_result_counter_before_move = self.sender.operation_result_counter
            message = self.sender.execute_piece_plan(piece_batch.plan_id, operation_description=piece_batch.description)
            if has_no_value(self.sender.pending_operation_future):
                raise RuntimeError(message)
            piece_batch.plan_id = None
            self.awaiting_piece_move_result = True
            if self.state is State.fixing_pieces:
                self.show_piece_correction_motion(len(piece_batch.piece_targets))
            self.view.show_status_message(message)
        else:  # The board changed during planning; rebuild from the next fresh observation.
            self.cancel_piece_batch_plan()
            self.active_piece_batch = None
            self.require_new_piece_move_observation()
            operation_description = "Reset" if self.state is State.resetting_game else "Piece correction"
            self.view.show_status_message(
                f"Board changed during {operation_description.lower()} planning; planning again from fresh positions.")

    def handle_piece_batch_execution_result(self):
        if (has_no_value(self.sender.pending_operation_future)
                and self.sender.operation_result_counter > self.operation_result_counter_before_move):
            piece_batch = self.active_piece_batch
            result = self.sender.last_operation_result
            if has_no_value(result) or has_no_value(result.success):
                raise RuntimeError(result.message if has_value(result) else "No piece execution result; check the robot.")
            if not 0 <= result.completed_move_count <= len(piece_batch.piece_targets):
                raise RuntimeError("The robot returned an invalid completed-move count.")
            for color, index, destination in piece_batch.piece_targets[:result.completed_move_count]:
                self.piece_fields_by_color[color][index] = destination
                completed_target = self.pending_piece_targets.pop(0)
                # The fresh observation removes completed repairs and retains ineffective ones.
                self.pending_piece_targets.append(completed_target)
            operation_description = "Reset" if self.state is State.resetting_game else "Piece correction"
            if result.completed_move_count:
                self.view.record_completion_event(
                    "piece_move_completed", result, piece_count=result.completed_move_count,
                    description=operation_description + ": " + "; ".join(
                        f"{color.capitalize()} #{index + 1} to field {destination}"
                        for color, index, destination in piece_batch.piece_targets[:result.completed_move_count]))
            if result.success is not True or result.completed_move_count != len(piece_batch.piece_targets):
                raise RuntimeError(f"{operation_description} execution stopped; check the robot. " + result.message)
            piece_batch.execution_result = result
            self.awaiting_piece_move_result = False
            self.require_new_piece_move_observation()
            self.view.show_status_message(f"{operation_description} batch finished; waiting to see every piece again.")

    def handle_initial_homing(self):
        if has_value(self.operation_result_counter_before_homing):
            if (has_no_value(self.sender.pending_operation_future)
                    and self.sender.operation_result_counter > self.operation_result_counter_before_homing):
                result = self.sender.last_operation_result
                if has_no_value(result) or result.success is not True:
                    raise RuntimeError(result.message if has_value(result) else "No Home result received.")
                self.initial_homing_complete = True
                self.board_observation_cutoff_timestamp = time.monotonic()
                self.last_checked_observation_sequence = self.observation_sequence
        else:  # Request initial homing when the sender is idle.
            if has_no_value(self.sender.pending_operation_future):
                operation_result_counter = self.sender.operation_result_counter
                message = self.sender.move_arm_home()
                if has_no_value(self.sender.pending_operation_future):
                    raise RuntimeError(message)
                self.operation_result_counter_before_homing = operation_result_counter
                self.view.show_status_message("Returning arm home.")

    def measure_piece_corrections(self):
        """Return measured corrections, or None while modeled pieces cannot be matched."""
        corrections = []
        piece_observations_valid = True
        fresh_piece_ids = {
            piece_id for piece_id, last_seen_timestamp in self.board_observation.piece_last_seen_timestamps.items()
            if last_seen_timestamp > self.board_observation_cutoff_timestamp
        }
        for color, field_indices in self.piece_fields_by_color.items():
            known_field_indices = [field for field in field_indices if field >= 0]
            pieces = [piece for piece in self.board_observation.pieces if piece.color == color]
            if len(pieces) == len(known_field_indices):
                if pieces:
                    if not all(id(piece) in fresh_piece_ids for piece in pieces):
                        self.view.show_status_message(f"Waiting to see every {color} piece in a new camera frame.")
                        piece_observations_valid = False
                        break
                    if all(has_value(piece.board_position) for piece in pieces):
                        observed_piece_positions = numpy.asarray([piece.board_position for piece in pieces], dtype=float)
                        if (observed_piece_positions.shape == (len(pieces), 3)
                                and numpy.isfinite(observed_piece_positions).all()):
                            target_field_positions_xy = self.field_positions[known_field_indices, :2]
                            distances = numpy.linalg.norm(
                                observed_piece_positions[:, None, :2] - target_field_positions_xy[None, :, :], axis=2)
                            piece_indices, target_indices = scipy.optimize.linear_sum_assignment(distances)
                            for piece_index, target_index in zip(piece_indices, target_indices):
                                corrections.append((float(distances[piece_index, target_index]) * 1000,
                                                    pieces[piece_index], known_field_indices[target_index]))
                        else:  # The measured coordinates have an invalid shape or nonfinite values.
                            self.view.show_status_message("Waiting for valid measured piece positions.")
                            piece_observations_valid = False
                            break
                    else:  # Some observed pieces have no measured coordinates yet.
                        self.view.show_status_message("Waiting for measured piece positions in robot coordinates.")
                        piece_observations_valid = False
                        break
            else:  # Not all modeled pieces of this color were observed.
                self.view.show_status_message(
                    f"Waiting for matching piece counts. {color.capitalize()}: detected {len(pieces)}, "
                    f"expected {len(known_field_indices)}.")
                piece_observations_valid = False
                break
        return corrections if piece_observations_valid else None

    def piece_correction_targets(self, observed_pieces, pending_targets):
        """Keep displaced targets in queue order and append newly discovered corrections."""
        distances_mm_by_target = {}
        for (color, index), piece in observed_pieces.items():
            field_index = self.piece_fields_by_color[color][index]
            distance_mm = float(numpy.linalg.norm(
                piece.board_position[:2] - self.field_positions[field_index, :2])) * 1000
            if distance_mm > FIX_PIECE_THRESHOLD_MM:
                distances_mm_by_target[color, index, field_index] = distance_mm
        correction_targets = [target for target in pending_targets or () if target in distances_mm_by_target]
        for target in sorted(distances_mm_by_target, key=distances_mm_by_target.get, reverse=True):
            if target not in correction_targets:
                correction_targets.append(target)
                color, index, field_index = target
                self.view.append_service_message(
                    f"Queued {color.capitalize()} #{index + 1} at field {field_index} for correction "
                    f"({distances_mm_by_target[target]:.1f} mm off center).")
        return correction_targets

    def show_piece_correction_motion(self, piece_count):
        self.game_planning.discard_next_dice_plan()
        self.view.show_piece_correction_motion(piece_count)

    def record_fixed_pieces(self, verified_targets, operation_result):
        description = "; ".join(f"{color.capitalize()} #{index + 1} at field {field_index}"
                                for color, index, field_index in verified_targets)
        self.view.record_completion_event(
            "pieces_fixed", operation_result, piece_count=len(verified_targets),
            description="Verified centered: " + description)

    def finish_piece_corrections(self):
        self.cancel_queued_piece_moves()
        self.piece_correction_active = False
        completed_turn = self.completed_turn_before_piece_correction
        self.completed_turn_before_piece_correction = False
        winner = self.winning_player()
        if has_value(winner):
            self.declare_winner(winner, completed_turn=completed_turn)
        elif completed_turn:
            self.finish_turn()
        elif self.awaiting_first_roll_after_reset:
            self.awaiting_first_roll_after_reset = False
            participating_player_colors = self.participating_player_colors()
            if not participating_player_colors:
                raise RuntimeError("Cannot start after reset: no participating players.")
            self.set_current_player(random.choice(participating_player_colors))
            self.use_existing_dice_value = False
            self.dice_value = None
            self.operation_result_counter_before_roll = None
            self.set_state(State.rolling_dice)
            self.view.show_status_message(
                f"Reset complete. Randomly selected {self.current_player.capitalize()} to roll first.")
        elif has_value(self.current_player):
            self.resume_current_turn()
        else:  # No existing winner; choose the first player.
            self.restore_idle_controls("Pieces are centered. Choose the first player.")
            self.select_first_player()


