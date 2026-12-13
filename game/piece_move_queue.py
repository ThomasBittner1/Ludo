"""Plan queued piece moves in batches, with individual retries for failed pieces."""

import collections
import time

import numpy

import helpers
from helpers import has_no_value
from helpers import has_value
import preview_dialog


class PieceMovePreparationError(ValueError):
    def __init__(self, message, failed_move_index):
        super().__init__(message)
        self.failed_move_index = failed_move_index


class PieceMoveQueue:
    def __init__(self, window, *, refresh_targets, on_completed, operation_description,
                 planning_timeout_seconds, position_tolerance_mm, on_execution_started=None,
                 on_targets_verified=None):
        self.window = window
        self.refresh_targets = refresh_targets
        self.on_completed = on_completed
        self.operation_description = operation_description
        self.on_execution_started = on_execution_started
        self.on_targets_verified = on_targets_verified
        self.planning_timeout_seconds = planning_timeout_seconds
        self.position_tolerance_mm = position_tolerance_mm
        self.pending_targets = None
        self.single_move_targets = set()
        self.batch_targets = []
        self.batch_plan = None
        self.plan_future = None
        self.plan_id = None
        self.planning_deadline_timestamp = None
        self.piece_positions_at_planning = None
        self.completed_targets_awaiting_verification = []
        self.last_execution_result = None

    def cancel(self):
        if has_value(self.plan_future):
            self.window.sender.cancel_piece_plan(self.plan_future)
            self.plan_future = None
        if has_value(self.plan_id):
            self.window.sender.discard_plans(plan_ids=(self.plan_id,))
            self.plan_id = None

    def fresh_observed_pieces(self):
        window = self.window
        observed_pieces = None
        if (not window.paused and window.piece_detection_enabled
                and helpers.is_timestamp_recent(
                    window.board_observation_received_timestamp, preview_dialog.MAX_FRAME_AGE_SECONDS)
                and window.board_observation_received_timestamp > window.board_observation_cutoff_timestamp
                and window.observation_sequence > window.last_checked_observation_sequence
                and has_no_value(window.sender.pending_operation_future)):
            window.last_checked_observation_sequence = window.observation_sequence
            corrections = window.measure_piece_corrections()
            if has_value(corrections):
                observed_pieces = {
                    (piece.color, window.piece_fields_by_color[piece.color].index(field_index)): piece
                    for _distance_mm, piece, field_index in corrections
                }
        return observed_pieces

    def require_new_observation(self):
        self.window.board_observation_cutoff_timestamp = time.monotonic()
        self.window.last_checked_observation_sequence = self.window.observation_sequence

    def defer_failed_moves(self, failed_move_index, message):
        if 0 <= failed_move_index < len(self.batch_targets):
            failed_targets = [self.batch_targets[failed_move_index]]
        else:  # Without an identified failure, retry each batch member individually.
            failed_targets = self.batch_targets.copy()
        failed_target_set = set(failed_targets)
        self.pending_targets = collections.deque(
            target for target in self.pending_targets if target not in failed_target_set)
        self.pending_targets.extend(failed_targets)
        self.single_move_targets.update(failed_targets)
        self.batch_targets = []
        self.batch_plan = None
        self.require_new_observation()
        self.window.show_status_message(
            f"{self.operation_description} planning failed; moved {len(failed_targets)} piece(s) "
            f"to the back for individual retries. {message}")

    def request_next_batch(self, observed_pieces):
        self.batch_targets = []
        for target in self.pending_targets:
            if self.batch_targets and (target in self.single_move_targets or len(self.batch_targets) == 4):
                break
            self.batch_targets.append(target)
            if target in self.single_move_targets:
                break
        game_moves = [(color, index, self.window.piece_fields_by_color[color][index], destination)
                      for color, index, destination in self.batch_targets]
        try:
            self.batch_plan = self.window.build_piece_plan_option(game_moves, observed_pieces)
        except PieceMovePreparationError as error:
            self.defer_failed_moves(error.failed_move_index, str(error))
        else:  # Every move has a complete snapshot; submit one all-or-nothing batch.
            self.piece_positions_at_planning = {
                identity: numpy.asarray(piece.board_position, dtype=float).copy()
                for identity, piece in observed_pieces.items()
            }
            try:
                self.plan_future = self.window.sender.submit_piece_plan(
                    self.batch_plan["move_messages"], start_from_home=False)
            except (OSError, ValueError, RuntimeError) as error:
                self.defer_failed_moves(-1, str(error))
            else:  # Wait for the complete batch before starting any physical movement.
                self.planning_deadline_timestamp = time.monotonic() + self.planning_timeout_seconds
                self.require_new_observation()
                self.window.show_status_message(
                    f"Planning {self.operation_description.lower()} of {len(self.batch_targets)} piece(s): "
                    f"{self.batch_plan['description']}.")

    def handle_planning_result(self):
        if self.plan_future.done():
            completed_plan_future, self.plan_future = self.plan_future, None
            try:
                plan_result = completed_plan_future.result()
            except Exception as error:
                self.defer_failed_moves(-1, str(error))
            else:  # The response identifies the failed move when planning reached a piece.
                if has_value(plan_result) and plan_result.success:
                    if not plan_result.plan_id:
                        raise RuntimeError(f"{self.operation_description} planning succeeded without a plan ID.")
                    self.plan_id = plan_result.plan_id
                else:  # No move from a failed batch has executed.
                    self.defer_failed_moves(
                        getattr(plan_result, "failed_move_index", -1),
                        plan_result.message if has_value(plan_result) else "No piece planning result received.")
        elif helpers.has_timed_out(self.planning_deadline_timestamp):
            self.cancel()
            self.defer_failed_moves(-1, f"{self.operation_description} planning timed out.")

    def execute_batch(self, observed_pieces):
        positions_unchanged = observed_pieces.keys() == self.piece_positions_at_planning.keys() and all(
            numpy.linalg.norm(piece.board_position - self.piece_positions_at_planning[identity]) * 1000
            <= self.position_tolerance_mm for identity, piece in observed_pieces.items())
        if positions_unchanged:
            window = self.window
            window.operation_result_counter_before_move = window.sender.operation_result_counter
            message = window.sender.execute_piece_plan(
                self.plan_id, operation_description=self.batch_plan["description"])
            if has_no_value(window.sender.pending_operation_future):
                raise RuntimeError(message)
            self.plan_id = None
            window.awaiting_piece_move_result = True
            if has_value(self.on_execution_started):
                self.on_execution_started(len(self.batch_targets))
            window.show_status_message(message)
        else:  # The board changed during planning; rebuild from the next fresh observation.
            self.cancel()
            self.batch_targets = []
            self.batch_plan = None
            self.require_new_observation()
            self.window.show_status_message(
                f"Board changed during {self.operation_description.lower()} planning; "
                "planning again from fresh positions.")

    def handle_execution_result(self):
        window = self.window
        if (has_no_value(window.sender.pending_operation_future)
                and window.sender.operation_result_counter > window.operation_result_counter_before_move):
            result = window.sender.last_operation_result
            if has_no_value(result) or has_no_value(result.success):
                raise RuntimeError(
                    result.message if has_value(result) else "No piece execution result; check the robot.")
            if not 0 <= result.completed_moves <= len(self.batch_targets):
                raise RuntimeError("The robot returned an invalid completed-move count.")
            for color, index, destination in self.batch_targets[:result.completed_moves]:
                window.piece_fields_by_color[color][index] = destination
                completed_target = self.pending_targets.popleft()
                # The fresh observation removes completed repairs and retains ineffective ones.
                self.pending_targets.append(completed_target)
            if result.completed_moves:
                window.record_completion_event(
                    "piece_move_completed", result, piece_count=result.completed_moves,
                    description=self.operation_description + ": " + "; ".join(
                        f"{color.capitalize()} #{index + 1} to field {destination}"
                        for color, index, destination in self.batch_targets[:result.completed_moves]))
            if result.success is not True or result.completed_moves != len(self.batch_targets):
                raise RuntimeError(f"{self.operation_description} execution stopped; check the robot. " + result.message)
            self.completed_targets_awaiting_verification = self.batch_targets.copy()
            self.last_execution_result = result
            window.awaiting_piece_move_result = False
            self.batch_targets = []
            self.batch_plan = None
            self.require_new_observation()
            window.show_status_message(
                f"{self.operation_description} batch finished; waiting to see every piece again.")

    def report_verified_targets(self):
        if self.completed_targets_awaiting_verification:
            verified_targets = [target for target in self.completed_targets_awaiting_verification
                                if target not in self.pending_targets]
            if verified_targets and has_value(self.on_targets_verified):
                self.on_targets_verified(verified_targets, self.last_execution_result)
            self.completed_targets_awaiting_verification = []
            self.last_execution_result = None

    def tick(self):
        if self.window.awaiting_piece_move_result:
            self.handle_execution_result()
        elif has_value(self.plan_future):
            self.handle_planning_result()
        else:  # Plan or execute only from a new, complete visible board observation.
            observed_pieces = self.fresh_observed_pieces()
            if has_value(observed_pieces):
                if has_value(self.plan_id):
                    self.execute_batch(observed_pieces)
                else:  # Refresh destinations after every batch, including successful but ineffective moves.
                    self.pending_targets = collections.deque(
                        self.refresh_targets(observed_pieces, self.pending_targets))
                    self.report_verified_targets()
                    if self.pending_targets:
                        self.request_next_batch(observed_pieces)
                    else:  # The caller selects the continuation after all targets are resolved.
                        self.on_completed()
