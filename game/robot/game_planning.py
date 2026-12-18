"""Coordinate game planning requests and snapshots independently of the Qt window."""

import dataclasses
import time

import numpy

import game_rules
import helpers
from helpers import has_no_value
from helpers import has_value


PREPLAN_POSITION_TOLERANCE_MM = 3.0
PREPLAN_TIMEOUT_SECONDS = 600.0
PIECE_PLAN_MAX_RETRIES = 10
PIECE_PLAN_RETRY_DELAY_SECONDS = 0.3
DICE_PLAN_TIMEOUT_SECONDS = 120.0


class PieceMovePreparationError(ValueError):
    def __init__(self, message, failed_move_index):
        super().__init__(message)
        self.failed_move_index = failed_move_index


class GamePlanCoordinator:
    """Own prepared plans while the caller controls observations and state transitions."""

    def __init__(self, sender, piece_move_parameters, field_positions_m,
                 report_service_message, report_status_message):
        self.sender = sender
        self.piece_move_parameters = piece_move_parameters
        self.field_positions_m = field_positions_m
        self.report_service_message = report_service_message
        self.report_status_message = report_status_message
        self.piece_plans_by_dice_value = {}
        self.selected_piece_plan_id = None
        self.dice_roll_plan = None

    def discard_piece_plans(self):
        try:
            self.sender.discard_plans(plan_ids=(self.selected_piece_plan_id,))
        except Exception as error:
            self.report_service_message(f"Discarding the selected piece plan failed: {error}")
        self.selected_piece_plan_id = None
        piece_plan_futures = {piece_plan.get("plan_future")
                              for piece_plan in self.piece_plans_by_dice_value.values()}
        for plan_future in piece_plan_futures:
            if has_value(plan_future):
                try:
                    self.sender.cancel_piece_plan(plan_future)
                except Exception as error:
                    self.report_service_message(f"Cancelling piece planning failed: {error}")
        self.piece_plans_by_dice_value.clear()

    def retain_piece_plan_for_dice_value(self, dice_value):
        """Keep the selected outcome and cancel other unique planning requests."""
        if self.piece_plans_by_dice_value:
            selected_piece_plan = self.piece_plans_by_dice_value[dice_value]
            selected_plan_future = selected_piece_plan.get("plan_future")
            piece_plan_futures = {piece_plan.get("plan_future")
                                  for piece_plan in self.piece_plans_by_dice_value.values()}
            for plan_future in piece_plan_futures:
                if has_value(plan_future) and plan_future is not selected_plan_future:
                    self.sender.cancel_piece_plan(plan_future)
            self.piece_plans_by_dice_value = {dice_value: selected_piece_plan}

    def discard_next_dice_plan(self, reason=None):
        if has_value(self.dice_roll_plan):
            dice_plan, self.dice_roll_plan = self.dice_roll_plan, None
            plan_future = dice_plan.get("plan_future")
            if has_value(plan_future):
                try:
                    self.sender.cancel_dice_plan(plan_future)
                except Exception as error:
                    self.report_service_message(f"Cancelling dice planning failed: {error}")
            if reason:
                self.report_service_message("Next dice roll: " + reason + "; planning again when rolling.",
                                            player=dice_plan.get("player"))

    def request_dice_plan(self, dice_position_m, *, planned_in_advance=False, player=None):
        plan_future = self.sender.submit_dice_plan(
            dice_position_m, use_home_start_state=planned_in_advance)
        self.dice_roll_plan = {
            "plan_future": plan_future,
            "planned_in_advance": planned_in_advance,
            "dice_position_m": numpy.asarray(dice_position_m, dtype=float).copy(),
            "planning_deadline_timestamp": time.monotonic() + DICE_PLAN_TIMEOUT_SECONDS,
            "planning_result_processed": False,
            "player": player,
        }

    def update_dice_plan_status(self):
        dice_plan = self.dice_roll_plan
        if has_value(dice_plan) and not dice_plan["planning_result_processed"]:
            plan_future = dice_plan["plan_future"]
            planning_finished = False
            try:
                if plan_future.done():
                    plan_response = plan_future.result()
                    if has_no_value(plan_response) or not plan_response.success or not plan_response.plan_id:
                        raise RuntimeError(plan_response.message if has_value(plan_response) else "No planning response received.")
                    dice_plan["plan_response"] = plan_response
                    planning_finished = True
                elif helpers.has_timed_out(dice_plan["planning_deadline_timestamp"]):
                    self.sender.cancel_dice_plan(plan_future)
                    raise TimeoutError("Dice planning timed out.")
            except Exception as error:
                dice_plan["error"] = str(error)
                self.report_service_message(f"Planning dice roll failed: {error}", player=dice_plan.get("player"))
                planning_finished = True
            if planning_finished:
                dice_plan["planning_result_processed"] = True
                if "plan_response" in dice_plan:
                    self.report_service_message(
                        f"Planning dice roll: {dice_plan['plan_response'].message}", player=dice_plan.get("player"))

    def get_dice_roll_plan(self, dice_position_m, *, player):
        """Return a validated planning response, or None while planning."""
        self.update_dice_plan_status()
        dice_plan = self.dice_roll_plan
        if has_value(dice_plan) and "dice_position_m" in dice_plan and (
                numpy.linalg.norm(numpy.asarray(dice_position_m) - dice_plan["dice_position_m"]) * 1000
                > PREPLAN_POSITION_TOLERANCE_MM):
            self.discard_next_dice_plan("dice position changed after planning")
            dice_plan = None
        if has_value(dice_plan) and dice_plan["planning_result_processed"] and "plan_response" not in dice_plan:
            if not dice_plan["planned_in_advance"]:
                raise RuntimeError(dice_plan.get("error", "Dice planning failed."))
            self.discard_next_dice_plan()
            dice_plan = None
        if has_value(dice_plan):
            if dice_plan["planning_result_processed"]:
                plan_response = dice_plan["plan_response"]
            else:  # The cached plan is still being calculated.
                self.report_status_message("Waiting for the prepared dice plan.")
                plan_response = None
        else:  # No cached dice plan exists; request one.
            self.request_dice_plan(dice_position_m, player=player)
            plan_response = None
        return plan_response

    def build_piece_plan_option(self, game_moves, observed_pieces):
        """Build ROS messages once for one candidate board-move sequence."""
        predicted_pieces = dict(observed_pieces)
        move_messages = []
        move_descriptions = []
        # Game moves are (color, piece index, source field, destination field) tuples.
        for color, index, _source, destination in game_moves:
            piece = predicted_pieces[color, index]
            description = f"Move {color.capitalize()} #{index + 1} to field {destination}"
            try:
                # Board fields become world positions in metres and UI angles in degrees.
                move_arguments = self.piece_move_parameters(piece, field_id=destination,
                                                            pieces=list(predicted_pieces.values()))
                # The adapter converts degrees to radians and returns a ROS PieceMove.
                move_message = self.sender.build_piece_move(**move_arguments)
            except ValueError as error:
                raise PieceMovePreparationError(
                    f"{description}: {error}", failed_move_index=len(move_messages)) from error
            move_messages.append(move_message)
            move_descriptions.append(description)
            # The next move observes the predicted placement, without changing camera data.
            predicted_pieces[color, index] = dataclasses.replace(
                piece, board_position=self.field_positions_m[destination].copy())
        # Board tuples update the model; message objects go unchanged to the service.
        return {"game_moves": game_moves, "move_messages": move_messages,
                "description": "; then ".join(move_descriptions) or "No legal move"}

    def request_piece_move_plan(self, dice_value, *, use_home_start_state):
        piece_plan = self.piece_plans_by_dice_value[dice_value]
        move_messages = piece_plan["move_messages"]
        if move_messages:
            if has_value(piece_plan.get("plan_future")):
                self.report_service_message(
                    f"Reusing piece planning for dice value {dice_value}: {piece_plan['description']}.")
            else:  # This move sequence has not been submitted for another dice outcome.
                retry_counter = piece_plan.get("planning_retry_counter", 0)
                piece_transfer_radius_multiplier = 0.5 * max(0, PIECE_PLAN_MAX_RETRIES - retry_counter) / PIECE_PLAN_MAX_RETRIES
                self.report_service_message(
                    f"Planning piece moves for dice value {dice_value}: {piece_plan['description']}. "
                    f"Temporary piece collision radius: {piece_transfer_radius_multiplier:.0%} of full radius.")
                # Identical outcomes share this dictionary, future, deadline, and plan ID.
                piece_plan["plan_future"] = self.sender.submit_piece_plan(
                    move_messages, use_home_start_state=use_home_start_state,
                    piece_transfer_radius_multiplier=piece_transfer_radius_multiplier)
                piece_plan["planning_deadline_timestamp"] = time.monotonic() + PREPLAN_TIMEOUT_SECONDS
        else:  # A no-move outcome needs no ROS planning request.
            self.report_service_message(f"No legal move for dice value {dice_value}.")

    def report_completed_piece_plans(self, required_dice_value=None):
        """Log completed piece-planning results."""
        for dice_value, piece_plan in self.piece_plans_by_dice_value.items():
            if has_no_value(required_dice_value) or dice_value == required_dice_value:
                plan_future = piece_plan.get("plan_future")
                if (has_value(plan_future) and plan_future.done()
                        and piece_plan.get("last_reported_plan_future") is not plan_future):
                    piece_plan["last_reported_plan_future"] = plan_future
                    try:
                        plan_response = plan_future.result()
                    except Exception as error:
                        message = str(error)
                    else:  # The planning future returned without an exception.
                        message = plan_response.message if has_value(plan_response) else "No planning response received."
                    self.report_service_message(
                        f"Planning piece moves for dice value {dice_value}: {piece_plan['description']}: {message}")

    def prepare_piece_moves(self, piece_fields_by_color, current_player, observed_pieces, dice_values=range(1, 7)):
        """Prepare unique outcome snapshots before replacing the current candidates."""
        moves_prepared = has_value(observed_pieces)
        if moves_prepared:
            piece_plan_options_by_dice_value = {}
            for dice_value in dice_values:
                game_moves = game_rules.choose_turn_moves(piece_fields_by_color, current_player, dice_value)
                candidate_piece_plan = self.build_piece_plan_option(game_moves, observed_pieces)
                matching_piece_plan = next(
                    (piece_plan for piece_plan in piece_plan_options_by_dice_value.values()
                     if piece_plan["game_moves"] == candidate_piece_plan["game_moves"]
                     and piece_plan["move_messages"] == candidate_piece_plan["move_messages"]), None)
                if has_value(matching_piece_plan):
                    piece_plan_options_by_dice_value[dice_value] = matching_piece_plan
                else:  # Keep a separate plan when either the game moves or ROS inputs differ.
                    piece_plan_options_by_dice_value[dice_value] = candidate_piece_plan
            self.piece_plans_by_dice_value = piece_plan_options_by_dice_value
        return moves_prepared

    def piece_plan_retry_cutoff_timestamp(self, piece_plan, *, dice_value, planning_error):
        """Validate the retry budget and keep its first fresh-observation cutoff."""
        retry_counter = piece_plan.get("planning_retry_counter", 0)
        if retry_counter >= PIECE_PLAN_MAX_RETRIES:
            raise RuntimeError(
                f"{piece_plan['description']}: planning failed for roll {dice_value} "
                f"after {retry_counter} retries: {planning_error}")
        retry_cutoff_timestamp = piece_plan.setdefault(
            "planning_retry_cutoff_timestamp", time.monotonic() + PIECE_PLAN_RETRY_DELAY_SECONDS)
        return retry_cutoff_timestamp

    def retry_piece_move_plan(self, piece_plan, observed_pieces, *, dice_value, planning_error, use_home_start_state):
        """Replace a failed selected plan after the caller supplies a fresh observation."""
        retry_counter = piece_plan.get("planning_retry_counter", 0)
        retry_plan = self.build_piece_plan_option(piece_plan["game_moves"], observed_pieces)
        retry_plan["planning_retry_counter"] = retry_counter + 1
        self.discard_piece_plans()
        self.piece_plans_by_dice_value = {dice_value: retry_plan}
        self.report_service_message(
            f"Retrying piece planning {retry_counter + 1}/{PIECE_PLAN_MAX_RETRIES}: "
            f"{retry_plan['description']}. Previous failure: {planning_error}")
        self.request_piece_move_plan(dice_value, use_home_start_state=use_home_start_state)
