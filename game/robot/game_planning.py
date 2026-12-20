"""Coordinate game planning requests and snapshots independently of the Qt window."""

import dataclasses
import time

import numpy

import game_rules
import helpers
import robot.robot_client
from helpers import has_no_value
from helpers import has_value


PREPLAN_POSITION_TOLERANCE_MM = 3.0
PREPLAN_TIMEOUT_SECONDS = 600.0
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

    def build_turn_piece_plan_option(self, game_moves, observed_pieces, piece_fields_by_color):
        """Retry a captured Red piece via field 44 only when its normal return has no shared tilt."""
        try:
            piece_plan = self.build_piece_plan_option(game_moves, observed_pieces)
        except PieceMovePreparationError as error:
            is_red_capture_return = (
                len(game_moves) == 2 and game_moves[0][0] == "red"
                and game_moves[0][2] in game_rules.MAIN_PATH_FIELDS
                and game_moves[0][3] in game_rules.HOME_FIELDS["red"]
                and game_moves[1][0] != "red" and game_moves[1][3] == game_moves[0][2])
            fallback_home_field = game_rules.RED_CAPTURE_FALLBACK_HOME_FIELD
            if (is_red_capture_return and error.failed_move_index == 0
                    and isinstance(error.__cause__, robot.robot_client.NoCommonTiltError)
                    and game_moves[0][3] != fallback_home_field):
                captured_color, captured_piece_index, captured_source, _destination = game_moves[0]
                captured_piece_return = (captured_color, captured_piece_index, captured_source, fallback_home_field)
                # Check the captured piece's tilt before considering an occupant relocation.
                self.build_piece_plan_option([captured_piece_return], observed_pieces)
                red_piece_fields = piece_fields_by_color["red"]
                if fallback_home_field in red_piece_fields:
                    occupant_index = red_piece_fields.index(fallback_home_field)
                    occupied_fields = {field for field_indices in piece_fields_by_color.values()
                                       for field in field_indices if field >= 0}
                    free_home_fields = [field for field in game_rules.HOME_FIELDS["red"]
                                        if field not in occupied_fields]
                    piece_plan = None
                    relocation_errors = []
                    for home_field in free_home_fields:
                        if has_no_value(piece_plan):
                            relocation = ("red", occupant_index, fallback_home_field, home_field)
                            fallback_game_moves = [relocation, captured_piece_return, game_moves[1]]
                            try:
                                piece_plan = self.build_piece_plan_option(fallback_game_moves, observed_pieces)
                            except PieceMovePreparationError as relocation_error:
                                relocation_errors.append(str(relocation_error))
                    if has_no_value(piece_plan):
                        raise PieceMovePreparationError(
                            "Cannot prepare the Red capture via home field 44: "
                            + ("; ".join(relocation_errors) or "no other home field is free."),
                            failed_move_index=0) from error
                else:  # Field 44 is free, so no additional transfer is necessary.
                    piece_plan = self.build_piece_plan_option(
                        [captured_piece_return, game_moves[1]], observed_pieces)
            else:  # Other failures and already attempted field-44 returns cannot use this fallback.
                raise
        return piece_plan

    def prepare_turn_piece_plan(self, piece_fields_by_color, current_player, dice_value, observed_pieces):
        """Try legal turn choices in priority order, retaining preparation failures for this roll."""
        game_move_options = game_rules.turn_move_options(piece_fields_by_color, current_player, dice_value)
        if game_move_options:
            piece_plan = None
            preparation_errors = []
            for game_moves in game_move_options:
                if has_no_value(piece_plan):
                    try:
                        piece_plan = self.build_turn_piece_plan_option(
                            game_moves, observed_pieces, piece_fields_by_color)
                    except PieceMovePreparationError as error:
                        preparation_errors.append(str(error))
            if has_no_value(piece_plan):
                piece_plan = {"game_moves": [], "move_messages": [],
                              "description": "No legal piece move could be prepared",
                              "preparation_error": "; ".join(preparation_errors)}
        else:  # A genuinely blocked roll has no game move to prepare.
            piece_plan = self.build_piece_plan_option([], observed_pieces)
        return piece_plan

    def request_piece_move_plan(self, dice_value, *, use_home_start_state):
        piece_plan = self.piece_plans_by_dice_value[dice_value]
        move_messages = piece_plan["move_messages"]
        if "preparation_error" in piece_plan:
            self.report_service_message(
                f"Preparing piece moves for dice value {dice_value} failed: {piece_plan['preparation_error']}")
        elif move_messages:
            if has_value(piece_plan.get("plan_future")):
                self.report_service_message(
                    f"Reusing piece planning for dice value {dice_value}: {piece_plan['description']}.")
            else:  # This move sequence has not been submitted for another dice outcome.
                self.report_service_message(
                    f"Planning piece moves for dice value {dice_value}: {piece_plan['description']}.")
                # Identical outcomes share this dictionary, future, deadline, and plan ID.
                piece_plan["plan_future"] = self.sender.submit_piece_plan(
                    move_messages, use_home_start_state=use_home_start_state)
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
                candidate_piece_plan = self.prepare_turn_piece_plan(
                    piece_fields_by_color, current_player, dice_value, observed_pieces)
                matching_piece_plan = next(
                    (piece_plan for piece_plan in piece_plan_options_by_dice_value.values()
                     if piece_plan["game_moves"] == candidate_piece_plan["game_moves"]
                     and piece_plan["move_messages"] == candidate_piece_plan["move_messages"]
                     and piece_plan.get("preparation_error") == candidate_piece_plan.get("preparation_error")), None)
                if has_value(matching_piece_plan):
                    piece_plan_options_by_dice_value[dice_value] = matching_piece_plan
                else:  # Keep a separate plan when either the game moves or ROS inputs differ.
                    piece_plan_options_by_dice_value[dice_value] = candidate_piece_plan
            self.piece_plans_by_dice_value = piece_plan_options_by_dice_value
        return moves_prepared
