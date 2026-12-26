"""Coordinate game planning requests and snapshots independently of the Qt window."""

import dataclasses
import time
import typing

import numpy

import game_rules
import helpers
import robot.tilt_ranges
from helpers import has_no_value
from helpers import has_value

if typing.TYPE_CHECKING:
    import ludo_player.msg
    import ludo_player.srv
    import rclpy.task


PREPLAN_POSITION_TOLERANCE_MM = 3.0
PREPLAN_TIMEOUT_SECONDS = 600.0
DICE_PLAN_TIMEOUT_SECONDS = 120.0


@dataclasses.dataclass
class PiecePlan:
    """Keep prepared moves and mutable planning state shared by matching dice outcomes."""

    game_moves: list[game_rules.GameMove]
    move_messages: "list[ludo_player.msg.PieceMove]"
    description: str
    preparation_error: str | None = None
    plan_future: "rclpy.task.Future | None" = None
    planning_deadline_timestamp: float | None = None
    last_reported_plan_future: "rclpy.task.Future | None" = None


@dataclasses.dataclass
class DiceRollPlan:
    """Keep a dice-position snapshot and the state of its planning request."""

    plan_future: "rclpy.task.Future | None" = None
    dice_position: numpy.ndarray | None = None
    planning_deadline_timestamp: float | None = None
    planned_in_advance: bool = False
    planning_result_processed: bool = False
    player: str | None = None
    plan_response: "ludo_player.srv.RollDicePlan.Response | None" = None
    planning_error: str | None = None


class PieceMovePreparationError(ValueError):
    def __init__(self, message, failed_move_index):
        super().__init__(message)
        self.failed_move_index = failed_move_index


class GamePlanCoordinator:
    """Own prepared plans while the caller controls observations and state transitions."""

    def __init__(self, sender, piece_move_parameters, field_positions,
                 report_service_message, report_status_message):
        self.sender = sender
        self.piece_move_parameters = piece_move_parameters
        self.field_positions = field_positions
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
        piece_plan_futures = {piece_plan.plan_future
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
            selected_plan_future = selected_piece_plan.plan_future
            piece_plan_futures = {piece_plan.plan_future
                                  for piece_plan in self.piece_plans_by_dice_value.values()}
            for plan_future in piece_plan_futures:
                if has_value(plan_future) and plan_future is not selected_plan_future:
                    self.sender.cancel_piece_plan(plan_future)
            self.piece_plans_by_dice_value = {dice_value: selected_piece_plan}

    def discard_next_dice_plan(self, reason=None):
        if has_value(self.dice_roll_plan):
            dice_plan, self.dice_roll_plan = self.dice_roll_plan, None
            plan_future = dice_plan.plan_future
            if has_value(plan_future):
                try:
                    self.sender.cancel_dice_plan(plan_future)
                except Exception as error:
                    self.report_service_message(f"Cancelling dice planning failed: {error}")
            if reason:
                self.report_service_message("Next dice roll: " + reason + "; planning again when rolling.",
                                            player=dice_plan.player)

    def request_dice_plan(self, dice_position, *, planned_in_advance=False, player=None):
        plan_future = self.sender.submit_dice_plan(
            dice_position, use_home_start_state=planned_in_advance)
        self.dice_roll_plan = DiceRollPlan(
            plan_future=plan_future, planned_in_advance=planned_in_advance,
            dice_position=numpy.asarray(dice_position, dtype=float).copy(),
            planning_deadline_timestamp=time.monotonic() + DICE_PLAN_TIMEOUT_SECONDS,
            player=player)

    def update_dice_plan_status(self):
        dice_plan = self.dice_roll_plan
        if has_value(dice_plan) and not dice_plan.planning_result_processed:
            plan_future = dice_plan.plan_future
            planning_finished = False
            try:
                if plan_future.done():
                    plan_response = plan_future.result()
                    if has_no_value(plan_response) or not plan_response.success or not plan_response.plan_id:
                        raise RuntimeError(plan_response.message if has_value(plan_response) else "No planning response received.")
                    dice_plan.plan_response = plan_response
                    planning_finished = True
                elif helpers.has_timed_out(dice_plan.planning_deadline_timestamp):
                    self.sender.cancel_dice_plan(plan_future)
                    raise TimeoutError("Dice planning timed out.")
            except Exception as error:
                dice_plan.planning_error = str(error)
                self.report_service_message(f"Planning dice roll failed: {error}", player=dice_plan.player)
                planning_finished = True
            if planning_finished:
                dice_plan.planning_result_processed = True
                if has_value(dice_plan.plan_response):
                    self.report_service_message(
                        f"Planning dice roll: {dice_plan.plan_response.message}", player=dice_plan.player)

    def get_dice_roll_plan(self, dice_position, *, player):
        """Return a validated planning response, or None while planning."""
        self.update_dice_plan_status()
        dice_plan = self.dice_roll_plan
        if has_value(dice_plan) and has_value(dice_plan.dice_position) and (
                numpy.linalg.norm(numpy.asarray(dice_position) - dice_plan.dice_position) * 1000
                > PREPLAN_POSITION_TOLERANCE_MM):
            self.discard_next_dice_plan("dice position changed after planning")
            dice_plan = None
        if has_value(dice_plan) and dice_plan.planning_result_processed and has_no_value(dice_plan.plan_response):
            if not dice_plan.planned_in_advance:
                raise RuntimeError(dice_plan.planning_error if has_value(dice_plan.planning_error) else "Dice planning failed.")
            self.discard_next_dice_plan()
            dice_plan = None
        if has_value(dice_plan):
            if dice_plan.planning_result_processed:
                plan_response = dice_plan.plan_response
            else:  # The cached plan is still being calculated.
                self.report_status_message("Waiting for the prepared dice plan.")
                plan_response = None
        else:  # No cached dice plan exists; request one.
            self.request_dice_plan(dice_position, player=player)
            plan_response = None
        return plan_response

    def build_piece_plan_option(self, game_moves: list[game_rules.GameMove], observed_pieces) -> PiecePlan:
        """Build ROS messages once for one candidate board-move sequence."""
        predicted_pieces = dict(observed_pieces)
        move_messages = []
        move_descriptions = []
        for game_move in game_moves:
            piece = predicted_pieces[game_move.color, game_move.piece_index]
            description = (f"Move {game_move.color.capitalize()} #{game_move.piece_index + 1} "
                           f"to field {game_move.destination_field_index}")
            try:
                # Board fields become world positions in metres and UI angles in degrees.
                move_arguments = self.piece_move_parameters(piece, field_id=game_move.destination_field_index,
                                                            pieces=list(predicted_pieces.values()))
                # The adapter converts degrees to radians and returns a ROS PieceMove.
                move_message = self.sender.build_piece_move(**move_arguments)
            except ValueError as error:
                raise PieceMovePreparationError(
                    f"{description}: {error}", failed_move_index=len(move_messages)) from error
            move_messages.append(move_message)
            move_descriptions.append(description)
            # The next move observes the predicted placement, without changing camera data.
            predicted_pieces[game_move.color, game_move.piece_index] = dataclasses.replace(
                piece, board_position=self.field_positions[game_move.destination_field_index].copy())
        # Logical moves update the model; message objects go unchanged to the service.
        return PiecePlan(game_moves=game_moves, move_messages=move_messages,
                         description="; then ".join(move_descriptions) or "No legal move")

    def build_turn_piece_plan_option(self, game_moves: list[game_rules.GameMove], observed_pieces,
                                     piece_fields_by_color) -> PiecePlan:
        """Retry a captured Red piece via field 44 only when its normal return has no shared tilt."""
        try:
            piece_plan = self.build_piece_plan_option(game_moves, observed_pieces)
        except PieceMovePreparationError as error:
            is_red_capture_return = (
                len(game_moves) == 2 and game_moves[0].color == "red"
                and game_moves[0].source_field_index in game_rules.MAIN_PATH_FIELDS
                and game_moves[0].destination_field_index in game_rules.HOME_FIELDS["red"]
                and game_moves[1].color != "red"
                and game_moves[1].destination_field_index == game_moves[0].source_field_index)
            fallback_home_field = game_rules.RED_CAPTURE_FALLBACK_HOME_FIELD
            if (is_red_capture_return and error.failed_move_index == 0
                    and isinstance(error.__cause__, robot.tilt_ranges.NoCommonTiltError)
                    and game_moves[0].destination_field_index != fallback_home_field):
                captured_piece_return = dataclasses.replace(game_moves[0], destination_field_index=fallback_home_field)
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
                            relocation = game_rules.GameMove(
                                color="red", piece_index=occupant_index, source_field_index=fallback_home_field,
                                destination_field_index=home_field)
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

    def prepare_turn_piece_plan(self, piece_fields_by_color, current_player, dice_value, observed_pieces) -> PiecePlan:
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
                piece_plan = PiecePlan(game_moves=[], move_messages=[],
                                       description="No legal piece move could be prepared",
                                       preparation_error="; ".join(preparation_errors))
        else:  # A genuinely blocked roll has no game move to prepare.
            piece_plan = self.build_piece_plan_option([], observed_pieces)
        return piece_plan

    def request_piece_move_plan(self, dice_value, *, use_home_start_state):
        piece_plan = self.piece_plans_by_dice_value[dice_value]
        move_messages = piece_plan.move_messages
        if has_value(piece_plan.preparation_error):
            self.report_service_message(
                f"Preparing piece moves for dice value {dice_value} failed: {piece_plan.preparation_error}")
        elif move_messages:
            if has_value(piece_plan.plan_future):
                self.report_service_message(
                    f"Reusing piece planning for dice value {dice_value}: {piece_plan.description}.")
            else:  # This move sequence has not been submitted for another dice outcome.
                self.report_service_message(
                    f"Planning piece moves for dice value {dice_value}: {piece_plan.description}.")
                # Identical outcomes share this plan object, future, deadline, and plan ID.
                piece_plan.plan_future = self.sender.submit_piece_plan(
                    move_messages, use_home_start_state=use_home_start_state)
                piece_plan.planning_deadline_timestamp = time.monotonic() + PREPLAN_TIMEOUT_SECONDS
        else:  # A no-move outcome needs no ROS planning request.
            self.report_service_message(f"No legal move for dice value {dice_value}.")

    def report_completed_piece_plans(self, required_dice_value=None):
        """Log completed piece-planning results."""
        for dice_value, piece_plan in self.piece_plans_by_dice_value.items():
            if has_no_value(required_dice_value) or dice_value == required_dice_value:
                plan_future = piece_plan.plan_future
                if (has_value(plan_future) and plan_future.done()
                        and piece_plan.last_reported_plan_future is not plan_future):
                    piece_plan.last_reported_plan_future = plan_future
                    try:
                        plan_response = plan_future.result()
                    except Exception as error:
                        message = str(error)
                    else:  # The planning future returned without an exception.
                        message = plan_response.message if has_value(plan_response) else "No planning response received."
                    self.report_service_message(
                        f"Planning piece moves for dice value {dice_value}: {piece_plan.description}: {message}")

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
                     if piece_plan.game_moves == candidate_piece_plan.game_moves
                     and piece_plan.move_messages == candidate_piece_plan.move_messages
                     and piece_plan.preparation_error == candidate_piece_plan.preparation_error), None)
                if has_value(matching_piece_plan):
                    piece_plan_options_by_dice_value[dice_value] = matching_piece_plan
                else:  # Keep a separate plan when either the game moves or ROS inputs differ.
                    piece_plan_options_by_dice_value[dice_value] = candidate_piece_plan
            self.piece_plans_by_dice_value = piece_plan_options_by_dice_value
        return moves_prepared
