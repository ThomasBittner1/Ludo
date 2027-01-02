# Python imports

- Use simple module imports, such as `import pathlib` and `import iphone_camera`.
- Access classes, functions, and constants through their module, such as `pathlib.Path` and `iphone_camera.IPhoneCamera`.
- Do not import individual names, use wildcard imports, or alias modules.
- PyQt5 exception: import its modules using `from PyQt5 import QtCore`, `from PyQt5 import QtGui`, and `from PyQt5 import QtWidgets`.
- Shared presence-check exception: import `has_value` and `has_no_value` directly using `from helpers import has_value` and `from helpers import has_no_value`. Call them as `has_value(value)` and `has_no_value(value)`.
- Qualify PyQt5 members too: use `QtCore.Qt`, `QtGui.QPainter`, and `QtWidgets.QWidget` instead of importing those names directly.
- Import the other shared checks with `import helpers` and call them as `helpers.is_finite_vector()`, `helpers.is_timestamp_recent()`, and `helpers.has_timed_out()`. Keep board geometry, ROS operations, and UI formatting in their domain modules.
- Don't create unittests unless specifically told to

# Naming

- Use descriptive `snake_case` names that explain the object's meaning and role. Prefer domain names such as `dice_value`, `selected_piece_plan_id`, and `motor_current_update_timer` over ambiguous names such as `value`, `prepared_plan_id`, and `current_timer` when the context could be confused.
- Distinguish board field indices from measured coordinates: use `field_indices` for field numbers and names such as `observed_piece_positions` for coordinates. Name mappings by their contents and keys, such as `piece_fields_by_color` and `piece_plans_by_dice_value`.
- Metres are the default for coordinates and distances, and metres per second for linear velocities. Omit metre unit markers such as `_m` and `_M` from names, including embedded markers. Keep other explicit units such as `_px`, `_mm`, `_d` (degrees), `_r` (radians), and `_seconds`. Use an axis suffix such as `_xy` when only those coordinates are stored.
- Use `_d` for degrees and `_r` for radians throughout names, including embedded unit markers, function names, constants, fields, and configuration keys. Use uppercase `_D` and `_R` in constants.
- Use `_timestamp` for a point in time and `_cutoff_timestamp` for a boundary used to reject older observations. Make the subject explicit, such as `board_observation_cutoff_timestamp` or `candidate_dice_value_first_seen_timestamp`.
- Name Boolean flags for the exact condition they represent. For example, `awaiting_piece_move_result` stays true until the result is handled, while `initial_homing_complete` records completed initialization; it does not track the robot's current position. Use names such as `use_existing_dice_value` for Boolean choices.
- Distinguish observed values, unconfirmed candidates, selected actions, and saved snapshots. Use names such as `candidate_dice_value`, `selected_game_moves`, `piece_positions_at_planning`, and `model_at_planning`.
- Use `_counter` for an incrementing event count and `_counter_before_<action>` for a saved snapshot, such as `operation_result_counter_before_roll`. Keep sequence numbers for ordered camera frames or observations, and use `last_checked_..._sequence` for the last one handled or deliberately skipped.
- Name asynchronous handles with `_future`, outcomes with `_result`, and plan identifiers with `_plan_id`. Include the operation or subject, such as `pending_operation_future`, `last_operation_result`, and `tilt_range_tables_future`. Distinguish a submitted request, a completed future, and a successful result.
- Apply the same naming rules to dictionary keys and parameters. For example, use `planning_deadline_timestamp`, `planning_result_processed`, `last_reported_plan_future`, and `required_dice_value`. A processed or reported result can be a failure; its name must not imply success.
- Name functions for their actual work: distinguish preparing move data, requesting planning, reporting completed plans, and executing movement. A reporting function should not sound as though it starts or changes the plan.
- When renaming, update definitions, references, keyword arguments, dictionary keys, related callers, and documentation together. Avoid introducing aliases for old names or shadowing an existing local with a new name. Limit changes in related files to the references needed for the rename.

# Control flow and messages

- Prefer explicit `if`/`elif`/`else` branches and nested decisions over guard clauses that return or continue early. Show preparation, request submission, waiting, and result handling as clear phases. In event handlers, a waiting branch should reach the end of the function so the next timer tick can retry.
- In paired branches, put the expected or successful case in `if` and the missing, waiting, or failure case in `else`. Prefer presence and equality checks, such as `has_value(piece)` and `value == expected`, when they express that normal case. Update branch comments when swapping the branches. This is a readability preference, not a ban on negative conditions: keep a mismatch check when it directly reports an error, and keep absence checks when absence means readiness (for example, no pending operation). Do not add empty branches merely to avoid `not` or `!=`.
- Return computed results at the end of a function or its explicit alternative branches. Keep exceptions for invalid inputs and failed operations; they do not need extra nesting just to avoid raising early. Extract a small, clearly named helper when a measurement loop or operation phase would otherwise make the main flow difficult to follow.
- Put a short inline comment on every `else:` line, including `try`/`except`/`else`, describing the condition or action represented by that branch.
- In `game/game.py`, use `show_status_message()` for the bottom status bar and `append_service_message()` for log-only messages. Let the shared formatter add the current state; do not write state prefixes at call sites. Preserve the single status-to-log signal path, duplicate suppression, timestamps, and player labels so a status update produces one log entry with one state prefix.

# ROS interfaces

- Do not add comments to `.msg` or `.srv` files. Use descriptive field names that explain their purpose and include units where relevant.

# Board design scripts

- Do not modify `game/setup/old_colors_design_board.py` unless explicitly instructed by the user.

# readme files
- Don't modify the README.md file, unless explicitly instructed.