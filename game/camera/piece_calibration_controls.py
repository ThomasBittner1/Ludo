"""Qt controls for editing piece calibration settings and parameter connections."""

import math

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtWidgets

import camera.piece_detection
from helpers import has_value


class SliderRow(QtWidgets.QWidget):
    changed = QtCore.pyqtSignal()
    connection_requested = QtCore.pyqtSignal()

    def __init__(self, spec, parent=None):
        super().__init__(parent)
        self.spec = spec
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(spec.minimum, spec.maximum)
        self.slider.setSingleStep(spec.step)
        self.slider.setPageStep(spec.step * 5)
        self.number = QtWidgets.QLabel()
        self.number.setMinimumWidth(35)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.label = QtWidgets.QLabel(spec.label)
        self.label.setMinimumWidth(220)
        for widget in (self.label, self.slider, self.number):
            widget.installEventFilter(self)
        self.set_parameter_tooltip(spec.tooltip)
        layout.addWidget(self.label)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.number)
        self.slider.valueChanged.connect(self._changed)

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.ContextMenu and watched in (self.label, self.slider, self.number):
            self.show_context_menu(event.globalPos())
            event.accept()
            event_handled = True
        else:  # Leave normal slider and label input with the corresponding widget.
            event_handled = super().eventFilter(watched, event)
        return event_handled

    def contextMenuEvent(self, event):
        self.show_context_menu(event.globalPos())
        event.accept()

    def show_context_menu(self, global_position):
        menu = QtWidgets.QMenu(self)
        edit_connection_action = menu.addAction("Edit connection…")
        selected_action = menu.exec_(global_position)
        menu.deleteLater()
        if selected_action is edit_connection_action:
            self.connection_requested.emit()

    def set_automatic_controlled(self, automatic_controlled):
        self.setEnabled(True)
        self.slider.setEnabled(not automatic_controlled)

    def set_parameter_tooltip(self, description):
        parameter_tooltip = (description + "\n" if description else "") + "Right-click for the parameter menu."
        for widget in (self, self.label, self.slider, self.number):
            widget.setToolTip(parameter_tooltip)

    def _changed(self, value):
        # Mouse dragging can land between the odd blur kernel sizes.
        value = self.spec.minimum + round(
            (value - self.spec.minimum) / self.spec.step
        ) * self.spec.step
        self.slider.blockSignals(True)
        self.slider.setValue(value)
        self.slider.blockSignals(False)
        self.number.setText(f"{self.value():g}")
        self.changed.emit()

    def value(self):
        value = self.slider.value()
        return value / self.spec.scale if self.spec.scale != 1 else value

    def set_value(self, value, *, emit_changed=True):
        signals_were_blocked = self.blockSignals(not emit_changed or self.signalsBlocked())
        self.slider.setValue(round(value * self.spec.scale))
        self.number.setText(f"{self.value():g}")
        self.blockSignals(signals_were_blocked)


def update_automatic_parameter_row(parameter_row, parameter_connection, base_parameter_value, measurements):
    measurement_value = measurements.get(parameter_connection.measurement_name)
    evaluated_parameter_value = parameter_connection.evaluate(measurement_value)
    if evaluated_parameter_value is not None:
        displayed_parameter_value = camera.piece_detection.quantize_parameter_value(evaluated_parameter_value, parameter_row.spec)
        measurement_description = f"Current measurement: {measurement_value:g}."
    else:  # Missing measurements display the saved fallback while keeping the slider locked.
        displayed_parameter_value = base_parameter_value
        measurement_description = "Measurement unavailable; displaying the saved base value."
    parameter_row.set_value(displayed_parameter_value, emit_changed=False)
    input_lower, input_upper, output_lower, output_upper = parameter_connection.interpolation_range
    measurement_label = camera.piece_detection.MEASUREMENT_LABELS_BY_NAME[parameter_connection.measurement_name]
    parameter_row.set_parameter_tooltip(
        f"Automatic from {measurement_label}: {input_lower:g}–{input_upper:g} maps to "
        f"{output_lower:g}–{output_upper:g}; values outside the input range use the nearest endpoint.\n"
        f"{measurement_description}\nSaved base value: {base_parameter_value:g}.")


class BlendSlider(QtWidgets.QSlider):
    """Allow dragging anywhere on the bar, including when the handle is at 100%."""

    def __init__(self):
        super().__init__(QtCore.Qt.Horizontal)
        self.setRange(0, 100)
        self.setToolTip(
            "This color's mask visibility: 0% hidden, 100% white.\n"
            "Set all enabled colors to 0% for the original image.\n"
            "Detection and selected overlays are unchanged."
        )

    def _move_to(self, event):
        percent = round(100 * event.pos().x() / max(1, self.width() - 1))
        self.setValue(max(0, min(100, percent)))
        event.accept()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self.setSliderDown(True)
            self._move_to(event)
        else:  # Forward other mouse buttons to the standard slider.
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            self._move_to(event)
        else:  # No left-button drag is active; use the standard slider.
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self.isSliderDown():
            self._move_to(event)
            self.setSliderDown(False)
        else:  # Forward other button releases to the standard slider.
            super().mouseReleaseEvent(event)


class ColorRangeControls(QtWidgets.QGroupBox):
    settings_changed = QtCore.pyqtSignal()
    color_pick_requested = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__("Color ranges", parent)
        self.parameter_rows = {}
        self.color_range_sections = {}
        self.connections_by_parameter = {}
        self.base_values_by_connected_parameter = {}
        self.measurement_values_by_name = {}
        layout = QtWidgets.QVBoxLayout(self)
        pick_controls = QtWidgets.QHBoxLayout()
        self.pick_button = QtWidgets.QPushButton("Pick")
        self.pick_button.setCheckable(True)
        self.pick_button.setToolTip("Click one pixel in the image to set this color's HSV/Lab limits to its color ±10%.")
        self.pick_button.clicked.connect(lambda _checked: self.color_pick_requested.emit())
        pick_controls.addWidget(self.pick_button)
        pick_controls.addStretch()
        layout.addLayout(pick_controls)
        color_space_layout = QtWidgets.QHBoxLayout()
        color_space_layout.addWidget(QtWidgets.QLabel("Color space"))
        self.color_space_combo = QtWidgets.QComboBox()
        for color_space, label in camera.piece_detection.COLOR_SPACES.items():
            self.color_space_combo.addItem(label, color_space)
        color_space_layout.addWidget(self.color_space_combo, 1)
        layout.addLayout(color_space_layout)
        for color_space, (title, specs) in camera.piece_detection.COLOR_RANGE_SECTIONS.items():
            range_section = self.create_parameter_section(title, specs)
            self.color_range_sections[color_space] = range_section
            layout.addWidget(range_section)
        self.color_space_combo.currentIndexChanged.connect(self.color_space_changed)
        self.update_color_range_visibility()

    def create_parameter_section(self, title, specs):
        parameter_section = QtWidgets.QGroupBox(title)
        layout = QtWidgets.QVBoxLayout(parameter_section)
        for spec in specs:
            parameter_row = SliderRow(spec)
            parameter_row.changed.connect(lambda key=spec.key: self.parameter_changed(key))
            self.parameter_rows[spec.key] = parameter_row
            layout.addWidget(parameter_row)
        return parameter_section

    def update_color_range_visibility(self):
        color_space = self.color_space_combo.currentData()
        for range_color_space, range_section in self.color_range_sections.items():
            range_section.setVisible(color_space in (range_color_space, "hsv*lab"))

    def color_space_changed(self):
        self.update_color_range_visibility()
        self.settings_changed.emit()

    def parameter_changed(self, parameter_key):
        if parameter_key in self.connections_by_parameter:
            self.update_parameter_connections(self.measurement_values_by_name)
        else:  # Manual parameters retain paired-range correction without changing automatic rows.
            for lower_key, upper_key in camera.piece_detection.COLOR_PARAMETER_PAIRS:
                if (parameter_key in (lower_key, upper_key)
                        and self.parameter_rows[lower_key].value() > self.parameter_rows[upper_key].value()):
                    other_key = upper_key if parameter_key == lower_key else lower_key
                    if other_key in self.connections_by_parameter:
                        self.parameter_rows[parameter_key].set_value(self.parameter_rows[other_key].value(),
                                                                     emit_changed=False)
                    else:  # Both limits are manually editable.
                        self.parameter_rows[other_key].set_value(self.parameter_rows[parameter_key].value(),
                                                                 emit_changed=False)
            self.settings_changed.emit()

    def settings(self):
        return {"color_space": self.color_space_combo.currentData(),
                **{key: self.base_values_by_connected_parameter[key] if key in self.base_values_by_connected_parameter else row.value()
                   for key, row in self.parameter_rows.items()}}

    def update_parameter_connections(self, measurements):
        """Display automatic results without changing saved values or emitting edits."""
        self.measurement_values_by_name = dict(measurements)
        for parameter_name, parameter_connection in self.connections_by_parameter.items():
            update_automatic_parameter_row(self.parameter_rows[parameter_name], parameter_connection,
                                           self.base_values_by_connected_parameter[parameter_name], measurements)

    def apply_picked_color(self, pixel_bgr):
        sample_pixel = numpy.asarray(pixel_bgr, dtype=numpy.uint8).reshape(1, 1, 3)
        sampled_color_channels = {
            "hsv": tuple(int(channel) for channel in cv2.cvtColor(sample_pixel, cv2.COLOR_BGR2HSV)[0, 0]),
            "lab": tuple(int(channel) for channel in cv2.cvtColor(sample_pixel, cv2.COLOR_BGR2LAB)[0, 0]),
        }
        picked_settings = self.settings()
        for color_space, channel_names in (("hsv", ("h", "s", "v")), ("lab", ("l", "a", "b"))):
            for channel_name, sampled_channel_value in zip(channel_names, sampled_color_channels[color_space]):
                lower_key = f"{channel_name}_min"
                upper_key = f"{channel_name}_max"
                for parameter_key, picked_parameter_value in (
                        (lower_key, sampled_channel_value * 9 // 10),
                        (upper_key, (sampled_channel_value * 11 + 9) // 10)):
                    if parameter_key not in self.connections_by_parameter:
                        slider = self.parameter_rows[parameter_key].slider
                        picked_settings[parameter_key] = max(slider.minimum(), min(slider.maximum(), picked_parameter_value))
        self.apply_settings(picked_settings)
        self.settings_changed.emit()
        return sampled_color_channels

    def apply_settings(self, settings, *, parameter_connections=None):
        signals_were_blocked = self.blockSignals(True)
        if parameter_connections is not None:
            self.connections_by_parameter = {
                parameter_connection.parameter_name: parameter_connection
                for parameter_connection in parameter_connections if parameter_connection.connection_enabled}
        self.base_values_by_connected_parameter = {
            parameter_name: settings[parameter_name]
            for parameter_name in self.connections_by_parameter}
        self.color_space_combo.blockSignals(True)
        self.color_space_combo.setCurrentIndex(self.color_space_combo.findData(settings["color_space"]))
        self.color_space_combo.blockSignals(False)
        for key, row in self.parameter_rows.items():
            row_signals_were_blocked = row.blockSignals(True)
            row.slider.setRange(row.spec.minimum, row.spec.maximum)
            row.set_value(settings[key])
            row.set_automatic_controlled(key in self.connections_by_parameter)
            row.set_parameter_tooltip(row.spec.tooltip)
            row.blockSignals(row_signals_were_blocked)
        for lower_key, upper_key in camera.piece_detection.COLOR_PARAMETER_PAIRS:
            for automatic_key, manual_key, automatic_is_lower in (
                    (lower_key, upper_key, True), (upper_key, lower_key, False)):
                if (automatic_key in self.connections_by_parameter
                        and manual_key not in self.connections_by_parameter):
                    automatic_values = [self.base_values_by_connected_parameter[automatic_key],
                                        *self.connections_by_parameter[automatic_key].interpolation_range[2:]]
                    manual_row = self.parameter_rows[manual_key]
                    manual_signals_were_blocked = manual_row.blockSignals(True)
                    if automatic_is_lower:
                        manual_row.slider.setMinimum(round(max(automatic_values) * manual_row.spec.scale))
                    else:  # A manually editable lower bound must fit every automatic upper bound.
                        manual_row.slider.setMaximum(round(min(automatic_values) * manual_row.spec.scale))
                    manual_row.blockSignals(manual_signals_were_blocked)
                    manual_row.set_parameter_tooltip(
                        "This limit must include the automatic paired limit's full range and saved base value.")
        self.update_parameter_connections(self.measurement_values_by_name)
        self.update_color_range_visibility()
        self.blockSignals(signals_were_blocked)


class ParameterConnectionDialog(QtWidgets.QDialog):
    def __init__(self, slider_spec, *, piece_color, parameter_name, base_parameter_value,
                 parameter_connection=None, measurements=None, validate_connection=None, parent=None):
        super().__init__(parent)
        self.slider_spec = slider_spec
        self.piece_color = piece_color
        self.parameter_name = parameter_name
        self.base_parameter_value = base_parameter_value
        self.selected_parameter_connection = parameter_connection
        self.last_selected_measurement_name = (
            parameter_connection.measurement_name if has_value(parameter_connection) else None)
        self.measurements = dict(measurements) if has_value(measurements) else {}
        self.validate_connection = validate_connection
        target_label = piece_color.title() if has_value(piece_color) else "All colors"
        self.setWindowTitle(f"{target_label} – {slider_spec.label} connection")
        self.setModal(True)
        layout = QtWidgets.QVBoxLayout(self)
        measurement_layout = QtWidgets.QFormLayout()
        self.measurement_combo = QtWidgets.QComboBox()
        self.measurement_combo.addItem("Manual (no connection)", None)
        for measurement_name, measurement_label in camera.piece_detection.MEASUREMENT_LABELS_BY_NAME.items():
            self.measurement_combo.addItem(measurement_label, measurement_name)
        measurement_layout.addRow("Measurement", self.measurement_combo)
        layout.addLayout(measurement_layout)
        self.current_measurement_label = QtWidgets.QLabel()
        layout.addWidget(self.current_measurement_label)
        self.mapping_controls = QtWidgets.QGroupBox("Mapping")
        mapping_layout = QtWidgets.QFormLayout(self.mapping_controls)
        self.input_minimum_input = self.create_input_number()
        self.input_maximum_input = self.create_input_number()
        self.output_minimum_input = self.create_output_number()
        self.output_maximum_input = self.create_output_number()
        mapping_layout.addRow("Input minimum", self.input_minimum_input)
        mapping_layout.addRow("Input maximum", self.input_maximum_input)
        mapping_layout.addRow("Output at minimum", self.output_minimum_input)
        mapping_layout.addRow("Output at maximum", self.output_maximum_input)
        layout.addWidget(self.mapping_controls)
        instructions = QtWidgets.QLabel("Values outside the input range use the nearest output endpoint.")
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        self.error_label = QtWidgets.QLabel()
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #b3261e;")
        self.error_label.hide()
        layout.addWidget(self.error_label)
        self.buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Apply | QtWidgets.QDialogButtonBox.Cancel)
        self.apply_button = self.buttons.button(QtWidgets.QDialogButtonBox.Apply)
        self.apply_button.clicked.connect(self.apply_connection)
        self.apply_button.setDefault(True)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        if has_value(parameter_connection):
            interpolation_range = parameter_connection.interpolation_range
            if parameter_connection.connection_enabled:
                self.measurement_combo.setCurrentIndex(self.measurement_combo.findData(parameter_connection.measurement_name))
        else:  # A new connection starts with the parameter's manual value at both endpoints.
            interpolation_range = (0.0, 255.0, base_parameter_value, base_parameter_value)
        for number_input, endpoint in zip(
                (self.input_minimum_input, self.input_maximum_input,
                 self.output_minimum_input, self.output_maximum_input), interpolation_range):
            number_input.setValue(endpoint)
        self.measurement_combo.currentIndexChanged.connect(self.measurement_selection_changed)
        self.measurement_selection_changed()

    def create_input_number(self):
        number_input = QtWidgets.QDoubleSpinBox()
        number_input.setDecimals(4)
        number_input.setRange(-1e9, 1e9)
        number_input.setSingleStep(1.0)
        return number_input

    def create_output_number(self):
        number_input = QtWidgets.QDoubleSpinBox()
        number_input.setDecimals(max(0, math.ceil(math.log10(self.slider_spec.scale))))
        number_input.setRange(self.slider_spec.minimum / self.slider_spec.scale,
                             self.slider_spec.maximum / self.slider_spec.scale)
        number_input.setSingleStep(self.slider_spec.step / self.slider_spec.scale)
        return number_input

    def measurement_selection_changed(self):
        measurement_name = self.measurement_combo.currentData()
        self.mapping_controls.setEnabled(has_value(measurement_name))
        if has_value(measurement_name):
            self.last_selected_measurement_name = measurement_name
            measurement_value = self.measurements.get(measurement_name)
            if has_value(measurement_value) and math.isfinite(measurement_value):
                self.current_measurement_label.setText(f"Current measurement: {measurement_value:.4f}")
            else:  # The selected measurement is unavailable in the current camera frame.
                self.current_measurement_label.setText("Current measurement: unavailable")
        else:  # Manual mode keeps the saved slider value until a connection is selected.
            self.current_measurement_label.setText(f"Manual value: {self.base_parameter_value:g}")

    def validate_output_endpoint(self, endpoint, endpoint_label):
        scaled_endpoint = endpoint * self.slider_spec.scale
        if (not math.isclose(scaled_endpoint, round(scaled_endpoint), abs_tol=1e-8)
                or (round(scaled_endpoint) - self.slider_spec.minimum) % self.slider_spec.step):
            parameter_step = self.slider_spec.step / self.slider_spec.scale
            raise ValueError(f"{endpoint_label} must follow the parameter's step of {parameter_step:g}.")

    def apply_connection(self):
        try:
            selected_measurement_name = self.measurement_combo.currentData()
            connection_enabled = has_value(selected_measurement_name)
            measurement_name = selected_measurement_name if connection_enabled else self.last_selected_measurement_name
            if has_value(measurement_name):
                output_minimum = self.output_minimum_input.value()
                output_maximum = self.output_maximum_input.value()
                self.validate_output_endpoint(output_minimum, "Output at minimum")
                self.validate_output_endpoint(output_maximum, "Output at maximum")
                parameter_connection = camera.piece_detection.ParameterConnection(
                    measurement_name=measurement_name, piece_color=self.piece_color, parameter_name=self.parameter_name,
                    interpolation_range=(self.input_minimum_input.value(), self.input_maximum_input.value(),
                                         output_minimum, output_maximum), connection_enabled=connection_enabled)
            else:  # A parameter with no selected measurement has no remembered connection to save.
                parameter_connection = None
            if has_value(self.validate_connection):
                self.validate_connection(parameter_connection)
        except ValueError as error:
            self.error_label.setText(str(error))
            self.error_label.show()
        else:  # Accept only after both the connection and the complete calibration are valid.
            self.selected_parameter_connection = parameter_connection
            self.accept()


class PieceCalibrationControls(QtWidgets.QWidget):
    settings_changed = QtCore.pyqtSignal()
    color_pick_requested = QtCore.pyqtSignal(str, object)
    connection_editor_requested = QtCore.pyqtSignal()
    save_requested = QtCore.pyqtSignal()
    reload_requested = QtCore.pyqtSignal()

    def __init__(self, settings, settings_path, *, parent=None, display_settings=None):
        super().__init__(parent)
        self.shared_rows = {}
        self.enabled_checkboxes = {}
        self.mask_blends = {}
        self.mask_blend_values = {}
        self.color_range_controls_by_color = {}
        self.parameter_connections = ()
        self.measurement_values_by_name = {}
        self.connections_by_shared_parameter = {}
        self.base_values_by_connected_shared_parameter = {}
        layout = QtWidgets.QVBoxLayout(self)
        instructions = QtWidgets.QLabel(
            "Per-color Mask: 0% hides its mask, 100% shows it white; overlays stay visible.\n"
            "Set all enabled masks to 0% to show the original image.\n"
            "Enabled: detect this color and display its selected overlays.\n"
            "Green: contours | Cyan: mirror axis | Yellow: bounds\n"
            "Magenta edge: heavier half (base) | Grey line: height midpoint\n"
            "White dot: detected base center | Larger colored ring: tracked base center\n"
            "Pick samples one pixel from the image to set this color's HSV/Lab ranges.\n"
            "Automatic calibration values are locked; Save retains their original base values.\n"
            "Right-click any calibration slider or label to edit its measurement connection.\n"
            "Contour filters, mask cleanup, mirror axis, base center and tracking apply to all four colors."
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        display_group = QtWidgets.QGroupBox("Piece display")
        self.display_layout = QtWidgets.QVBoxLayout(display_group)
        checkboxes = QtWidgets.QGridLayout()
        self.display_checkboxes = {}
        for index, (key, label) in enumerate(camera.piece_detection.DISPLAY_ELEMENTS):
            checkbox = QtWidgets.QCheckBox(label)
            checkbox.toggled.connect(lambda _checked: self.settings_changed.emit())
            self.display_checkboxes[key] = checkbox
            checkboxes.addWidget(checkbox, index // 2, index % 2)
        self.display_layout.addLayout(checkboxes)
        self.display_layout.addStretch()
        settings_tabs = QtWidgets.QTabWidget()
        layout.addWidget(settings_tabs, 1)
        self.tabs = QtWidgets.QTabWidget()
        settings_tabs.addTab(self.tabs, "Colors")
        for color in camera.piece_detection.COLORS:
            tab = QtWidgets.QWidget()
            tab_layout = QtWidgets.QVBoxLayout(tab)
            checkbox = QtWidgets.QCheckBox("enabled")
            checkbox.toggled.connect(lambda _checked: self.settings_changed.emit())
            self.enabled_checkboxes[color] = checkbox
            tab_layout.addWidget(checkbox)
            blend_controls = QtWidgets.QHBoxLayout()
            blend_controls.addWidget(QtWidgets.QLabel("Mask"))
            slider = BlendSlider()
            self.mask_blends[color] = slider
            blend_controls.addWidget(slider, 1)
            value_label = QtWidgets.QLabel()
            self.mask_blend_values[color] = value_label
            blend_controls.addWidget(value_label)
            slider.valueChanged.connect(lambda percent, c=color: self._mask_blend_changed(c, percent))
            tab_layout.addLayout(blend_controls)
            color_range_controls = ColorRangeControls()
            color_range_controls.settings_changed.connect(self.settings_changed.emit)
            color_range_controls.color_pick_requested.connect(
                lambda selected_color=color, selected_controls=color_range_controls:
                self.color_pick_requested.emit(selected_color, selected_controls))
            self.color_range_controls_by_color[color] = color_range_controls
            for parameter_name, parameter_row in color_range_controls.parameter_rows.items():
                parameter_row.connection_requested.connect(
                    lambda selected_color=color, selected_parameter=parameter_name:
                    self.open_connection_editor(selected_color, selected_parameter))
            tab_layout.addWidget(color_range_controls)
            tab_layout.addStretch()
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(tab)
            self.tabs.addTab(scroll, color.title())
        self.tabs.currentChanged.connect(lambda _: self.settings_changed.emit())

        shared_controls = QtWidgets.QGroupBox("All piece colors")
        shared_layout = QtWidgets.QVBoxLayout(shared_controls)
        for title, specs in camera.piece_detection.SHARED_PARAMETER_SECTIONS:
            shared_layout.addWidget(self.create_shared_slider_group(title, specs))
        shared_layout.addStretch()
        shared_scroll = QtWidgets.QScrollArea()
        shared_scroll.setWidgetResizable(True)
        shared_scroll.setWidget(shared_controls)
        settings_tabs.addTab(shared_scroll, "All piece colors")
        settings_tabs.addTab(display_group, "Display")

        buttons = QtWidgets.QHBoxLayout()
        for label, signal in (("Save (S)", self.save_requested), ("Reload (R)", self.reload_requested)):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(lambda _checked=False, signal=signal: signal.emit())
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        path_label = QtWidgets.QLabel(f"Settings: {settings_path}")
        path_label.setWordWrap(True)
        path_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(path_label)
        self.apply_settings(settings)
        self.apply_display_settings(display_settings or {})

    def create_shared_slider_group(self, title, specs):
        box = QtWidgets.QGroupBox(title)
        group_layout = QtWidgets.QVBoxLayout(box)
        for spec in specs:
            slider_row = SliderRow(spec)
            slider_row.changed.connect(lambda parameter_key=spec.key: self.shared_parameter_changed(parameter_key))
            slider_row.connection_requested.connect(
                lambda parameter_name=spec.key: self.open_connection_editor(None, parameter_name))
            self.shared_rows[spec.key] = slider_row
            group_layout.addWidget(slider_row)
        return box

    def shared_parameter_changed(self, parameter_key):
        if parameter_key in self.connections_by_shared_parameter:
            self.update_parameter_connections(self.measurement_values_by_name)
        else:  # Manual shared limits can correct each other while automatic limits stay unchanged.
            if (parameter_key in ("min_area", "max_area")
                    and self.shared_rows["min_area"].value() > self.shared_rows["max_area"].value()):
                other_parameter_key = "max_area" if parameter_key == "min_area" else "min_area"
                if other_parameter_key in self.connections_by_shared_parameter:
                    self.shared_rows[parameter_key].set_value(self.shared_rows[other_parameter_key].value(), emit_changed=False)
                else:  # Both area limits are manually editable.
                    self.shared_rows[other_parameter_key].set_value(self.shared_rows[parameter_key].value(), emit_changed=False)
            self.settings_changed.emit()

    def settings_with_connection(self, piece_color, parameter_name, parameter_connection):
        updated_settings = self.settings()
        updated_settings["overrides"] = [
            existing_connection.settings() for existing_connection in self.parameter_connections
            if (existing_connection.piece_color, existing_connection.parameter_name) != (piece_color, parameter_name)]
        if parameter_connection is not None:
            updated_settings["overrides"].append(parameter_connection.settings())
        return camera.piece_detection.validate_settings(updated_settings)

    def open_connection_editor(self, piece_color, parameter_name):
        self.connection_editor_requested.emit()
        if piece_color is None:
            parameter_row = self.shared_rows[parameter_name]
            base_parameter_value = self.settings()["shared"][parameter_name]
        else:  # Per-color sliders use the saved value even while displaying an automatic result.
            parameter_row = self.color_range_controls_by_color[piece_color].parameter_rows[parameter_name]
            base_parameter_value = self.settings()["colors"][piece_color][parameter_name]
        existing_connection = next((parameter_connection for parameter_connection in self.parameter_connections
                                  if (parameter_connection.piece_color, parameter_connection.parameter_name)
                                  == (piece_color, parameter_name)), None)
        connection_dialog = ParameterConnectionDialog(
            parameter_row.spec, piece_color=piece_color, parameter_name=parameter_name,
            base_parameter_value=base_parameter_value, parameter_connection=existing_connection,
            measurements=self.measurement_values_by_name,
            validate_connection=lambda selected_connection:
            self.settings_with_connection(piece_color, parameter_name, selected_connection), parent=self)
        if connection_dialog.exec_() == QtWidgets.QDialog.Accepted:
            updated_settings = self.settings_with_connection(
                piece_color, parameter_name, connection_dialog.selected_parameter_connection)
            self.apply_settings(updated_settings)
            self.status.setText("Connection updated. Use Save (S) to keep it.")
        connection_dialog.deleteLater()

    def _mask_blend_changed(self, color, percent):
        self.mask_blend_values[color].setText(f"{percent}%")
        self.settings_changed.emit()

    def settings(self):
        return {
            "version": 7,
            "shared": {key: self.base_values_by_connected_shared_parameter[key]
                       if key in self.base_values_by_connected_shared_parameter else row.value()
                       for key, row in self.shared_rows.items()},
            "colors": {color: controls.settings()
                       for color, controls in self.color_range_controls_by_color.items()},
            "overrides": [parameter_connection.settings() for parameter_connection in self.parameter_connections],
        }

    def update_parameter_connections(self, measurements):
        self.measurement_values_by_name = dict(measurements)
        for controls in self.color_range_controls_by_color.values():
            controls.update_parameter_connections(self.measurement_values_by_name)
        for parameter_name, parameter_connection in self.connections_by_shared_parameter.items():
            update_automatic_parameter_row(self.shared_rows[parameter_name], parameter_connection,
                                           self.base_values_by_connected_shared_parameter[parameter_name], measurements)

    def display_settings(self):
        return {
            "active_color": camera.piece_detection.COLORS[self.tabs.currentIndex()],
            "enabled_colors": {color: checkbox.isChecked()
                               for color, checkbox in self.enabled_checkboxes.items()},
            "blend_percents": {color: slider.value() for color, slider in self.mask_blends.items()},
            "display_elements": {key: checkbox.isChecked()
                                 for key, checkbox in self.display_checkboxes.items()},
        }

    def apply_display_settings(self, settings):
        settings = camera.piece_detection.normalize_display_settings(settings)
        for key, checkbox in self.display_checkboxes.items():
            checkbox.blockSignals(True)
            checkbox.setChecked(settings["display_elements"][key])
            checkbox.blockSignals(False)
        self.tabs.setCurrentIndex(camera.piece_detection.COLORS.index(settings["active_color"]))
        for color, checkbox in self.enabled_checkboxes.items():
            checkbox.blockSignals(True)
            checkbox.setChecked(settings["enabled_colors"][color])
            checkbox.blockSignals(False)
        for color, slider in self.mask_blends.items():
            percent = settings["blend_percents"][color]
            slider.blockSignals(True)
            slider.setValue(percent)
            slider.blockSignals(False)
            self.mask_blend_values[color].setText(f"{percent}%")
        self.settings_changed.emit()

    def apply_settings(self, settings):
        settings = camera.piece_detection.validate_settings(settings)
        self.parameter_connections = camera.piece_detection.parse_parameter_connections(settings)
        self.connections_by_shared_parameter = {
            parameter_connection.parameter_name: parameter_connection
            for parameter_connection in self.parameter_connections
            if parameter_connection.piece_color is None and parameter_connection.connection_enabled}
        self.base_values_by_connected_shared_parameter = {
            parameter_name: settings["shared"][parameter_name]
            for parameter_name in self.connections_by_shared_parameter}
        # Do not let intermediate slider signals enforce old bounds during reload.
        signals_were_blocked = self.blockSignals(True)
        for color, controls in self.color_range_controls_by_color.items():
            color_connections = tuple(parameter_connection for parameter_connection in self.parameter_connections
                                    if parameter_connection.piece_color == color)
            controls.measurement_values_by_name = dict(self.measurement_values_by_name)
            controls.apply_settings(settings["colors"][color], parameter_connections=color_connections)
        for key, row in self.shared_rows.items():
            row_signals_were_blocked = row.blockSignals(True)
            row.slider.setRange(row.spec.minimum, row.spec.maximum)
            row.set_value(settings["shared"][key])
            row.set_automatic_controlled(key in self.connections_by_shared_parameter)
            row.set_parameter_tooltip(row.spec.tooltip)
            row.blockSignals(row_signals_were_blocked)
        for lower_key, upper_key in camera.piece_detection.SHARED_PARAMETER_PAIRS:
            for automatic_key, manual_key, automatic_is_lower in (
                    (lower_key, upper_key, True), (upper_key, lower_key, False)):
                if (automatic_key in self.connections_by_shared_parameter
                        and manual_key not in self.connections_by_shared_parameter):
                    automatic_values = [self.base_values_by_connected_shared_parameter[automatic_key],
                                        *self.connections_by_shared_parameter[automatic_key].interpolation_range[2:]]
                    manual_row = self.shared_rows[manual_key]
                    manual_signals_were_blocked = manual_row.blockSignals(True)
                    if automatic_is_lower:
                        manual_row.slider.setMinimum(round(max(automatic_values) * manual_row.spec.scale))
                    else:  # The manual minimum must stay below every connected maximum and its fallback.
                        manual_row.slider.setMaximum(round(min(automatic_values) * manual_row.spec.scale))
                    manual_row.blockSignals(manual_signals_were_blocked)
                    manual_row.set_parameter_tooltip(
                        "This limit must include the automatic paired limit's full range and saved base value.")
        self.update_parameter_connections(self.measurement_values_by_name)
        self.blockSignals(signals_were_blocked)
        self.settings_changed.emit()
