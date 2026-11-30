"""Persistent history of robot movement requests and their results."""

import datetime
import json
import pathlib
import uuid

from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtWidgets

HISTORY_PATH = pathlib.Path(__file__).resolve().parent / "setup" / "debug_attempts.json"


class DebugDialog(QtWidgets.QDialog):
    run_again_requested = QtCore.pyqtSignal(object)

    def __init__(self, parent=None, *, path=HISTORY_PATH):
        super().__init__(parent)
        self.path = pathlib.Path(path)
        self.records = []
        self.load_failed = False
        self.setWindowTitle("Robot attempts")
        self.resize(1250, 650)
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Started", "Parameters (m, rad)", "Starting joints (rad)", "Result", "Seconds", "Message"])
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        self.table.setColumnWidth(0, 190)
        self.table.setColumnWidth(1, 250)
        self.table.setColumnWidth(2, 220)
        self.table.setColumnWidth(3, 90)
        self.table.setColumnWidth(4, 75)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self.show_details)
        self.table.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.show_context_menu)
        self.details = QtWidgets.QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setPlaceholderText("Select an attempt to see its exact parameters and result.")
        self.details.setMaximumHeight(210)
        self.file_label = QtWidgets.QLabel(str(self.path))
        self.file_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.status_label = QtWidgets.QLabel()
        self.status_label.setWordWrap(True)
        self.error_label = QtWidgets.QLabel()
        self.error_label.setWordWrap(True)
        self.clear_button = QtWidgets.QPushButton("Clear")
        self.clear_button.clicked.connect(self.clear)
        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(self.file_label, 1)
        controls.addWidget(self.clear_button)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.details)
        layout.addWidget(self.status_label)
        layout.addWidget(self.error_label)
        layout.addLayout(controls)
        self.load()

    def load(self):
        if not self.path.exists():
            return
        try:
            records = json.loads(self.path.read_text(encoding="utf-8"))
            required = {"id", "started_at", "command", "parameters", "status", "success", "message"}
            if not isinstance(records, list) or any(
                    not isinstance(record, dict) or not required.issubset(record) for record in records):
                raise ValueError("Expected a list of attempt records.")
            self.records = [record for record in records if record["command"] in
                            ("Move piece: /move_piece_plan", "Move robot: /move_piece_plan",
                             "Move piece: /move_piece_execute", "Move robot: /move_piece_execute",
                             "Move piece: /plan_move_piece", "Move robot: /plan_move_piece",
                             "Move piece: /plan_execute_move_piece", "Move robot: /plan_execute_move_piece",
                             "Move piece: /move_piece", "Move robot: /move_piece",
                             "Move piece: /plan_piece", "Move robot: /plan_piece",
                             "Move piece: /execute_piece", "Move robot: /execute_piece",
                             "Move robot: /move_arm_to_position", "Offset: /move_arm_to_position",
                             "Move robot: /jog_grasp", "Offset: /jog_grasp",
                             "Roll dice: /roll_dice", "Move robot: /roll_dice")]
            for record in self.records:
                if record["status"] == "Pending":
                    record["status"] = "Unknown"
                    record["message"] = "Application closed before a result was received; robot outcome unknown."
                row = self.table.rowCount()
                self.table.insertRow(row)
                self.update_row(row)
            if len(self.records) != len(records):
                self.save()
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.records = []
            self.table.setRowCount(0)
            self.load_failed = True
            self.error_label.setText(f"Cannot load history: {error}. The file will be preserved until Clear is used.")

    def save(self):
        if self.load_failed:
            return
        try:
            temporary = self.path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(self.records, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(self.path)
            self.error_label.clear()
        except (OSError, ValueError) as error:
            self.error_label.setText(f"Cannot save history: {error}")

    def start_attempt(self, parameters, start_state, *, command="Move piece: /move_piece_plan"):
        record = {
            "id": str(uuid.uuid4()),
            "started_at": datetime.datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "command": command,
            "parameters": parameters,
            "start_state": start_state,
            "status": "Pending",
            "success": None,
            "elapsed_seconds": None,
            "message": "Waiting for robot response…",
        }
        self.records.append(record)
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.update_row(row)
        self.table.scrollToBottom()
        self.save()
        return record["id"]

    def finish_attempt(self, attempt_id, success, message, elapsed):
        for row, record in enumerate(self.records):
            if record["id"] == attempt_id:
                record.update(success=success, message=message, elapsed_seconds=elapsed,
                              status="Success" if success is True else "Failed" if success is False else "Unknown",
                              finished_at=datetime.datetime.now().astimezone().isoformat(timespec="milliseconds"))
                self.update_row(row)
                self.show_details()
                self.save()
                break

    def update_row(self, row):
        record = self.records[row]
        state = record.get("start_state")
        elapsed = record.get("elapsed_seconds")
        values = [record["started_at"], json.dumps(record["parameters"]),
                  json.dumps(state["positions_rad"]) if state else "Unavailable",
                  record["status"], "" if elapsed is None else f"{elapsed:.3f}", record["message"]]
        color = {"Success": "#c8e6c9", "Failed": "#ffcdd2", "Pending": "#fff3cd"}.get(
            record["status"], "#e0e0e0")
        for column, value in enumerate(values):
            item = QtWidgets.QTableWidgetItem(value)
            item.setBackground(QtGui.QColor(color))
            item.setForeground(QtGui.QColor("#202020"))
            item.setToolTip(value)
            self.table.setItem(row, column, item)

    def show_context_menu(self, position):
        row = self.table.rowAt(position.y())
        if row < 0:
            return
        self.table.selectRow(row)
        record = self.records[row]
        menu = QtWidgets.QMenu(self)
        run_again = menu.addAction("Run again")
        run_again.setEnabled(record["status"] != "Pending")
        if menu.exec_(self.table.viewport().mapToGlobal(position)) == run_again:
            self.run_again_requested.emit(record)

    def show_details(self):
        row = self.table.currentRow()
        self.details.setPlainText(json.dumps(self.records[row], indent=2) if 0 <= row < len(self.records) else "")

    def clear(self):
        self.records.clear()
        self.table.setRowCount(0)
        self.details.clear()
        self.status_label.clear()
        self.load_failed = False
        self.save()
