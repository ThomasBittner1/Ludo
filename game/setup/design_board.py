"""Preview and export a neutral Ludo board with colored start arrows on a 297 mm page."""

import os
import pathlib
import re
import sys
import xml.etree.ElementTree

import cv2
import numpy
from PyQt5 import QtCore
from PyQt5 import QtGui
from PyQt5 import QtSvg
from PyQt5 import QtWidgets

SETUP_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SETUP_DIR.parent))

import helpers

BOARD_YAML = SETUP_DIR.parent / "config" / "board.yaml"
BOARD_SIZE_MM = 280.0
PAGE_SIZE_MM = 297.0
PAGE_MARGIN_MM = (PAGE_SIZE_MM - BOARD_SIZE_MM) / 2
MARKER_SIZE_MM = 23.0
PLAYER_COLORS = ("#168bd2", "#d74440", "#e0ad15", "#24965b")
FIELD_OUTLINE_COLOR = "#858585"
PLAYER_OUTLINE_COLOR = "#555555"
FIELD_DIAMETER_MM = 15.0
HOME_FIELD_EXTRA_SPACING_MM = 4.0
START_ARROW_GAP_MM = 4.0
START_ARROW_LENGTH_MM = 12.0
ROBOT_FRONT_MM = 23.25
ROBOT_LEFT_MM = 14.25
BOARD_HEIGHT_MM = 0.0


class BoardLayout:
    """Rectify the board.yaml photo coordinates into a printable millimetre layout."""

    def __init__(self, path=BOARD_YAML):
        board_configuration = helpers.load_yaml(path)
        self.image_size = board_configuration["image_size"]
        self.mirrored = board_configuration.get("image_mirrored", True)
        rectangle = self.reference_points(board_configuration["rectangle_points"])
        if rectangle.shape != (4, 2) or not cv2.isContourConvex(rectangle.astype(numpy.float32)):
            raise ValueError("Board outline needs four corners in perimeter order.")
        destination = numpy.array([[1, 1], [1, 0], [0, 0], [0, 1]], dtype=numpy.float32) * BOARD_SIZE_MM
        self.transform = cv2.getPerspectiveTransform(rectangle.astype(numpy.float32), destination)
        self.fields = self.project(board_configuration["field_points"])
        self.spread_home_fields()
        self.marker_corners = {}
        for marker in board_configuration["aruco_markers"]:
            key = (marker["dictionary"], marker["id"])
            if key in self.marker_corners:
                raise ValueError(f"Duplicate marker: {key}.")
            self.marker_corners[key] = self.square_marker(self.project(marker["corners"]))
        self.symmetrize_markers()
        self.validate()

    def spread_home_fields(self):
        """Add spacing between neighboring home fields, keeping each group centered."""
        for player in range(len(PLAYER_COLORS)):
            home_field_positions_mm = self.fields[40 + player * 4:44 + player * 4]
            if len(home_field_positions_mm) == 4:
                home_center_mm = home_field_positions_mm.mean(axis=0)
                # The four annotated home fields follow the perimeter of their square.
                home_spacing_mm = numpy.linalg.norm(home_field_positions_mm - numpy.roll(home_field_positions_mm, 1, axis=0), axis=1).mean()
                home_field_positions_mm[:] = home_center_mm + (home_field_positions_mm - home_center_mm) * (1 + HOME_FIELD_EXTRA_SPACING_MM / home_spacing_mm)

    def symmetrize_markers(self):
        if self.marker_corners:
            insets = [numpy.minimum(corners.min(axis=0), BOARD_SIZE_MM - corners.max(axis=0))
                      for corners in self.marker_corners.values()]
            self.marker_inset_mm = float(numpy.mean(insets))
            near_center = self.marker_inset_mm + MARKER_SIZE_MM / 2
            for key, corners in self.marker_corners.items():
                center = corners.mean(axis=0)
                target = numpy.where(center < BOARD_SIZE_MM / 2, near_center, BOARD_SIZE_MM - near_center)
                self.marker_corners[key] = corners + target - center

    def reference_points(self, points):
        points = numpy.asarray(points, dtype=numpy.float64).reshape(-1, 2).copy()
        if not numpy.isfinite(points).all():
            raise ValueError("Board annotation coordinates must be finite.")
        if self.mirrored:
            points[:, 0] = self.image_size[0] - 1 - points[:, 0]
        return points

    def project(self, points):
        result = cv2.perspectiveTransform(self.reference_points(points).reshape(-1, 1, 2),
                                          self.transform).reshape(-1, 2)
        if not numpy.isfinite(result).all():
            raise ValueError("Board rectification produced invalid coordinates.")
        return result

    @staticmethod
    def square_marker(corners):
        if cv2.contourArea(corners.astype(numpy.float32), oriented=True) <= 0:
            raise ValueError("The board corner order would mirror the ArUco patterns.")
        direction = corners[1] - corners[0]
        angle = numpy.round(numpy.arctan2(direction[1], direction[0]) / (numpy.pi / 2)) * numpy.pi / 2
        right = numpy.array([numpy.cos(angle), numpy.sin(angle)])
        down = numpy.array([-right[1], right[0]])
        offsets = numpy.array([-right - down, right - down, right + down, -right + down])
        return corners.mean(axis=0) + offsets * MARKER_SIZE_MM / 2

    def validate(self):
        if not len(self.fields) or not self.marker_corners:
            raise ValueError("The board needs annotated fields and ArUco markers.")
        for points in (self.fields, *self.marker_corners.values()):
            if numpy.any(points < 0) or numpy.any(points > BOARD_SIZE_MM):
                raise ValueError("An annotated field or marker lies outside the 280 mm board.")
        for name, marker_id in self.marker_corners:
            if not name.startswith("DICT_") or not hasattr(cv2.aruco, name):
                raise ValueError(f"Unknown marker dictionary: {name}.")
            dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
            if not 0 <= marker_id < len(dictionary.bytesList):
                raise ValueError(f"Invalid marker ID: {marker_id}.")


def calculate_robot_coordinates(layout):
    """Return printed fields and detector-ordered marker corners in ROS robot metres.

    The robot faces page-up with its right side at the midpoint of the left
    page edge. Its origin is 14.25 mm outside that edge; page-left is robot +Y.
    Field IDs are the indices in field_positions, as in the photo annotations.
    """
    layout.validate()

    def positions(points):
        points = numpy.asarray(points, dtype=numpy.float64).reshape(-1, 2)
        xyz = numpy.column_stack((
            -(points[:, 1] + PAGE_MARGIN_MM - PAGE_SIZE_MM / 2),
            -(points[:, 0] + PAGE_MARGIN_MM + ROBOT_LEFT_MM),
            numpy.full(len(points), BOARD_HEIGHT_MM),
        )) / 1000
        return xyz.round(5).tolist()

    markers = []
    marker_ids = set()
    for (name, marker_id), corners in sorted(layout.marker_corners.items()):
        if marker_id in marker_ids:
            raise ValueError(f"Robot coordinates require unique marker IDs across dictionaries: {marker_id}.")
        marker_ids.add(marker_id)
        markers.append({"dictionary": name, "id": marker_id,
                        "corners": positions(corners),
                        "center": positions([corners.mean(axis=0)])[0]})
    return {
        "units": "m",
        "axes": {"+X": "forward / page up", "+Y": "left / page left", "+Z": "up"},
        "page_size_mm": [PAGE_SIZE_MM, PAGE_SIZE_MM],
        "robot_origin_page_mm": [-ROBOT_LEFT_MM, PAGE_SIZE_MM / 2, 0.0],
        "robot_front_page_mm": [-ROBOT_LEFT_MM, PAGE_SIZE_MM / 2 - ROBOT_FRONT_MM, 0.0],
        "robot_left_page_mm": [-2 * ROBOT_LEFT_MM, PAGE_SIZE_MM / 2, 0.0],
        "board_height_mm": BOARD_HEIGHT_MM,
        "field_positions": positions(layout.fields),
        "rectangle_points": positions([[BOARD_SIZE_MM, BOARD_SIZE_MM], [BOARD_SIZE_MM, 0],
                                       [0, 0], [0, BOARD_SIZE_MM]]),
        "aruco_markers": markers,
    }


def update_robot_coordinates(layout, board_path=BOARD_YAML):
    """Save generated robot geometry alongside the board's photo annotations."""
    generated_coordinates = calculate_robot_coordinates(layout)
    board_configuration = helpers.load_yaml(board_path)
    # Keep photo annotations and manually configured geometry such as the robot base.
    coordinates = board_configuration.get("robot_coordinates", {}).copy()
    coordinates.update(generated_coordinates)
    board_configuration["robot_coordinates"] = coordinates
    helpers.save_yaml(board_path, board_configuration)
    return coordinates


def polygon_points(points):
    return " ".join(f"{x:.6f},{y:.6f}" for x, y in points)


def draw_tracks(root, fields):
    if len(fields) >= 40:
        xml.etree.ElementTree.SubElement(root, "polygon", {
            "points": polygon_points(fields[:40]), "fill": "none",
            "stroke": "#b7b7b7", "stroke-width": "0.8", "stroke-linejoin": "round"})
    for player in range(len(PLAYER_COLORS)):
        home = fields[40 + player * 4:44 + player * 4]
        if len(home) == 4:
            low, high = home.min(axis=0) - 9, home.max(axis=0) + 9
            xml.etree.ElementTree.SubElement(root, "rect", {
                "x": str(low[0]), "y": str(low[1]), "width": str(high[0] - low[0]),
                "height": str(high[1] - low[1]), "rx": "5", "fill": "none",
                "stroke": PLAYER_OUTLINE_COLOR, "stroke-width": "0.45"})
        finish = fields[56 + player * 4:60 + player * 4]
        if len(finish) == 4:
            xml.etree.ElementTree.SubElement(root, "polyline", {
                "points": polygon_points(finish), "fill": "none", "stroke": PLAYER_OUTLINE_COLOR,
                "stroke-width": "0.8", "stroke-linecap": "round"})


def draw_fields(root, fields):
    for index, (x, y) in enumerate(fields):
        player = None
        radius = FIELD_DIAMETER_MM / 2
        if index < 40 and index % 10 == 0:
            player = index // 10
        elif 40 <= index < 56:
            player, radius = (index - 40) // 4, 6.0
        elif 56 <= index < 72:
            player, radius = (index - 56) // 4, 6.0
        xml.etree.ElementTree.SubElement(root, "circle", {
            "cx": f"{x:.6f}", "cy": f"{y:.6f}", "r": str(radius),
            "fill": "white",
            "stroke": FIELD_OUTLINE_COLOR if player is None else PLAYER_OUTLINE_COLOR,
            "stroke-width": "0.5" if player is None else "0.9"})


def draw_start_arrows(root, fields):
    for player, index in enumerate((0, 10, 20, 30)):
        if index < len(fields):
            center = fields[index]
            x, y = center
            side = numpy.argmin((x, y, BOARD_SIZE_MM - x, BOARD_SIZE_MM - y))
            outward = numpy.array(((-1, 0), (0, -1), (1, 0), (0, 1)))[side]
            across = numpy.array((-outward[1], outward[0]))
            # Include half the 0.9 mm field stroke when measuring the clear gap.
            tip = center + outward * (FIELD_DIAMETER_MM / 2 + 0.45 + START_ARROW_GAP_MM)
            shoulder = tip + outward * 4
            tail = tip + outward * START_ARROW_LENGTH_MM
            points = (tip, shoulder + across * 3, shoulder + across * 0.8,
                      tail + across * 0.8, tail - across * 0.8,
                      shoulder - across * 0.8, shoulder - across * 3)
            xml.etree.ElementTree.SubElement(root, "polygon", {
                "points": polygon_points(points), "fill": PLAYER_COLORS[player]})


def draw_markers(root, layout):
    for (name, marker_id), corners in layout.marker_corners.items():
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
        count = dictionary.markerSize + 2
        bits = cv2.aruco.generateImageMarker(dictionary, marker_id, count)
        right, down = (corners[1] - corners[0]) / count, (corners[3] - corners[0]) / count
        quiet_zone = numpy.array([corners[0] - right - down, corners[1] + right - down,
                                  corners[2] + right + down, corners[3] - right + down])
        xml.etree.ElementTree.SubElement(root, "polygon", {
            "points": polygon_points(quiet_zone), "fill": "white"})
        cells = []
        for row, column in numpy.argwhere(bits == 0):
            origin = corners[0] + column * right + row * down
            points = [origin, origin + right, origin + right + down, origin + down]
            cells.append("M " + " L ".join(f"{x:.6f},{y:.6f}" for x, y in points) + " Z")
        xml.etree.ElementTree.SubElement(root, "path", {"d": " ".join(cells), "fill": "black"})


def make_svg(layout):
    size = PAGE_SIZE_MM
    root = xml.etree.ElementTree.Element("svg", {
        "xmlns": "http://www.w3.org/2000/svg", "width": f"{size:g}mm", "height": f"{size:g}mm",
        "viewBox": f"0 0 {size:g} {size:g}"})
    xml.etree.ElementTree.SubElement(root, "rect", {"width": str(size), "height": str(size), "fill": "white"})
    artwork = xml.etree.ElementTree.SubElement(root, "g", {
        "transform": f"translate({PAGE_MARGIN_MM:g},{PAGE_MARGIN_MM:g})"})
    xml.etree.ElementTree.SubElement(artwork, "rect", {
        "x": "1.5", "y": "1.5", "width": str(BOARD_SIZE_MM - 3), "height": str(BOARD_SIZE_MM - 3),
        "rx": "2", "fill": "none", "stroke": FIELD_OUTLINE_COLOR, "stroke-width": "0.4"})
    draw_tracks(artwork, layout.fields)
    draw_fields(artwork, layout.fields)
    draw_start_arrows(artwork, layout.fields)
    draw_markers(artwork, layout)
    return xml.etree.ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)


def save_pdf(path, svg):
    path = pathlib.Path(path)
    renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(svg))
    if not renderer.isValid():
        raise ValueError("The board SVG could not be rendered.")
    writer = QtGui.QPdfWriter(str(path))
    writer.setTitle(f"Ludo board — {PAGE_SIZE_MM:g} × {PAGE_SIZE_MM:g} mm")
    writer.setCreator("Ludo Board Designer")
    size = PAGE_SIZE_MM
    writer.setPageSize(QtGui.QPageSize(QtCore.QSizeF(size, size), QtGui.QPageSize.Millimeter))
    writer.setPageMargins(QtCore.QMarginsF(0, 0, 0, 0), QtGui.QPageLayout.Millimeter)
    writer.setResolution(254)
    painter = QtGui.QPainter()
    if not painter.begin(writer):
        raise OSError(f"Could not write {path}.")
    try:
        # Qt 5 rounds the page to integer points; retain exact millimetres in the artwork.
        points = size * 72 / 25.4
        rounded_height = writer.pageLayout().fullRect(QtGui.QPageLayout.Point).height()
        painter.translate(0, (rounded_height - points) * writer.resolution() / 72)
        side = size * writer.resolution() / 25.4
        renderer.render(painter, QtCore.QRectF(0, 0, side, side))
    finally:
        painter.end()
    del writer
    exact_pdf_page(path, points)


def exact_pdf_page(path, points):
    # Correct Qt's rounded MediaBox without moving any PDF objects or xref offsets.
    data = path.read_bytes()
    boxes = list(re.finditer(rb"/MediaBox \[0 0 [0-9.]+ [0-9.]+\]", data))
    replacement = f"/MediaBox [0 0 {points:.6f} {points:.6f}]".encode("ascii")
    if len(boxes) != 1 or len(boxes[0].group()) != len(replacement):
        raise RuntimeError("Unexpected Qt PDF page format; cannot guarantee the print dimensions.")
    box = boxes[0]
    path.write_bytes(data[:box.start()] + replacement + data[box.end():])


class BoardPreview(QtWidgets.QWidget):
    def __init__(self, layout, svg):
        super().__init__()
        self.layout = layout
        self.robot_marker_corners = {
            (marker["dictionary"], marker["id"]): marker["corners"]
            for marker in calculate_robot_coordinates(layout)["aruco_markers"]}
        self.renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(svg), self)
        self.show_info = False
        self.setMinimumSize(360, 360)

    def set_info_visible(self, visible):
        self.show_info = visible
        self.update()

    def paintEvent(self, _event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor("#e9edf2"))
        robot_margin = ROBOT_LEFT_MM + 30 if self.show_info else 0
        ruler_margin = 9 if self.show_info else 0
        scale = min((self.width() - 48) / (PAGE_SIZE_MM + robot_margin + 2 * ruler_margin),
                    (self.height() - 48) / (PAGE_SIZE_MM + 2 * ruler_margin))
        side = scale * PAGE_SIZE_MM
        left = (self.width() - scale * (PAGE_SIZE_MM + robot_margin)) / 2 + scale * robot_margin
        paper = QtCore.QRectF(left, (self.height() - side) / 2, side, side)
        painter.setPen(QtGui.QPen(QtGui.QColor("#c1c9d4"), 1))
        painter.drawRect(paper.adjusted(-1, -1, 1, 1))
        self.renderer.render(painter, paper)
        if self.show_info:
            painter.setRenderHint(QtGui.QPainter.Antialiasing)
            painter.translate(paper.topLeft())
            painter.scale(side / PAGE_SIZE_MM, side / PAGE_SIZE_MM)
            self.draw_rulers(painter)
            painter.translate(PAGE_MARGIN_MM, PAGE_MARGIN_MM)
            self.draw_info(painter)

    @staticmethod
    def draw_rulers(painter):
        """Draw millimetre rulers outside all four page edges, in preview only."""
        painter.save()
        font = QtGui.QFont("DejaVu Sans")
        font.setPixelSize(3)
        painter.setFont(font)
        color = QtGui.QColor("#555555")
        for x, y, angle, direction in (
                (0, -0.8, 0, -1), (0, PAGE_SIZE_MM + 0.8, 0, 1),
                (-0.8, 0, 90, 1), (PAGE_SIZE_MM + 0.8, 0, 90, -1)):
            painter.save()
            painter.translate(x, y)
            painter.rotate(angle)
            painter.setPen(QtGui.QPen(color, 0.15))
            painter.drawLine(QtCore.QPointF(0, 0), QtCore.QPointF(PAGE_SIZE_MM, 0))
            label_y = 3.6 if direction > 0 else -7.6
            for millimetre in range(int(PAGE_SIZE_MM) + 1):
                centimetre = millimetre % 10 == 0
                length = 3 if centimetre else 2 if millimetre % 5 == 0 else 1
                painter.setPen(QtGui.QPen(color, 0.25 if centimetre else 0.15))
                painter.drawLine(QtCore.QPointF(millimetre, 0),
                                 QtCore.QPointF(millimetre, direction * length))
                if centimetre:
                    painter.drawText(QtCore.QRectF(millimetre - 4, label_y, 8, 4),
                                     QtCore.Qt.AlignCenter, str(millimetre // 10))
            painter.drawText(QtCore.QRectF(PAGE_SIZE_MM - 4, label_y, 8, 4),
                             QtCore.Qt.AlignCenter, "cm")
            painter.restore()
        painter.restore()

    def draw_info(self, painter):
        font = QtGui.QFont("DejaVu Sans")
        font.setPixelSize(3)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#075c88"))
        for index, (x, y) in enumerate(self.layout.fields):
            painter.drawText(QtCore.QRectF(x - 7, y - 4, 14, 8), QtCore.Qt.AlignCenter, str(index))
        for (name, marker_id), corners in self.layout.marker_corners.items():
            painter.setPen(QtGui.QPen(QtGui.QColor("#0087b8"), 0.35))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in corners]))
            center = corners.mean(axis=0)
            robot_corners = self.robot_marker_corners[(name, marker_id)]
            for index, ((x, y), position) in enumerate(zip(corners, robot_corners)):
                robot_x, robot_y, robot_z = numpy.asarray(position) * 1000
                text = f"{index}: X={robot_x:.2f}\nY={robot_y:.2f}\nZ={robot_z:.2f} mm"
                left_corner = x < center[0]
                rectangle = QtCore.QRectF(x - 21 if left_corner else x + 1, y - 6, 20, 12)
                alignment = QtCore.Qt.AlignRight if left_corner else QtCore.Qt.AlignLeft
                painter.drawText(rectangle, alignment | QtCore.Qt.AlignVCenter, text)
            bottom = corners[:, 1].max() + 6
            text = f"ArUco {marker_id} · {name.removeprefix('DICT_')}\n{MARKER_SIZE_MM:g} mm"
            painter.drawText(QtCore.QRectF(center[0] - 24, bottom, 48, 8), QtCore.Qt.AlignCenter, text)
        self.draw_robot_info(painter)

    @staticmethod
    def draw_robot_info(painter):
        origin = QtCore.QPointF(-PAGE_MARGIN_MM - ROBOT_LEFT_MM, BOARD_SIZE_MM / 2)
        front = origin + QtCore.QPointF(0, -ROBOT_FRONT_MM)
        left = origin + QtCore.QPointF(-ROBOT_LEFT_MM, 0)
        for direction, color, label in ((QtCore.QPointF(0, -43), "#d74440", "+X forward"),
                                        (QtCore.QPointF(-30, 0), "#24965b", "+Y left")):
            tip = origin + direction
            unit = direction / numpy.hypot(direction.x(), direction.y())
            across = QtCore.QPointF(-unit.y(), unit.x())
            painter.setPen(QtGui.QPen(QtGui.QColor(color), 0.6))
            painter.drawLine(origin, tip)
            painter.drawLine(tip, tip - unit * 3 + across * 1.5)
            painter.drawLine(tip, tip - unit * 3 - across * 1.5)
            painter.drawText(tip + QtCore.QPointF(1, -2), label)
        painter.setPen(QtGui.QPen(QtGui.QColor("#075c88"), 0.5))
        painter.setBrush(QtGui.QColor("white"))
        painter.drawEllipse(origin, 1.8, 1.8)
        painter.setBrush(QtGui.QColor("#075c88"))
        painter.drawEllipse(origin, 0.5, 0.5)
        painter.drawEllipse(front, 1, 1)
        painter.drawEllipse(left, 1, 1)
        painter.drawText(origin + QtCore.QPointF(-19, 8), "OpenMANIPULATOR-X")
        painter.drawText(origin + QtCore.QPointF(-19, 13), "Origin (0, 0, 0) · +Z up")
        painter.drawText(front + QtCore.QPointF(2, 5), f"Front ({ROBOT_FRONT_MM:g}, 0, 0) mm")
        painter.drawText(left + QtCore.QPointF(2, -5), f"Left (0, {ROBOT_LEFT_MM:g}, 0) mm")


class DesignWindow(QtWidgets.QMainWindow):
    def __init__(self, layout):
        super().__init__()
        self.svg = make_svg(layout)
        self.preview = BoardPreview(layout, self.svg)
        self.setWindowTitle(f"Ludo Board Designer — {PAGE_SIZE_MM:g} × {PAGE_SIZE_MM:g} mm")
        content = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(content)
        column.setContentsMargins(16, 16, 16, 12)
        toolbar = QtWidgets.QHBoxLayout()
        for extension in ("svg", "pdf"):
            button = QtWidgets.QPushButton(f"Save {extension.upper()}…")
            button.setMinimumHeight(36)
            button.clicked.connect(lambda _checked=False, extension=extension: self.save(extension))
            toolbar.addWidget(button)
        self.update_button = QtWidgets.QPushButton("Update robot coordinates")
        self.update_button.setMinimumHeight(36)
        self.update_button.setToolTip("Save robot-relative fields and markers to board.yaml.")
        self.update_button.clicked.connect(self.update_coordinates)
        toolbar.addWidget(self.update_button)
        toolbar.addStretch()
        self.info_button = QtWidgets.QPushButton("Show info")
        self.info_button.setCheckable(True)
        self.info_button.setMinimumHeight(36)
        self.info_button.setToolTip("Rulers, field IDs, marker coordinates, and robot axes. Preview only.")
        self.info_button.toggled.connect(self.toggle_info)
        toolbar.addWidget(self.info_button)
        column.addLayout(toolbar)
        summary = QtWidgets.QLabel(f"{PAGE_SIZE_MM:g} × {PAGE_SIZE_MM:g} mm   ·   {PAGE_MARGIN_MM:g} mm white border"
                                  f"   ·   {len(layout.fields)} fields   ·   {len(layout.marker_corners)} markers")
        column.addWidget(summary)
        self.robot_info = QtWidgets.QLabel(
            f"OpenMANIPULATOR-X: origin on page (−{ROBOT_LEFT_MM:g}, {PAGE_SIZE_MM / 2:g}) mm; "
            f"right side touches the left edge at (0, {PAGE_SIZE_MM / 2:g}) mm.\n"
            f"Robot front: ({ROBOT_FRONT_MM:g}, 0, 0) mm. "
            f"+X ↑ page up; +Y ← page left / away from center; +Z up from the page. Board Z = {BOARD_HEIGHT_MM:g} mm.")
        self.robot_info.setWordWrap(True)
        self.robot_info.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.robot_info.setVisible(False)
        column.addWidget(self.robot_info)
        column.addWidget(self.preview, 1)
        note = QtWidgets.QLabel("SVG and PDF contain the clean board. Print at 100% / Actual size on A3 or larger paper.")
        note.setWordWrap(True)
        column.addWidget(note)
        self.setCentralWidget(content)
        self.resize(920, 1000)
        self.close_shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("Q"), self)
        self.close_shortcut.activated.connect(self.close)
        self.statusBar().showMessage("Ready to export. Information overlays are preview-only.")

    def toggle_info(self, visible):
        self.preview.set_info_visible(visible)
        self.robot_info.setVisible(visible)
        self.info_button.setText("Hide info" if visible else "Show info")

    def update_coordinates(self):
        try:
            coordinates = update_robot_coordinates(self.preview.layout)
            self.statusBar().showMessage(
                f"Updated board.yaml: {len(coordinates['field_positions'])} fields, "
                f"{len(coordinates['aruco_markers'])} ArUco markers in robot metres. Restart board_calibrate.py to load them.")
        except (OSError, ValueError, KeyError, cv2.error) as error:
            QtWidgets.QMessageBox.critical(self, "Coordinate update failed", str(error))

    def save(self, extension):
        location = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.DownloadLocation)
        downloads = pathlib.Path(location) if location else pathlib.Path.home() / "Downloads"
        dialog = QtWidgets.QFileDialog(self, f"Save board as {extension.upper()}",
            str(downloads / f"board_design.{extension}"), f"{extension.upper()} files (*.{extension})")
        dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptSave)
        dialog.setDefaultSuffix(extension)
        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            path = pathlib.Path(dialog.selectedFiles()[0])
            try:
                if extension == "svg":
                    path.write_bytes(self.svg)
                else:  # The selected output format is PDF.
                    save_pdf(path, self.svg)
                self.statusBar().showMessage(f"Saved {path.name} — {PAGE_SIZE_MM:g} × {PAGE_SIZE_MM:g} mm, without information overlays.")
            except (OSError, ValueError, RuntimeError) as error:
                QtWidgets.QMessageBox.critical(self, "Export failed", str(error))


def main():
    previous = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QtCore.QLibraryInfo.location(QtCore.QLibraryInfo.PluginsPath)
    try:
        application = QtWidgets.QApplication([])
    finally:
        if previous is None:
            os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
        else:  # Restore the previously selected Qt plugin path.
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = previous
    application.setStyle("Fusion")
    try:
        window = DesignWindow(BoardLayout())
    except (OSError, ValueError, KeyError, cv2.error) as error:
        QtWidgets.QMessageBox.critical(None, "Cannot load board", str(error))
        return 1
    else:  # The board window was created successfully.
        window.show()
        return application.exec_()


if __name__ == "__main__":
    sys.exit(main())
