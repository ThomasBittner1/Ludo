"""Make dimensioned drawings of the stepped gripper pad, in millimetres."""

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot


INK = "#263e50"
FILL = "#dceff0"


def dimension(axis, start, end, label, text_offset=(0, 1.2), fontsize=10):
    axis.annotate("", xy=start, xytext=end,
                  arrowprops={"arrowstyle": "<->", "color": INK, "linewidth": 0.9})
    axis.text((start[0] + end[0]) / 2 + text_offset[0],
              (start[1] + end[1]) / 2 + text_offset[1], label,
              ha="center", va="center", fontsize=fontsize, color=INK,
              bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})


def profile(parameters):
    length = parameters["length_mm"]
    thickness = parameters["thickness_mm"]
    base = parameters["base_length_mm"]
    clearance = parameters["extension_start_height_mm"]
    return [(0, 0), (base, 0), (base, clearance), (length, clearance),
            (length, thickness), (0, thickness)]


def draw_section(axis, parameters):
    length = parameters["length_mm"]
    thickness = parameters["thickness_mm"]
    base = parameters["base_length_mm"]
    clearance = parameters["extension_start_height_mm"]
    hole_x = parameters["hole_x_mm"] - parameters["rear_x_mm"]
    hole_radius = parameters["hole_diameter_mm"] / 2
    recess_radius = parameters["recess_diameter_mm"] / 2
    wall = thickness - parameters["recess_depth_mm"]
    axis.add_patch(matplotlib.patches.Polygon(profile(parameters), closed=True,
                                              facecolor=FILL, edgecolor=INK, hatch="///", linewidth=1))
    opening = [(hole_x - hole_radius, 0), (hole_x - hole_radius, wall),
               (hole_x - recess_radius, wall), (hole_x - recess_radius, thickness),
               (hole_x + recess_radius, thickness), (hole_x + recess_radius, wall),
               (hole_x + hole_radius, wall), (hole_x + hole_radius, 0)]
    axis.add_patch(matplotlib.patches.Polygon(opening, closed=True, facecolor="white", edgecolor="none"))
    for indices in ((0, 1, 2, 3), (7, 6, 5, 4)):
        axis.plot([opening[index][0] for index in indices], [opening[index][1] for index in indices],
                  color=INK, linewidth=1)
    dimension(axis, (-3, 0), (-3, thickness), f"{thickness:g}", (-2, 0))
    dimension(axis, (length + 3, 0), (length + 3, clearance), f"{clearance:g}", (2, 0))
    dimension(axis, (length + 3, clearance), (length + 3, thickness),
              f"{thickness - clearance:g}", (2, 0))
    dimension(axis, (0, -3), (base, -3), f"{base:g} base", (0, -1.2))
    dimension(axis, (base, -3), (length, -3), f"{length - base:g} overhang", (0, -1.2))
    axis.plot([base, base], [-3.5, clearance], color="#95a3ad", linewidth=0.7, linestyle="--")
    axis.text(0, thickness + 3, "SECTION THROUGH SCREW AXIS", fontsize=11, weight="bold", color=INK)
    axis.set_xlim(-8, length + 9)
    axis.set_ylim(-6, thickness + 7)
    axis.set_aspect("equal")
    axis.axis("off")


def make_side_profile(destination, parameters):
    length = parameters["length_mm"]
    thickness = parameters["thickness_mm"]
    base = parameters["base_length_mm"]
    clearance = parameters["extension_start_height_mm"]
    lip = thickness - clearance
    hole_x = parameters["hole_x_mm"] - parameters["rear_x_mm"]
    figure, axis = matplotlib.pyplot.subplots(figsize=(12, 5.3))
    axis.add_patch(matplotlib.patches.Rectangle((0, -1), base, 1, facecolor="#a9b5be", edgecolor="none"))
    axis.add_patch(matplotlib.patches.Polygon(profile(parameters), closed=True,
                                              facecolor="#0b9ca7", edgecolor=INK, linewidth=1.5))
    axis.plot([hole_x, hole_x], [-1, thickness + 1], linestyle="-.", color="#80521d", linewidth=0.9)
    axis.text(base / 2, thickness / 2, "Base on original mounting area", ha="center", color="white", fontsize=11,
              bbox={"facecolor": "#0b9ca7", "edgecolor": "none", "pad": 0.3})
    axis.text((base + length) / 2, (clearance + thickness) / 2, "Forward lip", ha="center", color="white", fontsize=10)
    axis.text((base + length) / 2, clearance / 2, "clear", ha="center", color="#536875", fontsize=9)
    for x in (0, length):
        axis.plot([x, x], [thickness + 0.5, thickness + 5.5], color="#95a3ad", linewidth=0.7)
    dimension(axis, (0, thickness + 4), (length, thickness + 4), f"{length:g} mm total length")
    dimension(axis, (0, -4), (base, -4), f"{base:g} mm base", (0, -1.1))
    dimension(axis, (base, -4), (length, -4), f"{length - base:g} mm overhang", (0, -1.1))
    axis.plot([base, base], [-4.5, clearance], color="#95a3ad", linewidth=0.7, linestyle="--")
    dimension(axis, (-4, 0), (-4, thickness), f"{thickness:g} mm", (-2.4, 0))
    dimension(axis, (length + 3, 0), (length + 3, clearance), f"{clearance:g} mm clear", (5.5, 0), 9)
    dimension(axis, (length + 3, clearance), (length + 3, thickness), f"{lip:g} mm lip", (5.5, 0), 9)
    axis.set_xlim(-10, length + 14)
    axis.set_ylim(-7, thickness + 8)
    axis.set_aspect("equal")
    axis.axis("off")
    draft = "Draft — " if parameters.get("draft", False) else ""
    figure.suptitle(draft + "Pad side profile", fontsize=18, weight="bold", x=0.08, ha="left")
    figure.text(0.08, 0.045,
                f"Grey = original mounting surface. Pad width into the page: {parameters['width_mm']:g} mm. "
                "Dashed line = screw axis; holes shown in the separate section drawing.\n"
                f"The forward overhang contains material only from height {clearance:g} to {thickness:g} mm above the mounting face.",
                fontsize=10, color=INK, linespacing=1.5)
    figure.subplots_adjust(left=0.05, right=0.98, bottom=0.15, top=0.88)
    figure.savefig(destination / "pad_side_profile.png", dpi=180)
    figure.savefig(destination / "pad_side_profile.svg")
    matplotlib.pyplot.close(figure)


def main():
    parameters_path = pathlib.Path(sys.argv[1]).resolve()
    parameters = json.loads(parameters_path.read_text())
    destination = parameters_path.parent
    length = parameters["length_mm"]
    width = parameters["width_mm"]
    thickness = parameters["thickness_mm"]
    base = parameters["base_length_mm"]
    clearance = parameters["extension_start_height_mm"]
    hole_x = parameters["hole_x_mm"] - parameters["rear_x_mm"]
    hole_radius = parameters["hole_diameter_mm"] / 2
    recess_radius = parameters["recess_diameter_mm"] / 2
    recess_depth = parameters["recess_depth_mm"]
    figure = matplotlib.pyplot.figure(figsize=(11.69, 8.27))
    axis = figure.add_axes((0.08, 0.43, 0.84, 0.40))
    axis.add_patch(matplotlib.patches.Rectangle((0, 0), length, width,
                                                facecolor=FILL, edgecolor=INK, linewidth=1.3))
    for circle_radius, style in ((recess_radius, "-"), (hole_radius, "--")):
        axis.add_patch(matplotlib.patches.Circle((hole_x, width / 2), circle_radius,
                                                fill=False, linestyle=style, edgecolor=INK))
    axis.plot([hole_x, hole_x], [-1, width + 1], "-.", color="#9a6363", linewidth=0.7)
    axis.plot([hole_x - recess_radius - 2, hole_x + recess_radius + 2],
              [width / 2, width / 2], "-.", color="#9a6363", linewidth=0.7)
    axis.plot([base, base], [0, width], linestyle="--", color="#7c929e", linewidth=0.8)
    axis.text(base + 1, width - 1.5, "step underneath", fontsize=8, color="#536875")
    for x in (0, length):
        axis.plot([x, x], [width + 0.5, width + 6], color="#95a3ad", linewidth=0.7)
    dimension(axis, (0, width + 4), (length, width + 4), f"{length:g}")
    for y in (0, width):
        axis.plot([length + 0.5, length + 7], [y, y], color="#95a3ad", linewidth=0.7)
    dimension(axis, (length + 5, 0), (length + 5, width), f"{width:g}", (2, 0))
    dimension(axis, (0, -4), (hole_x, -4), f"{hole_x:g} to hole center", (0, -1.2))
    axis.annotate(f"Through hole Ø{2 * hole_radius:g}\nRecess Ø{2 * recess_radius:g} × {recess_depth:g} deep",
                  xy=(hole_x + recess_radius, width / 2),
                  xytext=(hole_x + recess_radius + 3, width / 2 - 2),
                  arrowprops={"arrowstyle": "->", "color": INK}, fontsize=10)
    axis.text(0, width + 9, "GRIPPING FACE", fontsize=11, weight="bold", color=INK)
    axis.set_xlim(-5, length + 12)
    axis.set_ylim(-9, width + 12)
    axis.set_aspect("equal")
    axis.axis("off")

    section = figure.add_axes((0.08, 0.20, 0.84, 0.22))
    draw_section(section, parameters)
    draft = parameters.get("draft", False)
    title = ("DRAFT — " if draft else "") + "OpenMANIPULATOR-X — stepped gripper pad"
    figure.text(0.08, 0.94, title, fontsize=17, weight="bold")
    figure.text(0.08, 0.90, "All dimensions in mm · Print 2 identical copies · Drawing not to scale", fontsize=11)
    figure.text(0.08, 0.12,
                f"{base:g} mm base fills the original mounting footprint. "
                f"Overhang underside starts {clearance:g} mm above the mounting face.\n"
                f"Hole at ({hole_x:g}, {width / 2:g}) in print coordinates. "
                f"Remaining material under recess: {thickness - recess_depth:g} mm.\n"
                "Flexible TPU; printer shop to confirm grade, fit allowance and fastener seating before production.",
                fontsize=10, linespacing=1.5)
    if draft:
        figure.text(0.08, 0.045,
                    f"DRAFT: {base:g} mm base + {length - base:g} mm forward overhang = {length:g} mm total.\n"
                    f"Overhang thickness: {thickness - clearance:g} mm; empty space below overhang: {clearance:g} mm.",
                    fontsize=9, color="#80521d", linespacing=1.4)
    figure.savefig(destination / "pad_dimensions.pdf")
    figure.savefig(destination / "pad_dimensions.png", dpi=170)
    matplotlib.pyplot.close(figure)
    make_side_profile(destination, parameters)


if __name__ == "__main__":
    main()
