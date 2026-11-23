"""Render the printable pad and its fit on the robot, without moving hardware.

Usage: python make_preview.py [parameters.json]
Requires numpy, matplotlib and plotly. All geometry and dimensions use mm.
The HTML embeds Plotly and its meshes, so it also works offline.
"""

import html
import json
import math
import pathlib
import re
import sys
import xml.etree.ElementTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.pyplot
import matplotlib.ticker
import matplotlib.ticker
import mpl_toolkits.mplot3d.art3d
import numpy
import plotly.graph_objects
import plotly.io
import plotly.offline


REPOSITORY = pathlib.Path(__file__).resolve().parents[2]
VENDOR = pathlib.Path("/opt/ros/jazzy/share/open_manipulator_description")
JOINTS = {"joint1": 0.0, "joint2": -1.0, "joint3": 0.7, "joint4": 0.3,
          "gripper_left_joint": -0.011, "gripper_right_joint": -0.011}
PAD_COLOR = "#0b9ca7"
ROBOT_COLORS = {"link1": "#b7c0c9", "link2": "#364656", "link3": "#aeb8c2",
                "link4": "#b7c0c9", "link5": "#405365"}


def read_mesh(path):
    data = path.read_bytes()
    count = int.from_bytes(data[80:84], "little") if len(data) >= 84 else 0
    if len(data) == 84 + 50 * count:
        records = numpy.frombuffer(data, offset=84, dtype=numpy.dtype([
            ("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]))
        triangles = records["vertices"].astype(float)
    else:
        coordinates = re.findall(r"\bvertex\s+([^\s]+)\s+([^\s]+)\s+([^\s]+)", data.decode())
        triangles = numpy.asarray(coordinates, dtype=float).reshape(-1, 3, 3)
    if not len(triangles):
        raise ValueError(f"No triangles in {path}")
    vertices, inverse = numpy.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    return {"vertices": vertices, "faces": inverse.reshape(-1, 3)}


def rotation(axis, angle):
    axis = numpy.asarray(axis, dtype=float)
    axis /= numpy.linalg.norm(axis)
    x, y, z = axis
    cross = numpy.asarray([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return numpy.eye(3) * math.cos(angle) + (1 - math.cos(angle)) * numpy.outer(axis, axis) + math.sin(angle) * cross


def transform(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    matrix = numpy.eye(4)
    matrix[:3, :3] = (rotation((0, 0, 1), rpy[2]) @ rotation((0, 1, 0), rpy[1])
                       @ rotation((1, 0, 0), rpy[0]))
    matrix[:3, 3] = xyz
    return matrix


def origin(element):
    if element is None:
        return numpy.eye(4)
    xyz = [1000 * float(value) for value in element.get("xyz", "0 0 0").split()]
    rpy = [float(value) for value in element.get("rpy", "0 0 0").split()]
    return transform(xyz, rpy)


def moved(mesh, matrix):
    return {"vertices": mesh["vertices"] @ matrix[:3, :3].T + matrix[:3, 3],
            "faces": mesh["faces"]}


def item(name, mesh, color, side=0, opacity=1.0):
    return {"name": name, "mesh": mesh, "color": color, "side": side, "opacity": opacity}


def robot_geometry(pad, parameters):
    robot = xml.etree.ElementTree.parse(VENDOR / "urdf/open_manipulator_x/open_manipulator_x.urdf").getroot()
    pending = list(robot.findall("joint"))
    children = {joint.find("child").get("link") for joint in pending}
    placements = {link.get("name"): numpy.eye(4) for link in robot.findall("link")
                  if link.get("name") not in children}
    while pending:
        resolved = []
        for joint in pending:
            parent = joint.find("parent").get("link")
            if parent not in placements:
                continue
            matrix = origin(joint.find("origin"))
            axis = joint.find("axis")
            axis = [float(value) for value in axis.get("xyz", "1 0 0").split()] if axis is not None else [1, 0, 0]
            value = JOINTS.get(joint.get("name"), 0)
            motion = numpy.eye(4)
            if joint.get("type") == "revolute":
                motion[:3, :3] = rotation(axis, value)
            elif joint.get("type") == "prismatic":
                motion[:3, 3] = numpy.asarray(axis) * value * 1000
            placements[joint.find("child").get("link")] = placements[parent] @ matrix @ motion
            resolved.append(joint)
        if not resolved:
            raise ValueError("Could not resolve vendor URDF joint tree")
        for joint in resolved:
            pending.remove(joint)
    whole = []
    gripper = []
    for name in ROBOT_COLORS:
        link = robot.find(f"link[@name='{name}']")
        visual = link.find("visual")
        mesh_element = visual.find("geometry/mesh")
        filename = pathlib.Path(mesh_element.get("filename")).name
        mesh = read_mesh(VENDOR / "meshes/open_manipulator_x" / filename)
        visual_matrix = origin(visual.find("origin"))
        whole.append(item(name, moved(mesh, placements[name] @ visual_matrix), ROBOT_COLORS[name]))
        if name == "link5":
            gripper.append(item("Gripper body", moved(mesh, visual_matrix), ROBOT_COLORS[name]))
    for side, direction in (("left", 1), ("right", -1)):
        name = f"gripper_{side}_link"
        bare = read_mesh(REPOSITORY / f"src/ludo_player/config/meshes/gripper_{side}_palm_no_pads.stl")
        local = transform((parameters["rear_x_mm"], direction * 3.1, -direction * parameters["width_mm"] / 2),
                          (direction * math.pi / 2, 0, 0))
        gripper_frame = numpy.linalg.inv(placements["link5"]) @ placements[name]
        whole.append(item(f"{side.title()} finger", moved(bare, placements[name]), "#9ba8b4"))
        whole.append(item(f"{side.title()} pad", moved(pad, placements[name] @ local), PAD_COLOR))
        gripper.append(item(f"{side.title()} bare finger", moved(bare, gripper_frame), "#9ba8b4", direction, 0.65))
        gripper.append(item(f"{side.title()} pad", moved(pad, gripper_frame @ local), PAD_COLOR, direction))
    return whole, gripper


def mesh_trace(part):
    vertices = part["mesh"]["vertices"]
    faces = part["mesh"]["faces"]
    return plotly.graph_objects.Mesh3d(
        x=vertices[:, 0].tolist(), y=vertices[:, 1].tolist(), z=vertices[:, 2].tolist(),
        i=faces[:, 0].tolist(), j=faces[:, 1].tolist(), k=faces[:, 2].tolist(),
        color=part["color"], opacity=part["opacity"], name=part["name"],
        flatshading=True, showscale=False, meta={"side": part["side"]},
        hovertemplate=part["name"] + "<br>X %{x:.1f} mm<br>Y %{y:.1f} mm<br>Z %{z:.1f} mm<extra></extra>",
        lighting={"ambient": 0.5, "diffuse": 0.7, "specular": 0.15, "roughness": 0.8},
        lightposition={"x": 200, "y": -300, "z": 400})


def figure(parts, camera):
    result = plotly.graph_objects.Figure([mesh_trace(part) for part in parts])
    result.update_layout(
        margin={"l": 0, "r": 0, "b": 0, "t": 0}, paper_bgcolor="#f5f7f9", showlegend=False,
        scene={"aspectmode": "data", "camera": {"eye": camera}, "bgcolor": "#f5f7f9",
               "xaxis": {"title": "X (mm)", "backgroundcolor": "#f5f7f9"},
               "yaxis": {"title": "Y (mm)", "backgroundcolor": "#f5f7f9"},
               "zaxis": {"title": "Z (mm)", "backgroundcolor": "#f5f7f9"}},
        uirevision="keep-camera")
    return result


def add_bore_axes(result, parameters):
    for direction, side in ((1, "Left"), (-1, "Right")):
        base_y = direction * 10  # Joint origin at q=-11 mm.
        ys = [base_y + direction * 12, base_y + direction * (1 - parameters["thickness_mm"])]
        result.add_trace(plotly.graph_objects.Scatter3d(
            x=[81.7 + parameters["hole_x_mm"]] * 2, y=ys, z=[0, 0], mode="lines",
            line={"color": "#e78d20", "width": 5, "dash": "dash"},
            name=f"{side} screw axis", meta={"side": direction},
            hovertemplate=f"{side} mounting screw axis<extra></extra>"))


def write_html(destination, parameters, pad, whole, gripper):
    standalone = figure([item("Printable pad", pad, PAD_COLOR)], {"x": 1.4, "y": -1.6, "z": 1.5})
    closeup = figure(gripper, {"x": 1.7, "y": -1.1, "z": 1.2})
    add_bore_axes(closeup, parameters)
    assembled = figure(whole, {"x": 1.6, "y": -1.8, "z": 1.0})
    config = {"displaylogo": False, "responsive": True,
              "toImageButtonOptions": {"format": "png", "filename": "gripper_pad_view", "scale": 2}}
    plots = []
    for name, plot in (("pad-view", standalone), ("gripper-view", closeup), ("robot-view", assembled)):
        plots.append(plotly.io.to_html(plot, full_html=False, include_plotlyjs=False,
                                      config=config, div_id=name))
    gap_min = 2 * (21 - 11 + 3.1 - parameters["thickness_mm"])
    dimensions = html.escape(f'{parameters["length_mm"]:g} × {parameters["width_mm"]:g} × '
                             f'{parameters["thickness_mm"]:g} mm; print two identical pads')
    base = parameters["base_length_mm"]
    clearance = parameters["extension_start_height_mm"]
    description = html.escape(
        f'{base:g} mm base on the original mounting footprint; '
        f'{parameters["length_mm"] - base:g} mm forward overhang, '
        f'{parameters["thickness_mm"] - clearance:g} mm thick, '
        f'with {clearance:g} mm clear underneath.')
    page = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gripper pad — CAD preview</title><style>
*{box-sizing:border-box}body{margin:0;background:#f5f7f9;color:#1f303d;font:15px/1.5 system-ui,sans-serif}
main{max-width:1400px;margin:auto;padding:24px}h1{font-size:25px;margin:0 0 4px}p{margin:5px 0 14px}
nav{display:flex;gap:8px;flex-wrap:wrap;margin:18px 0}button{border:1px solid #b8c6cd;border-radius:7px;padding:9px 16px;background:white;color:#1f303d;font:inherit;cursor:pointer}
button[aria-selected=true]{background:#0b7783;border-color:#0b7783;color:white}.plotly-graph-div{height:65vh;min-height:390px;width:100%}
.panel{display:none;border:1px solid #d4dee3;border-radius:10px;overflow:hidden;background:white}.panel.active{display:block}
.caption,.controls{padding:12px 16px;margin:0}.caption{border-top:1px solid #d4dee3;color:#405565}.controls{display:flex;gap:16px;align-items:center;flex-wrap:wrap}
input{width:240px;accent-color:#0b7783}.note{color:#536875;font-size:13px;margin-top:14px}
</style><script>__PLOTLY__</script></head><body><main>
<h1>__DRAFT__Printable gripper pad</h1><p>__DIMENSIONS__</p>
<p>__PROFILE__</p>
__ASSUMPTIONS__
<nav aria-label="Preview views"><button data-view="pad" aria-selected="true">Pad</button><button data-view="gripper" aria-selected="false">Fitted gripper</button><button data-view="robot" aria-selected="false">Whole robot</button></nav>
<section id="pad-panel" class="panel active">__PAD__<p class="caption">Gripping side faces up. The large circular recess keeps the nut and washer below the gripping face; the screw head sits on the outside of the robot finger. Drag to rotate; scroll to zoom.</p></section>
<section id="gripper-panel" class="panel"><div class="controls"><label for="opening">Finger joint position</label><input id="opening" type="range" min="-11" max="20" step="0.25" value="-11"><output id="gap">q = −11 mm · pad gap __GAP__ mm</output></div>__GRIPPER__<p class="caption">Two identical pads fitted to the bare fingers. Orange dashed lines mark the aligned mounting-hole axes. Finger bodies are translucent so both pads remain visible. The slider changes this preview only.</p></section>
<section id="robot-panel" class="panel">__ROBOT__<p class="caption">Vendor robot model with the two new pads. Arm joints: 0, −1, 0.7, 0.3 radians; gripper joint: −0.011 m.</p></section>
<p class="note">Dimensions are in millimetres. Fit follows the installed ROBOTIS CAD meshes and assumes the original pads have been removed. Physical hole size, hardware clearance and flexible-material behaviour need a fitting check.</p>
<p class="note">Robot reference geometry: ROBOTIS open_manipulator_description, Apache License 2.0. Bare finger meshes are derived from that package; attribution and source details accompany the CAD files.</p>
</main><script>
const buttons=document.querySelectorAll('button[data-view]');
buttons.forEach(button=>button.addEventListener('click',()=>{buttons.forEach(other=>other.setAttribute('aria-selected',String(other===button)));document.querySelectorAll('.panel').forEach(panel=>panel.classList.toggle('active',panel.id===button.dataset.view+'-panel'));Plotly.Plots.resize(document.getElementById(button.dataset.view+'-view'));}));
const gripper=document.getElementById('gripper-view');
const starts=gripper.data.map(trace=>trace.meta&&trace.meta.side?Array.from(trace.y):null);
document.getElementById('opening').addEventListener('input',event=>{const q=Number(event.target.value);gripper.data.forEach((trace,index)=>{if(starts[index])Plotly.restyle(gripper,{y:[starts[index].map(value=>value+trace.meta.side*(q+11))]},[index]);});document.getElementById('gap').textContent='q = '+q.toFixed(2)+' mm · pad gap '+(__GAP__+2*(q+11)).toFixed(2)+' mm';});
</script></body></html>"""
    replacements = {"__PLOTLY__": plotly.offline.get_plotlyjs(), "__DIMENSIONS__": dimensions,
                    "__PROFILE__": description,
                    "__DRAFT__": "Draft — " if parameters.get("draft", True) else "",
                    "__ASSUMPTIONS__": ('<p class="note">Draft assumptions: '
                                         + html.escape(parameters["assumptions"]) + '</p>')
                    if parameters.get("draft", True) and parameters.get("assumptions") else "",
                    "__PAD__": plots[0], "__GRIPPER__": plots[1], "__ROBOT__": plots[2],
                    "__GAP__": f"{gap_min:g}"}
    for marker, value in replacements.items():
        page = page.replace(marker, value)
    (destination / "preview.html").write_text(page)


def draw_parts(axis, parts, elevation=24, azimuth=-55):
    bounds = []
    light = numpy.asarray([1, -2, 3], dtype=float)
    light /= numpy.linalg.norm(light)
    view = numpy.asarray([math.cos(math.radians(elevation)) * math.cos(math.radians(azimuth)),
                          math.cos(math.radians(elevation)) * math.sin(math.radians(azimuth)),
                          math.sin(math.radians(elevation))])
    for part in parts:
        mesh = part["mesh"]
        triangles = mesh["vertices"][mesh["faces"]]
        if "pad" in part["name"].lower():
            # Small facets keep matplotlib's depth ordering correct on a thin pad.
            while True:
                edges = numpy.roll(triangles, -1, axis=1) - triangles
                large = numpy.max(numpy.linalg.norm(edges, axis=2), axis=1) > 4
                if not large.any():
                    break
                selected = triangles[large]
                a, b, c = selected[:, 0], selected[:, 1], selected[:, 2]
                ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
                triangles = numpy.concatenate([triangles[~large], numpy.stack([a, ab, ca], axis=1),
                                                numpy.stack([ab, b, bc], axis=1),
                                                numpy.stack([ca, bc, c], axis=1),
                                                numpy.stack([ab, bc, ca], axis=1)])
        normals = numpy.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        sizes = numpy.linalg.norm(normals, axis=1)
        normals /= numpy.maximum(sizes[:, None], 1e-12)
        visible = normals @ view > 0
        triangles, normals = triangles[visible], normals[visible]
        brightness = 0.5 + 0.5 * numpy.clip(normals @ light, 0, 1)
        colors = numpy.asarray(matplotlib.colors.to_rgb(part["color"])) * brightness[:, None]
        collection = mpl_toolkits.mplot3d.art3d.Poly3DCollection(
            triangles, facecolors=colors, edgecolors="none", linewidths=0,
            antialiaseds=False, rasterized=True)
        axis.add_collection3d(collection)
        bounds.append(mesh["vertices"])
    vertices = numpy.concatenate(bounds)
    minimum, maximum = vertices.min(axis=0), vertices.max(axis=0)
    span = numpy.maximum(maximum - minimum, 1)
    for dimension, setter in enumerate((axis.set_xlim, axis.set_ylim, axis.set_zlim)):
        setter(minimum[dimension] - span[dimension] * 0.08, maximum[dimension] + span[dimension] * 0.08)
    axis.set_box_aspect(span)
    axis.set_xlabel("X (mm)", labelpad=12)
    axis.set_ylabel("Y (mm)", labelpad=10)
    axis.set_zlabel("Z (mm)", labelpad=8)
    for coordinate in (axis.xaxis, axis.yaxis, axis.zaxis):
        coordinate.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4))
    axis.view_init(elev=elevation, azim=azimuth)
    axis.set_facecolor("#f5f7f9")
    axis.grid(False)


def write_images(destination, parameters, pad, whole, gripper):
    figure = matplotlib.pyplot.figure(figsize=(16, 8), facecolor="#f5f7f9")
    closeup = figure.add_subplot(121, projection="3d")
    draw_parts(closeup, gripper)
    closeup.set_title("Fitted pads at the configured closing limit", pad=18)
    assembled = figure.add_subplot(122, projection="3d")
    draw_parts(assembled, whole)
    assembled.set_title("Pads on the OpenMANIPULATOR-X", pad=18)
    draft = "Draft — " if parameters.get("draft", True) else ""
    figure.suptitle(draft + f'{parameters["length_mm"]:g} × {parameters["width_mm"]:g} × '
                   f'{parameters["thickness_mm"]:g} mm — two identical printed pads', fontsize=17)
    gap = 2 * (21 - 11 + 3.1 - parameters["thickness_mm"])
    figure.text(0.5, 0.035, f'q = −0.011 m; modeled pad gap {gap:g} mm. Original rubber pads removed. '
                'Nominal CAD fit; verify on the physical gripper.', ha="center", fontsize=10)
    figure.subplots_adjust(left=0.02, right=0.98, bottom=0.1, top=0.87, wspace=0.03)
    figure.savefig(destination / "robot_preview.png", dpi=170)
    figure.savefig(destination / "robot_preview.pdf", dpi=170)
    matplotlib.pyplot.close(figure)
    figure = matplotlib.pyplot.figure(figsize=(10, 6), facecolor="#f5f7f9")
    axis = figure.add_subplot(111, projection="3d")
    draw_parts(axis, [item("Printable pad", pad, PAD_COLOR)], elevation=36, azimuth=-62)
    base = parameters["base_length_mm"]
    clearance = parameters["extension_start_height_mm"]
    axis.set_title(draft + f'Stepped pad — {base:g} mm base + '
                   f'{parameters["length_mm"] - base:g} mm forward overhang')
    figure.text(0.5, 0.035,
                f'Forward lip: {parameters["thickness_mm"] - clearance:g} mm thick; '
                f'{clearance:g} mm clear underneath. Nut and washer recessed below the gripping face.',
                ha="center", fontsize=10)
    figure.tight_layout()
    figure.savefig(destination / "pad_preview.png", dpi=170)
    matplotlib.pyplot.close(figure)


def main():
    parameters_path = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else pathlib.Path(__file__).with_name("parameters.json")
    parameters = json.loads(parameters_path.read_text())
    destination = parameters_path.parent
    pad = read_mesh(destination / "pad.stl")
    whole, gripper = robot_geometry(pad, parameters)
    write_html(destination, parameters, pad, whole, gripper)
    write_images(destination, parameters, pad, whole, gripper)
    print(json.dumps({"offline_html": str(destination / "preview.html"),
                      "pad_bounds_mm": numpy.ptp(pad["vertices"], axis=0).tolist(),
                      "model_minimum_pad_gap_mm": 2 * (21 - 11 + 3.1 - parameters["thickness_mm"]),
                      "whole_robot_triangle_count": sum(len(part["mesh"]["faces"]) for part in whole)}, indent=2))


if __name__ == "__main__":
    main()
