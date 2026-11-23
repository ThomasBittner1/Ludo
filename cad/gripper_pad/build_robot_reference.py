"""Create a FreeCAD robot reference, optionally with the new pad fitted.

Uses the installed ROBOTIS URDF and the unmodified bare-palm meshes in this
repository. The references are visualization meshes, not printable robot parts.
Run with FreeCAD's bundled Python; pass a pad output directory to fit its STEP.
"""

import argparse
import json
import math
import os
import pathlib
import xml.etree.ElementTree

import FreeCAD
import Mesh
import Part


ROOT = pathlib.Path(__file__).resolve().parents[2]
VENDOR = pathlib.Path("/opt/ros/jazzy/share/open_manipulator_description")
ARM_ANGLES = {"joint1": 0.0, "joint2": -1.0, "joint3": 0.7, "joint4": 0.3}
GRIPPER_POSITION = -0.011


def origin_placement(element):
    if element is None:
        return FreeCAD.Placement()
    xyz = [float(value) * 1000 for value in element.get("xyz", "0 0 0").split()]
    roll, pitch, yaw = [math.degrees(float(value)) for value in element.get("rpy", "0 0 0").split()]
    rotation = FreeCAD.Rotation(FreeCAD.Vector(0, 0, 1), yaw)
    rotation = rotation.multiply(FreeCAD.Rotation(FreeCAD.Vector(0, 1, 0), pitch))
    rotation = rotation.multiply(FreeCAD.Rotation(FreeCAD.Vector(1, 0, 0), roll))
    return FreeCAD.Placement(FreeCAD.Vector(*xyz), rotation)


def link_placements(robot):
    children = {joint.find("child").get("link") for joint in robot.findall("joint")}
    placements = {link.get("name"): FreeCAD.Placement()
                  for link in robot.findall("link") if link.get("name") not in children}
    joints = list(robot.findall("joint"))
    while joints:
        progressed = False
        for joint in list(joints):
            parent = joint.find("parent").get("link")
            if parent not in placements:
                continue
            relative = origin_placement(joint.find("origin"))
            axis_element = joint.find("axis")
            axis = FreeCAD.Vector(*[float(value) for value in axis_element.get("xyz", "1 0 0").split()]) \
                if axis_element is not None else FreeCAD.Vector(1, 0, 0)
            motion = FreeCAD.Placement()
            if joint.get("type") in ("revolute", "continuous"):
                motion.Rotation = FreeCAD.Rotation(axis, math.degrees(ARM_ANGLES.get(joint.get("name"), 0)))
            elif joint.get("type") == "prismatic":
                motion.Base = axis * (GRIPPER_POSITION * 1000)
            child = joint.find("child").get("link")
            placements[child] = placements[parent].multiply(relative).multiply(motion)
            joints.remove(joint)
            progressed = True
        if not progressed:
            raise RuntimeError("URDF joint tree could not be resolved.")
    return placements


def add_bounds(bounds, box, placement):
    for x in (box.XMin, box.XMax):
        for y in (box.YMin, box.YMax):
            for z in (box.ZMin, box.ZMax):
                bounds.add(placement.multVec(FreeCAD.Vector(x, y, z)))


def frame_view(bounds):
    """Frame the saved camera without requiring an offscreen OpenGL render."""
    import FreeCADGui
    import pivy.coin

    view = FreeCADGui.activeDocument().activeView()
    camera = view.getCameraNode()
    rotation = FreeCAD.Rotation(FreeCAD.Vector(0, 0, 1), 45).multiply(
        FreeCAD.Rotation(FreeCAD.Vector(1, 0, 0), math.degrees(math.acos(1 / math.sqrt(3)))))
    camera.orientation.setValue(*rotation.Q)
    distance = max(bounds.DiagonalLength * 2, 100)
    position = bounds.Center + rotation.multVec(FreeCAD.Vector(0, 0, distance))
    camera.position.setValue(position.x, position.y, position.z)
    camera.focalDistance.setValue(distance)
    camera.nearDistance.setValue(0.1)
    camera.farDistance.setValue(distance * 5)
    if hasattr(camera, "height"):
        camera.height.setValue(max(bounds.DiagonalLength * 1.2, 50))


def build(destination, gripper_only=False):
    robot = xml.etree.ElementTree.parse(VENDOR / "urdf/open_manipulator_x/open_manipulator_x.urdf").getroot()
    placements = link_placements(robot)
    frame = placements["link5"].inverse() if gripper_only else FreeCAD.Placement()
    document = FreeCAD.newDocument("RobotReference")
    bounds = FreeCAD.BoundBox()
    robot_group = document.addObject("App::DocumentObjectGroup", "RobotMeshes")
    robot_group.Label = "ROBOTIS reference meshes — not for printing"
    for link in robot.findall("link"):
        name = link.get("name")
        if gripper_only and name not in ("link5", "gripper_left_link", "gripper_right_link"):
            continue
        for index, visual in enumerate(link.findall("visual")):
            geometry = visual.find("geometry/mesh")
            if geometry is None:
                continue
            if name in ("gripper_left_link", "gripper_right_link"):
                mesh_path = ROOT / "src/ludo_player/config/meshes" / name.replace("_link", "_palm_no_pads.stl")
            else:
                mesh_path = VENDOR / geometry.get("filename").split("open_manipulator_description/", 1)[-1]
            feature = document.addObject("Mesh::Feature", f"{name}_{index}")
            feature.Label = name + " (reference)"
            mesh = Mesh.Mesh(str(mesh_path))
            local_box = mesh.BoundBox
            feature.Mesh = mesh
            feature.Placement = frame.multiply(placements[name]).multiply(origin_placement(visual.find("origin")))
            add_bounds(bounds, local_box, feature.Placement)
            robot_group.addObject(feature)
            if feature.ViewObject:
                feature.ViewObject.ShapeColor = (0.65, 0.68, 0.71)
    for side, sign in (("left", 1), ("right", -1)):
        guide = document.addObject("Part::Cylinder", "NominalBore" + side.title())
        guide.Label = f"{side}: nominal bore Ø2.8 mm / 6.5 mm deep"
        guide.Radius = 1.4
        guide.Height = 6.5
        local = FreeCAD.Placement(FreeCAD.Vector(51.8, sign * 3.1, 0),
                                  FreeCAD.Rotation(FreeCAD.Vector(0, 0, 1), FreeCAD.Vector(0, sign, 0)))
        guide.Placement = frame.multiply(placements[f"gripper_{side}_link"]).multiply(local)
        robot_group.addObject(guide)
        if guide.ViewObject:
            guide.ViewObject.ShapeColor = (0.95, 0.25, 0.1)
            guide.ViewObject.Transparency = 65
            guide.ViewObject.Visibility = False
    parameters_path = destination / "parameters.json"
    has_pads = parameters_path.exists() and (destination / "pad.step").exists()
    if parameters_path.exists() and not has_pads:
        raise FileNotFoundError("Generate pad.step with build_pad.py before building the fitted robot.")
    if has_pads:
        parameters = json.loads(parameters_path.read_text())
        shape = Part.Shape()
        shape.read(str(destination / "pad.step"))
        local_pad_box = shape.BoundBox
        for side, sign in (("left", 1), ("right", -1)):
            pad = document.addObject("Part::Feature", "NewPad" + side.title())
            pad.Label = side + " — stepped pad"
            pad.Shape = shape
            local = FreeCAD.Placement(
                FreeCAD.Vector(parameters["rear_x_mm"], sign * 3.1, -sign * parameters["width_mm"] / 2),
                FreeCAD.Rotation(FreeCAD.Vector(1, 0, 0), sign * 90))
            pad.Placement = frame.multiply(placements[f"gripper_{side}_link"]).multiply(local)
            add_bounds(bounds, local_pad_box, pad.Placement)
            if pad.ViewObject:
                pad.ViewObject.ShapeColor = (0.09, 0.55, 0.61)
                pad.ViewObject.Visibility = True
    document.recompute()
    destination.mkdir(parents=True, exist_ok=True)
    if gripper_only:
        filename = "gripper_closeup.FCStd" if has_pads else "gripper_reference.FCStd"
    else:
        filename = "robot_with_pads.FCStd" if has_pads else "robot_reference.FCStd"
    document.Label = ("Stepped gripper with pads" if gripper_only else "Robot with stepped pads") \
        if has_pads else "Bare robot reference"
    frame_view(bounds)
    document.saveAs(str(destination / filename))
    print("Saved", destination / filename)
    return document


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", type=pathlib.Path,
                        default=pathlib.Path(__file__).parent / "reference")
    parser.add_argument("--gripper-only", action="store_true")
    arguments = parser.parse_args()
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    import FreeCADGui

    FreeCADGui.showMainWindow()
    build(arguments.destination.resolve(), arguments.gripper_only)
