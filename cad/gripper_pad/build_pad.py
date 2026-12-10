"""Build an editable FreeCAD pad and millimetre STEP/STL exports.

Edit PARAMETERS below, then run with FreeCAD's bundled Python.
Use --export-robot to also update the ROS mesh and physical properties.
Use --with-robot to also generate robot_with_pads.FCStd for viewing the fit.
"""

import argparse
import json
import math
import os
import pathlib
import shutil
import tempfile
import xml.etree.ElementTree

import FreeCAD
import Import
import Mesh
import MeshPart
import Part
import Sketcher


PARAMETERS = {
    "length_mm": 92.0,
    "base_length_mm": 37.0,
    "extension_start_height_mm": 8.0,
    "width_mm": 15.0,
    "thickness_mm": 12.0,
    "hole_diameter_mm": 3.0,
    "recess_diameter_mm": 7.0,
    "recess_depth_mm": 9.5,
    "rear_x_mm": 26.2,
    "hole_x_mm": 51.8,
    "design_status": "Stepped pad: 37 mm base plus 55 mm forward overhang; lip at height 8 to 12 mm",
}

ROBOT_JOINT_POSITIONS = {
    "joint1": 0.0, "joint2": -1.0, "joint3": 0.7, "joint4": 0.3,
    "gripper_left_joint": 0.0,  # Metres; right finger follows the URDF mimic joint.
}


def save_document(document, destination):
    """Replace a generated document without accumulating FreeCAD backups."""
    with tempfile.TemporaryDirectory(prefix=".gripper-pad-", dir=destination.parent) as temporary_directory:
        cad_path = pathlib.Path(temporary_directory) / destination.name
        document.saveAs(str(cad_path))
        cad_path.replace(destination)


def rectangle_sketch(body, name, length, width, length_expression):
    sketch = body.newObject("Sketcher::SketchObject", name)
    points = [(0, 0), (length, 0), (length, width), (0, width)]
    for index, point in enumerate(points):
        following = points[(index + 1) % 4]
        sketch.addGeometry(Part.LineSegment(FreeCAD.Vector(*point, 0),
                                           FreeCAD.Vector(*following, 0)), False)
    for index in range(4):
        sketch.addConstraint(Sketcher.Constraint("Coincident", index, 2,
                                                (index + 1) % 4, 1))
        sketch.addConstraint(Sketcher.Constraint("Horizontal" if index % 2 == 0 else "Vertical", index))
    sketch.addConstraint(Sketcher.Constraint("Coincident", 0, 1, -1, 1))
    index = sketch.addConstraint(Sketcher.Constraint("Distance", 0, length))
    sketch.renameConstraint(index, "Length")
    sketch.setExpression("Constraints.Length", length_expression)
    index = sketch.addConstraint(Sketcher.Constraint("Distance", 1, width))
    sketch.renameConstraint(index, "Width")
    sketch.setExpression("Constraints.Width", "Parameters.PadWidth")
    return sketch


def circle_sketch(body, name, parameters, diameter_key):
    sketch = body.newObject("Sketcher::SketchObject", name)
    sketch.Placement.Base.z = parameters["thickness_mm"]
    sketch.setExpression("Placement.Base.z", "Parameters.PadThickness")
    center_x = parameters["hole_x_mm"] - parameters["rear_x_mm"]
    center_y = parameters["width_mm"] / 2
    radius = parameters[diameter_key] / 2
    sketch.addGeometry(Part.Circle(FreeCAD.Vector(center_x, center_y, 0),
                                  FreeCAD.Vector(0, 0, 1), radius), False)
    constraints = [
        (Sketcher.Constraint("DistanceX", 0, 3, center_x), "CenterX",
         "Parameters.HoleX - Parameters.RearX"),
        (Sketcher.Constraint("DistanceY", 0, 3, center_y), "CenterY",
         "Parameters.PadWidth / 2"),
        (Sketcher.Constraint("Diameter", 0, radius * 2), "Diameter",
         "Parameters.HoleDiameter" if diameter_key == "hole_diameter_mm" else "Parameters.RecessDiameter"),
    ]
    for constraint, name, expression in constraints:
        index = sketch.addConstraint(constraint)
        sketch.renameConstraint(index, name)
        sketch.setExpression("Constraints." + name, expression)
    return sketch


def make_parameters(document, parameters):
    sheet = document.addObject("Spreadsheet::Sheet", "Parameters")
    rows = [
        ("PadLength", "length_mm", "Overall forward length"),
        ("BaseLength", "base_length_mm", "Length occupying the original mounting recess"),
        ("PadWidth", "width_mm", "Vertical width on robot"),
        ("PadThickness", "thickness_mm", "Inward pad thickness"),
        ("ExtensionStartHeight", "extension_start_height_mm", "Underside of forward lip above mounting face"),
        ("HoleDiameter", "hole_diameter_mm", "Printed clearance; nominal robot bore is 2.8 mm"),
        ("RecessDiameter", "recess_diameter_mm", "Nut/washer recess on gripping side"),
        ("RecessDepth", "recess_depth_mm", "Depth measured from gripping side"),
        ("RearX", "rear_x_mm", "Rear edge in gripper finger coordinates"),
        ("HoleX", "hole_x_mm", "Robot bore center in gripper finger coordinates"),
    ]
    sheet.set("A1", "Dimension")
    sheet.set("B1", "Value (mm)")
    sheet.set("C1", "Description")
    for row, (alias, key, description) in enumerate(rows, 2):
        sheet.set(f"A{row}", alias)
        sheet.set(f"B{row}", f"{parameters[key]} mm")
        sheet.setAlias(f"B{row}", alias)
        sheet.set(f"C{row}", description)
    sheet.setColumnWidth("A", 150)
    sheet.setColumnWidth("B", 115)
    sheet.setColumnWidth("C", 420)
    return sheet


def build(parameters, destination):
    document = FreeCAD.newDocument("GripperPad")
    document.Label = (f"Stepped gripper pad — {parameters['base_length_mm']:g} mm base, "
                      f"{parameters['extension_start_height_mm']:g}–{parameters['thickness_mm']:g} mm lip")
    make_parameters(document, parameters)
    body = document.addObject("PartDesign::Body", "PadBody")
    body.Label = "Printable pad — print two identical copies"
    body.addProperty("App::PropertyString", "DesignStatus", "Design")
    body.DesignStatus = parameters.get("design_status", "")
    body.addProperty("App::PropertyString", "Assumptions", "Design")
    body.Assumptions = parameters.get("assumptions", "")
    outline = rectangle_sketch(body, "BaseOutline", parameters["base_length_mm"],
                               parameters["width_mm"], "Parameters.BaseLength")
    document.recompute()
    extrusion = body.newObject("PartDesign::Pad", "PadThickness")
    extrusion.Profile = outline
    extrusion.Length = parameters["thickness_mm"]
    extrusion.setExpression("Length", "Parameters.PadThickness")
    document.recompute()
    lip_outline = rectangle_sketch(
        body, "ForwardLipOutline", parameters["length_mm"] - parameters["base_length_mm"],
        parameters["width_mm"], "Parameters.PadLength - Parameters.BaseLength")
    lip_outline.Placement.Base = FreeCAD.Vector(
        parameters["base_length_mm"], 0, parameters["extension_start_height_mm"])
    lip_outline.setExpression("Placement.Base.x", "Parameters.BaseLength")
    lip_outline.setExpression("Placement.Base.z", "Parameters.ExtensionStartHeight")
    document.recompute()
    lip = body.newObject("PartDesign::Pad", "ForwardLip")
    lip.Label = (f"Forward lip — height {parameters['extension_start_height_mm']:g} "
                 f"to {parameters['thickness_mm']:g} mm")
    lip.Profile = lip_outline
    lip.Length = parameters["thickness_mm"] - parameters["extension_start_height_mm"]
    lip.setExpression("Length", "Parameters.PadThickness - Parameters.ExtensionStartHeight")
    lip.Refine = True
    document.recompute()
    hole_sketch = circle_sketch(body, "BoltHoleSketch", parameters, "hole_diameter_mm")
    document.recompute()
    hole = body.newObject("PartDesign::Pocket", "BoltThroughHole")
    hole.Profile = hole_sketch
    hole.Type = 1  # Through all, towards the mounting face.
    document.recompute()
    recess_sketch = circle_sketch(body, "RecessSketch", parameters, "recess_diameter_mm")
    document.recompute()
    recess = body.newObject("PartDesign::Pocket", "RecessedNutAndWasher")
    recess.Profile = recess_sketch
    recess.Length = parameters["recess_depth_mm"]
    recess.setExpression("Length", "Parameters.RecessDepth")
    document.recompute()
    for feature in (extrusion, lip, hole, recess):
        if feature.Shape.isNull() or not feature.Shape.isValid() or len(feature.Shape.Solids) != 1:
            raise RuntimeError(f"Invalid CAD feature: {feature.Name}; {feature.State}")
    body.Tip = recess
    for feature in (outline, extrusion, lip_outline, lip, hole_sketch, hole, recess_sketch):
        if feature.ViewObject:
            feature.ViewObject.Visibility = False
    if recess.ViewObject:
        recess.ViewObject.ShapeColor = (0.09, 0.55, 0.61)
        recess.ViewObject.Visibility = True
    if body.ViewObject:
        body.ViewObject.Visibility = True
    document.recompute()
    destination.mkdir(parents=True, exist_ok=True)
    import FreeCADGui

    FreeCADGui.activeDocument().activeView().viewAxonometric()
    FreeCADGui.activeDocument().activeView().fitAll()
    save_document(document, destination / "pad.FCStd")
    Import.export([body], str(destination / "pad.step"))
    mesh = MeshPart.meshFromShape(Shape=recess.Shape, LinearDeflection=0.03,
                                  AngularDeflection=0.12, Relative=False)
    mesh.write(str(destination / "pad.stl"))
    print_mesh = Mesh.Mesh(mesh)
    print_mesh.transform(FreeCAD.Matrix(
        1, 0, 0, 0,
        0, 0, 1, 0,
        0, -1, 0, parameters["width_mm"],
        0, 0, 0, 1))
    print_mesh.write(str(destination / "pad_print_orientation.stl"))
    shape = recess.Shape
    report = {
        "cad_valid": shape.isValid(),
        "solid_count": len(shape.Solids),
        "volume_mm3": shape.Volume,
        "bounds_mm": [shape.BoundBox.XLength, shape.BoundBox.YLength, shape.BoundBox.ZLength],
        "mesh_closed": mesh.isSolid(),
        "triangle_count": mesh.CountFacets,
        "remaining_material_under_recess_mm": parameters["thickness_mm"] - parameters["recess_depth_mm"],
        "base_length_mm": parameters["base_length_mm"],
        "overhang_length_mm": parameters["length_mm"] - parameters["base_length_mm"],
        "overhang_underside_height_mm": parameters["extension_start_height_mm"],
        "overhang_thickness_mm": parameters["thickness_mm"] - parameters["extension_start_height_mm"],
        "print_orientation_bounds_mm": [print_mesh.BoundBox.XLength, print_mesh.BoundBox.YLength,
                                         print_mesh.BoundBox.ZLength],
        "design_status": parameters.get("design_status", ""),
    }
    if not mesh.isSolid() or not print_mesh.isSolid():
        raise RuntimeError("Exported meshes must be closed solids.")
    print(json.dumps(report, indent=2))
    return document, body


def origin_placement(element):
    """Convert a URDF origin (metres/radians) to a CAD placement (mm/degrees)."""
    if element is None:
        return FreeCAD.Placement()
    else:  # The URDF origin specifies a translation and rotation.
        xyz = [float(value) * 1000 for value in element.get("xyz", "0 0 0").split()]
        roll, pitch, yaw = [math.degrees(float(value))
                            for value in element.get("rpy", "0 0 0").split()]
        rotation = FreeCAD.Rotation(FreeCAD.Vector(0, 0, 1), yaw).multiply(
            FreeCAD.Rotation(FreeCAD.Vector(0, 1, 0), pitch)).multiply(
            FreeCAD.Rotation(FreeCAD.Vector(1, 0, 0), roll))
        return FreeCAD.Placement(FreeCAD.Vector(*xyz), rotation)


def robot_link_placements(robot):
    children = {joint.find("child").get("link") for joint in robot.findall("joint")}
    placements = {link.get("name"): FreeCAD.Placement()
                  for link in robot.findall("link") if link.get("name") not in children}
    joints = list(robot.findall("joint"))
    while joints:
        for joint in list(joints):
            parent = joint.find("parent").get("link")
            if parent in placements:
                value = ROBOT_JOINT_POSITIONS.get(joint.get("name"), 0.0)
                mimic = joint.find("mimic")
                if mimic is not None:
                    value = (ROBOT_JOINT_POSITIONS[mimic.get("joint")] *
                             float(mimic.get("multiplier", "1")) + float(mimic.get("offset", "0")))
                limit = joint.find("limit")
                if limit is not None and not float(limit.get("lower")) <= value <= float(limit.get("upper")):
                    raise ValueError(f"Preview joint outside its limits: {joint.get('name')}")
                axis_element = joint.find("axis")
                axis = FreeCAD.Vector(*[float(component) for component in
                                        axis_element.get("xyz", "1 0 0").split()]) \
                    if axis_element is not None else FreeCAD.Vector(1, 0, 0)
                motion = FreeCAD.Placement()
                if joint.get("type") in ("revolute", "continuous"):
                    motion.Rotation = FreeCAD.Rotation(axis, math.degrees(value))
                elif joint.get("type") == "prismatic":
                    motion.Base = axis * (value * 1000)
                placements[joint.find("child").get("link")] = placements[parent].multiply(
                    origin_placement(joint.find("origin"))).multiply(motion)
                joints.remove(joint)
                break
        else:  # No joint could be resolved during this pass.
            raise ValueError("Robot URDF has an unresolved joint tree.")
    return placements


def build_robot_assembly(parameters, destination, pad_shape):
    """Embed the reference robot and two linked copies of the generated pad."""
    import FreeCADGui
    import pivy.coin

    root = pathlib.Path(__file__).resolve().parents[2]
    config = root / "src/ludo_player/config"
    vendor = pathlib.Path("/opt/ros/jazzy/share/open_manipulator_description")
    robot = xml.etree.ElementTree.parse(
        vendor / "urdf/open_manipulator_x/open_manipulator_x.urdf").getroot()
    placements = robot_link_placements(robot)
    gripper = xml.etree.ElementTree.parse(config / "gripper.xacro").getroot()
    mounting_face = float(gripper.find(
        "{http://www.ros.org/wiki/xacro}property[@name='pad_mounting_face_y']").get("value")) * 1000
    document = FreeCAD.newDocument("RobotWithPads")
    document.Label = "Robot with fitted gripper pads"
    document.Comment = "ROBOTIS reference geometry with two replacement pads; regenerate with build_pad.py --with-robot."
    robot_group = document.addObject("App::DocumentObjectGroup", "RobotLinks")
    robot_group.Label = "Robot links (reference)"
    robot_group.addProperty("App::PropertyString", "Source", "Attribution")
    robot_group.Source = "ROBOTIS open_manipulator_description 4.1.3; https://github.com/ROBOTIS-GIT/open_manipulator"
    robot_group.addProperty("App::PropertyString", "Authors", "Attribution")
    robot_group.Authors = "Hye-Jong KIM, Sungho Woo, Wonho Yun and Woojin Wie"
    robot_group.addProperty("App::PropertyString", "License", "Attribution")
    robot_group.License = (config / "meshes/LICENSE-ROBOTIS.txt").read_text()
    bounds = FreeCAD.BoundBox()
    for link in robot.findall("link"):
        name = link.get("name")
        for index, visual in enumerate(link.findall("visual")):
            geometry = visual.find("geometry/mesh")
            if geometry is not None:
                if name in ("gripper_left_link", "gripper_right_link"):
                    mesh_path = config / "meshes" / name.replace("_link", "_palm_no_pads.stl")
                else:  # This visual uses an existing vendor mesh.
                    mesh_path = vendor / geometry.get("filename").split("open_manipulator_description/", 1)[1]
                feature = document.addObject("Mesh::Feature", f"{name}_{index}")
                feature.Label = name
                mesh = Mesh.Mesh(str(mesh_path))
                # Vendor STL coordinates are mm; URDF mesh scales convert them to metres.
                scale = [float(value) * 1000 for value in geometry.get("scale", "1 1 1").split()]
                matrix = FreeCAD.Matrix()
                matrix.scale(*scale)
                mesh.transform(matrix)
                mesh.transform(placements[name].multiply(origin_placement(visual.find("origin"))).toMatrix())
                feature.Mesh = mesh
                feature.ViewObject.ShapeColor = (0.65, 0.68, 0.71)
                robot_group.addObject(feature)
                bounds.add(mesh.BoundBox)
    source = document.addObject("Part::Feature", "PadGeometry")
    source.Label = "Pad geometry (shared by both fingers)"
    source.Shape = pad_shape.copy()
    source.ViewObject.ShapeColor = (0.09, 0.55, 0.61)
    source.ViewObject.Visibility = False
    pads = document.addObject("App::DocumentObjectGroup", "Pads")
    pads.Label = "Fitted pads"
    for side, sign in (("left", 1), ("right", -1)):
        pad = document.addObject("App::Link", "Pad" + side.title())
        pad.Label = side.title() + " pad"
        pad.setLink(source)
        local = FreeCAD.Placement(
            FreeCAD.Vector(parameters["rear_x_mm"], sign * mounting_face,
                           -sign * parameters["width_mm"] / 2),
            FreeCAD.Rotation(FreeCAD.Vector(1, 0, 0), sign * 90))
        pad.LinkPlacement = placements[f"gripper_{side}_link"].multiply(local)
        pads.addObject(pad)
        bounds.add(pad.Shape.BoundBox)
    document.recompute()
    view = FreeCADGui.activeDocument().activeView()
    view.setCameraType("Orthographic")
    view.viewAxonometric()
    # Set the camera explicitly: fitAll cannot reliably frame headless OpenGL views.
    camera = view.getCameraNode()
    rotation = FreeCAD.Rotation(FreeCAD.Vector(0, 0, 1), 45).multiply(
        FreeCAD.Rotation(FreeCAD.Vector(1, 0, 0), math.degrees(math.acos(1 / math.sqrt(3)))))
    camera.orientation.setValue(*rotation.Q)
    distance = bounds.DiagonalLength * 2
    position = bounds.Center + rotation.multVec(FreeCAD.Vector(0, 0, distance))
    camera.position.setValue(position.x, position.y, position.z)
    camera.focalDistance.setValue(distance)
    camera.nearDistance.setValue(0.1)
    camera.farDistance.setValue(distance * 5)
    camera.height.setValue(bounds.DiagonalLength * 1.1)
    save_document(document, destination / "robot_with_pads.FCStd")
    print("Saved", destination / "robot_with_pads.FCStd")
    return document


def export_robot(parameters, directory):
    """Copy the design-frame STL and STEP-derived physical properties to ROS."""
    robot_config_directory = pathlib.Path(__file__).resolve().parents[2] / "src/ludo_player/config"
    shape = Part.Shape()
    shape.read(str(directory / "pad.step"))
    mesh = Mesh.Mesh(str(directory / "pad.stl"))
    expected_dimensions_mm = [parameters["length_mm"], parameters["width_mm"], parameters["thickness_mm"]]
    for geometry in (shape, mesh):
        bounds = geometry.BoundBox
        if any(abs(actual - target) > 1e-5 for actual, target in
               zip([bounds.XLength, bounds.YLength, bounds.ZLength], expected_dimensions_mm)):
            raise ValueError("The STEP/STL dimensions do not match PARAMETERS.")
    if not shape.isValid() or len(shape.Solids) != 1 or not mesh.isSolid():
        raise ValueError("The STEP/STL must contain a valid closed pad.")
    solid = shape.Solids[0]
    density_kg_per_m3 = 1200.0  # Nominal TPU density in kg/m^3.
    center_of_mass_mm = solid.CenterOfMass
    volume_inertia_mm5 = solid.MatrixOfInertia
    physical_properties = {
        "pad_base_length": parameters["base_length_mm"] / 1000,
        "pad_total_length": parameters["length_mm"] / 1000,
        "pad_width": parameters["width_mm"] / 1000,
        "pad_thickness": parameters["thickness_mm"] / 1000,
        "pad_lip_clearance": parameters["extension_start_height_mm"] / 1000,
        "pad_rear_x": parameters["rear_x_mm"] / 1000,
        "pad_mass": solid.Volume * density_kg_per_m3 * 1e-9,
    }
    physical_properties.update(zip(("pad_com_x", "pad_com_y", "pad_com_z"),
                          [center_of_mass_mm.x / 1000, center_of_mass_mm.y / 1000, center_of_mass_mm.z / 1000]))
    physical_properties.update({"pad_" + name: value * density_kg_per_m3 * 1e-15
                       for name, value in {
                           "ixx": volume_inertia_mm5.A11, "iyy": volume_inertia_mm5.A22, "izz": volume_inertia_mm5.A33,
                           "ixy": volume_inertia_mm5.A12, "ixz": volume_inertia_mm5.A13, "iyz": volume_inertia_mm5.A23,
                       }.items()})
    namespace = "http://www.ros.org/wiki/xacro"
    xml.etree.ElementTree.register_namespace("xacro", namespace)
    robot_xml = xml.etree.ElementTree.Element("robot")
    robot_xml.append(xml.etree.ElementTree.Comment(
        " Generated by cad/gripper_pad/build_pad.py (robot export). Dimensions, COM and inertia use SI units. "))
    for name, value in physical_properties.items():
        xml.etree.ElementTree.SubElement(robot_xml, "{" + namespace + "}property",
                                         {"name": name, "value": format(value, ".15g")})
    xml.etree.ElementTree.indent(robot_xml, space="    ")
    xml.etree.ElementTree.ElementTree(robot_xml).write(
        robot_config_directory / "gripper_pad_dimensions.xacro", encoding="utf-8", xml_declaration=True)
    shutil.copyfile(directory / "pad.stl", robot_config_directory / "meshes/gripper_pad.stl")
    print("Exported gripper_pad_dimensions.xacro and meshes/gripper_pad.stl")


def validate_parameters(parameters):
    for key in ("length_mm", "base_length_mm", "width_mm", "thickness_mm",
                "hole_diameter_mm", "recess_diameter_mm"):
        if not parameters[key] > 0:
            raise ValueError(f"{key} must be positive.")
    if parameters["hole_diameter_mm"] >= parameters["recess_diameter_mm"]:
        raise ValueError("Nut/washer recess must be wider than the through hole.")
    if not (0 < parameters["base_length_mm"] < parameters["length_mm"]):
        raise ValueError("Total length must exceed the mounting base length.")
    if not (0 < parameters["extension_start_height_mm"] < parameters["thickness_mm"]):
        raise ValueError("The lip must start between the mounting face and gripping surface.")
    if not (0 < parameters["recess_depth_mm"] < parameters["thickness_mm"]):
        raise ValueError("Screw-head recess must leave material under it.")
    hole_local_x_mm = parameters["hole_x_mm"] - parameters["rear_x_mm"]
    hole_margin_mm = parameters["recess_diameter_mm"] / 2 + 1
    if not hole_margin_mm < hole_local_x_mm < parameters["base_length_mm"] - hole_margin_mm:
        raise ValueError("Hole/recess does not fit within the mounting base.")
    if parameters["width_mm"] < 2 * hole_margin_mm:
        raise ValueError("Pad is too narrow around the nut/washer recess.")


def main():
    argument_parser = argparse.ArgumentParser(description=__doc__)
    argument_parser.add_argument("--output-dir", type=pathlib.Path,
                        default=pathlib.Path(__file__).resolve().parent,
                        help="CAD output folder (default: beside this script)")
    argument_parser.add_argument("--export-robot", action="store_true",
                        help="also update the ROS mesh and gripper_pad_dimensions.xacro")
    argument_parser.add_argument("--with-robot", action="store_true",
                        help="also generate a self-contained robot_with_pads.FCStd assembly")
    arguments = argument_parser.parse_args()
    validate_parameters(PARAMETERS)
    # Initialize view providers so the saved file retains colors and hides the
    # intermediate sketches/features, while showing no desktop window.
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    import FreeCADGui

    FreeCADGui.showMainWindow()
    document, body = build(PARAMETERS, arguments.output_dir)
    if arguments.with_robot:
        build_robot_assembly(PARAMETERS, arguments.output_dir, body.Shape)
    if arguments.export_robot:
        export_robot(PARAMETERS, arguments.output_dir)


if __name__ == "__main__":
    main()
