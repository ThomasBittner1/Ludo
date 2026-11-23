"""Build an editable FreeCAD pad and millimetre STEP/STL exports.

Run with the Python bundled with FreeCAD, for example:
    /path/to/squashfs-root/AppRun python build_pad.py parameters.json
The JSON supplies the physical dimensions; no robot configuration is changed.
"""

import json
import os
import pathlib
import sys

import FreeCAD
import Import
import Mesh
import MeshPart
import Part
import Sketcher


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
    document.saveAs(str(destination / "pad.FCStd"))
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
    (destination / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return document, body


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: FreeCAD-bundled-python build_pad.py parameters.json")
    parameters_path = pathlib.Path(sys.argv[1]).resolve()
    parameters = json.loads(parameters_path.read_text())
    if not (0 < parameters["base_length_mm"] < parameters["length_mm"]):
        raise ValueError("Total length must exceed the mounting base length.")
    if not (0 < parameters["extension_start_height_mm"] < parameters["thickness_mm"]):
        raise ValueError("The lip must start between the mounting face and gripping surface.")
    if not (0 < parameters["recess_depth_mm"] < parameters["thickness_mm"]):
        raise ValueError("Screw-head recess must leave material under it.")
    hole_local_x = parameters["hole_x_mm"] - parameters["rear_x_mm"]
    margin = parameters["recess_diameter_mm"] / 2 + 1
    if not margin < hole_local_x < parameters["base_length_mm"] - margin:
        raise ValueError("Hole/recess does not fit within the mounting base.")
    if parameters["width_mm"] < 2 * margin:
        raise ValueError("Pad is too narrow around the nut/washer recess.")
    # Initialize view providers so the saved file retains colors and hides the
    # intermediate sketches/features, while showing no desktop window.
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    import FreeCADGui

    FreeCADGui.showMainWindow()
    build(parameters, parameters_path.parent)


if __name__ == "__main__":
    main()
