"""Static validation for generated OpenSim XML and Python artifacts."""

import ast
import math
from dataclasses import dataclass, field
from io import BytesIO
from typing import Literal

from lxml import etree

from .config import MAX_XML_BYTES

CheckStatus = Literal["PASS", "WARN", "FAIL", "INFO"]


@dataclass
class ValidationCheck:
    name: str
    status: CheckStatus
    details: list[str] = field(default_factory=list)


@dataclass
class ValidationReport:
    artifact_type: str
    checks: list[ValidationCheck]

    @property
    def status(self) -> str:
        statuses = {check.status for check in self.checks}
        if "FAIL" in statuses:
            return "FAIL"
        if "WARN" in statuses:
            return "WARN"
        return "PASS"


def _local_name(element: etree._Element) -> str:
    return etree.QName(element).localname if isinstance(element.tag, str) else ""


def _parse_xml(xml_text: str) -> tuple[etree._Element | None, ValidationCheck]:
    if not xml_text.strip():
        return None, ValidationCheck("XML syntax", "FAIL", ["Output is empty."])
    xml_bytes = xml_text.encode("utf-8")
    if len(xml_bytes) > MAX_XML_BYTES:
        return None, ValidationCheck(
            "XML syntax", "FAIL", [f"Output exceeds the {MAX_XML_BYTES // (1024 * 1024)} MB validation limit."]
        )
    parser = etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        load_dtd=False,
        recover=False,
        huge_tree=False,
    )
    try:
        tree = etree.parse(BytesIO(xml_bytes), parser)
        return tree.getroot(), ValidationCheck(
            "XML syntax", "PASS", ["lxml parsed the complete document without syntax errors."]
        )
    except etree.XMLSyntaxError as exc:
        details = [
            f"Line {entry.line}, column {entry.column}: {entry.message}"
            for entry in exc.error_log
            if entry.level_name in {"ERROR", "FATAL"}
        ]
        return None, ValidationCheck("XML syntax", "FAIL", details or [str(exc)])


def _direct_children(parent: etree._Element) -> dict[str, list[etree._Element]]:
    children: dict[str, list[etree._Element]] = {}
    for child in parent:
        name = _local_name(child)
        if name:
            children.setdefault(name, []).append(child)
    return children


def _set_objects(model: etree._Element, set_name: str) -> list[etree._Element]:
    sets = [child for child in model if _local_name(child) == set_name]
    return [
        component
        for component_set in sets
        for objects in component_set
        if _local_name(objects) == "objects"
        for component in objects
        if isinstance(component.tag, str)
    ]


def _validate_structure(root: etree._Element) -> ValidationCheck:
    if _local_name(root) != "OpenSimDocument":
        return ValidationCheck(
            "OpenSim structure", "FAIL",
            [f"Expected an <OpenSimDocument> root for a .osim model; found <{_local_name(root)}>."]
        )

    model_nodes = [child for child in root if _local_name(child) == "Model"]
    if len(model_nodes) != 1:
        return ValidationCheck(
            "OpenSim structure", "FAIL",
            [f"Expected exactly one direct <Model> child under <OpenSimDocument>; found {len(model_nodes)}."]
        )

    model = model_nodes[0]
    children = _direct_children(model)
    warnings: list[str] = []
    for required_set in ("BodySet", "JointSet"):
        if required_set not in children:
            warnings.append(f"Model has no direct <{required_set}>; verify that the requested components were serialized.")
    if "Ground" not in children:
        warnings.append("Model has no direct <Ground> element; confirm the model can connect its bodies to ground.")
    if not model.get("name"):
        warnings.append("The <Model> element has no name attribute.")
    if not root.get("Version"):
        warnings.append("The OpenSimDocument has no Version attribute; verify the target OpenSim version in OpenSim 4.6.")
    elif root.get("Version") != "40600":
        warnings.append(f"OpenSimDocument Version is {root.get('Version')!r}; expected OpenSim 4.6 serialization version '40600'.")

    if warnings:
        return ValidationCheck("OpenSim structure", "WARN", warnings)
    return ValidationCheck(
        "OpenSim structure", "PASS",
        ["Found an OpenSimDocument root, one direct Model, and the expected ground/body/joint structure."],
    )


def _validate_model_components(root: etree._Element) -> ValidationCheck:
    model = next((child for child in root if _local_name(child) == "Model"), None)
    if model is None:
        return ValidationCheck("Biomechanics components", "INFO", ["Not run because no direct Model element was found."])

    issues: list[str] = []
    bodies = _set_objects(model, "BodySet")
    joints = _set_objects(model, "JointSet")
    markers = _set_objects(model, "MarkerSet")
    forces = _set_objects(model, "ForceSet")
    for set_name in ("BodySet", "JointSet", "MarkerSet", "ForceSet"):
        component_sets = [child for child in model if _local_name(child) == set_name]
        if component_sets and not any(_local_name(child) == "objects" for node in component_sets for child in node):
            issues.append(f"{set_name} is present without its serialized <objects> collection.")
    if not bodies:
        issues.append("No body segment objects were found in BodySet.")
    if not joints:
        issues.append("No joint objects were found in JointSet.")

    for body in bodies:
        body_name = body.get("name") or _local_name(body)
        fields = _direct_children(body)
        if not body.get("name"):
            issues.append(f"{body_name}: body segment has no name.")
        for required in ("mass", "mass_center", "inertia"):
            if required not in fields:
                issues.append(f"{body_name}: missing {required}; verify the segment's inertial definition in SI units.")
        for property_name, count in (("mass_center", 3), ("inertia", 6)):
            if property_name in fields:
                try:
                    values = _numbers(fields[property_name][0].text or "")
                except ValueError as exc:
                    issues.append(f"{body_name}.{property_name}: {exc}.")
                    continue
                if len(values) != count:
                    issues.append(f"{body_name}.{property_name}: expected {count} SI values; found {len(values)}.")
        if "mass" in fields:
            try:
                mass = float((fields["mass"][0].text or "").strip())
                if not math.isfinite(mass) or mass <= 0:
                    issues.append(f"{body_name}.mass must be a finite positive value in kg.")
            except ValueError:
                issues.append(f"{body_name}.mass must be a finite numeric value in kg.")

    coordinate_names: set[str] = set()
    for joint in joints:
        joint_name = joint.get("name") or _local_name(joint)
        if not joint.get("name"):
            issues.append(f"{joint_name}: joint has no name.")
        children = _direct_children(joint)
        for socket in ("socket_parent_frame", "socket_child_frame"):
            if socket not in children or not (children[socket][0].text or "").strip():
                issues.append(f"{joint_name}: missing {socket} connection to an anatomical frame.")
        for coordinate in (node for node in joint.iter() if _local_name(node) == "Coordinate"):
            name = coordinate.get("name")
            if not name:
                issues.append(f"{joint_name}: coordinate has no name.")
            elif name in coordinate_names:
                issues.append(f"Coordinate name {name!r} is duplicated across joints.")
            else:
                coordinate_names.add(name)
            values = _direct_children(coordinate)
            parsed: dict[str, list[float]] = {}
            for property_name in ("default_value", "default_speed_value", "range"):
                if property_name not in values:
                    continue
                try:
                    parsed[property_name] = _numbers(values[property_name][0].text or "")
                    if property_name == "range" and len(parsed[property_name]) != 2:
                        issues.append(f"{joint_name}.{name or 'coordinate'}: range must contain lower and upper bounds.")
                    elif property_name != "range" and len(parsed[property_name]) != 1:
                        issues.append(f"{joint_name}.{name or 'coordinate'}.{property_name} must be a single numeric value.")
                except ValueError as exc:
                    issues.append(f"{joint_name}.{name or 'coordinate'}.{property_name}: {exc}.")
            bounds = parsed.get("range", [])
            if len(bounds) == 2:
                if bounds[0] > bounds[1]:
                    issues.append(f"{joint_name}.{name or 'coordinate'}: range lower bound exceeds upper bound.")
                elif parsed.get("default_value") and not bounds[0] <= parsed["default_value"][0] <= bounds[1]:
                    issues.append(f"{joint_name}.{name or 'coordinate'}: default_value is outside its range.")

    for marker in markers:
        marker_name = marker.get("name") or _local_name(marker)
        fields = _direct_children(marker)
        if "location" not in fields:
            issues.append(f"{marker_name}: missing marker location in meters.")
        else:
            try:
                location = _numbers(fields["location"][0].text or "")
                if len(location) != 3:
                    issues.append(f"{marker_name}.location must contain three coordinates in meters.")
            except ValueError as exc:
                issues.append(f"{marker_name}.location: {exc}.")
        attached_frame = any(
            key in fields and (fields[key][0].text or "").strip()
            for key in ("socket_parent_frame", "body")
        )
        if not attached_frame:
            issues.append(f"{marker_name}: marker has no anatomical body/frame attachment.")

    for force in forces:
        force_type = _local_name(force)
        if "Actuator" not in force_type:
            continue
        force_name = force.get("name") or force_type
        fields = _direct_children(force)
        for property_name in ("optimal_force", "max_isometric_force"):
            if property_name in fields:
                try:
                    value = float((fields[property_name][0].text or "").strip())
                    if not math.isfinite(value) or value <= 0:
                        issues.append(f"{force_name}.{property_name} must be finite and positive.")
                except ValueError:
                    issues.append(f"{force_name}.{property_name} must be numeric.")

    if issues:
        return ValidationCheck("Biomechanics components", "WARN", issues)
    return ValidationCheck(
        "Biomechanics components", "PASS",
        [f"Reviewed {len(bodies)} body segments, {len(joints)} joints, {len(coordinate_names)} named joint coordinates, {len(markers)} markers, and {len(forces)} forces/actuators."],
    )


_MUSCLE_PARAMETERS = {
    "max_isometric_force": ("force", "positive"),
    "optimal_fiber_length": ("length", "positive"),
    "tendon_slack_length": ("length", "positive"),
    "max_contraction_velocity": ("velocity", "positive"),
    "pennation_angle_at_optimal": ("angle", "pennation"),
    "pennation_angle_at_optimal_fiber_length": ("angle", "pennation"),
    "activation_time_constant": ("time", "positive"),
    "deactivation_time_constant": ("time", "positive"),
}


def _validate_muscles(root: etree._Element) -> ValidationCheck:
    muscles = [
        element for element in root.iter()
        if _local_name(element).endswith("Muscle") and _local_name(element) != "MuscleSet"
    ]
    if not muscles:
        return ValidationCheck("Muscle parameters", "INFO", ["No muscle components found; no muscle values were checked."])

    errors: list[str] = []
    warnings: list[str] = []
    checked = 0
    for muscle in muscles:
        muscle_name = muscle.get("name") or _local_name(muscle)
        path_points = [
            node for node in muscle.iter()
            if _local_name(node) in {"PathPoint", "ConditionalPathPoint", "MovingPathPoint"}
        ]
        if len(path_points) < 2:
            errors.append(f"{muscle_name}: OpenSim 4.6 muscle GeometryPath needs at least two path points; found {len(path_points)}.")
        for point in path_points:
            point_name = point.get("name") or _local_name(point)
            point_fields = _direct_children(point)
            attached_frame = any(
                key in point_fields and (point_fields[key][0].text or "").strip()
                for key in ("socket_parent_frame", "body")
            )
            if not attached_frame:
                warnings.append(f"{muscle_name}.{point_name}: path point has no visible body/frame attachment.")
            if "location" in point_fields:
                try:
                    location = _numbers(point_fields["location"][0].text or "")
                    if len(location) != 3:
                        errors.append(f"{muscle_name}.{point_name}.location must contain three coordinates in meters.")
                except ValueError as exc:
                    errors.append(f"{muscle_name}.{point_name}.location: {exc}.")
        properties = {
            _local_name(child): child
            for child in muscle
            if _local_name(child) in _MUSCLE_PARAMETERS
        }
        for property_name, element in properties.items():
            checked += 1
            location = f"{muscle_name}.{property_name} (line {element.sourceline})"
            raw = (element.text or "").strip()
            try:
                value = float(raw)
            except ValueError:
                errors.append(f"{location}: expected one numeric value; found {raw!r}.")
                continue
            if not math.isfinite(value):
                errors.append(f"{location}: value must be finite; found {raw!r}.")
                continue
            kind = _MUSCLE_PARAMETERS[property_name][1]
            if kind == "pennation":
                if value < 0 or value >= math.pi / 2:
                    errors.append(
                        f"{location}: {value:g} is outside the heuristic range [0, π/2) radians; verify units and model-specific limits."
                    )
            elif value < 0:
                errors.append(f"{location}: {value:g} must not be negative.")
            elif value == 0:
                warnings.append(f"{location}: zero may make this muscle ineffective or numerically problematic; verify intent.")

        if not properties:
            warnings.append(
                f"{muscle_name}: no recognized scalar muscle parameters were found; defaults or alternate property names may be in use."
            )

    if errors:
        return ValidationCheck("Muscle parameters", "FAIL", errors + warnings)
    if warnings:
        return ValidationCheck("Muscle parameters", "WARN", warnings + [f"Checked {checked} recognized parameter values."])
    return ValidationCheck(
        "Muscle parameters", "PASS",
        [f"Checked {checked} recognized muscle parameter values for numeric and basic physical-range issues."],
    )


def _numbers(text: str) -> list[float]:
    values: list[float] = []
    for item in text.replace(",", " ").split():
        try:
            value = float(item)
        except ValueError:
            raise ValueError(f"non-numeric token {item!r}") from None
        if not math.isfinite(value):
            raise ValueError(f"non-finite value {item!r}")
        values.append(value)
    return values


def _validate_xml_angle_units(root: etree._Element) -> ValidationCheck:
    warnings: list[str] = []
    errors: list[str] = []
    checked = 0
    for coordinate in (node for node in root.iter() if _local_name(node) == "Coordinate"):
        children = _direct_children(coordinate)
        motion = (children.get("motion_type", [None])[0].text or "").strip().lower() if children.get("motion_type") else ""
        joint = next((ancestor for ancestor in coordinate.iterancestors() if _local_name(ancestor).endswith("Joint")), None)
        joint_type = _local_name(joint) if joint is not None else ""
        if motion not in {"rotational", "translational"}:
            if joint_type in {"PinJoint", "BallJoint", "UniversalJoint"}:
                motion = "rotational"
            elif joint_type == "SliderJoint":
                motion = "translational"
            elif joint_type in {"PlanarJoint", "FreeJoint"}:
                joint_coordinates = [node for node in joint.iter() if _local_name(node) == "Coordinate"]
                coordinate_index = next((index for index, node in enumerate(joint_coordinates) if node is coordinate), -1)
                rotational_count = 1 if joint_type == "PlanarJoint" else 3
                motion = "rotational" if 0 <= coordinate_index < rotational_count else "translational"
            elif joint is not None and coordinate.get("name"):
                for axis in (node for node in joint.iter() if _local_name(node) == "TransformAxis"):
                    axis_fields = _direct_children(axis)
                    axis_coordinates = " ".join((item.text or "") for item in axis_fields.get("coordinates", []))
                    if coordinate.get("name") in axis_coordinates.split():
                        axis_name = (axis.get("name") or "").lower()
                        motion = "rotational" if axis_name.startswith("rotation") else "translational" if axis_name.startswith("translation") else ""
                        break
        coordinate_name = coordinate.get("name") or "unnamed coordinate"
        for field_name in ("default_value", "default_speed_value", "range"):
            for element in children.get(field_name, []):
                try:
                    values = _numbers(element.text or "")
                except ValueError as exc:
                    errors.append(
                        f"{coordinate_name}.{field_name} (line {element.sourceline}) is not valid finite numeric data: {exc}."
                    )
                    continue
                if not values:
                    errors.append(f"{coordinate_name}.{field_name} (line {element.sourceline}) is empty.")
                    continue
                checked += len(values)
                if motion == "rotational" and any(abs(value) > 2 * math.pi + 1e-6 for value in values):
                    warnings.append(
                        f"{coordinate_name}.{field_name} (line {element.sourceline}) has a magnitude above 2π; "
                        "OpenSim rotational coordinate values are radians. This may be degrees; verify it manually."
                    )
                elif not motion and any(abs(value) > 2 * math.pi + 1e-6 for value in values):
                    warnings.append(
                        f"{coordinate_name}.{field_name} (line {element.sourceline}) is large, but its joint/axis type "
                        "could not be determined. Check whether it is rotational (radians) or translational (meters)."
                    )

    for element in root.iter():
        if _local_name(element) not in {
            "pennation_angle_at_optimal",
            "pennation_angle_at_optimal_fiber_length",
        }:
            continue
        try:
            values = _numbers(element.text or "")
        except ValueError as exc:
            errors.append(f"{_local_name(element)} (line {element.sourceline}) is not valid finite numeric data: {exc}.")
            continue
        checked += len(values)
        if any(abs(value) > math.pi / 2 for value in values):
            warnings.append(
                f"{_local_name(element)} (line {element.sourceline}) exceeds π/2; pennation is stored in radians. "
                "Check for degrees entered without conversion and verify the muscle model's supported range."
            )

    if errors:
        return ValidationCheck("Degree/radian review", "FAIL", errors + warnings)
    if warnings:
        return ValidationCheck("Degree/radian review", "WARN", warnings)
    if checked == 0:
        return ValidationCheck(
            "Degree/radian review", "INFO",
            ["No recognized rotational coordinate or pennation values were available for unit heuristics."],
        )
    return ValidationCheck(
        "Degree/radian review", "PASS",
        [f"Checked {checked} rotational coordinate/pennation values; no degree-like magnitude heuristic was triggered."],
    )


def validate_opensim_xml(xml_text: str) -> ValidationReport:
    """Run static OpenSim structure, component, muscle, and unit checks on .osim XML."""
    root, syntax_check = _parse_xml(xml_text)
    checks = [syntax_check]
    if root is None:
        for name in ("OpenSim structure", "Biomechanics components", "Muscle parameters", "Degree/radian review"):
            checks.append(ValidationCheck(name, "INFO", ["Not run because XML syntax did not pass."]))
        return ValidationReport("OpenSim 4.6 .osim XML", checks)
    checks.extend(
        [
            _validate_structure(root),
            _validate_model_components(root),
            _validate_muscles(root),
            _validate_xml_angle_units(root),
        ]
    )
    return ValidationReport("OpenSim 4.6 .osim XML", checks)


_INVALID_OPENSIM_CALLS = (
    "osim.Trajectory",
    "osim.Motion",
    ".setGround(",
    ".setTrajectory(",
    ".setPathPoints(",
    ".set_model_path(",
    ".set_motion_path(",
)


def _python_angle_review(source: str, api_script: bool) -> ValidationCheck:
    if not api_script:
        return ValidationCheck("Degree/radian review", "INFO", ["Not applicable to general Python output."])
    lowered = source.lower()
    uses_opensim = "opensim" in lowered or "osim." in lowered
    if not uses_opensim:
        return ValidationCheck(
            "OpenSim API and units", "WARN",
            ["No recognizable OpenSim API import or call was found in this Python script."],
        )
    bad_calls = [pattern for pattern in _INVALID_OPENSIM_CALLS if pattern in source]
    unit_note = (
        "Python syntax cannot establish units for variables or OpenSim calls. OpenSim rotational coordinate values "
        "are radians; confirm conversions from degree-valued data (for example, use math.radians or numpy.deg2rad where needed)."
    )
    if bad_calls:
        return ValidationCheck(
            "OpenSim API and units", "WARN",
            [f"Unrecognized or non-OpenSim-4.6 API calls found: {', '.join(bad_calls)}.", unit_note],
        )
    return ValidationCheck("OpenSim API and units", "WARN", ["OpenSim references were found.", unit_note])


def validate_python_script(source: str, api_script: bool = False) -> ValidationReport:
    """Parse Python syntax without importing or executing generated code."""
    try:
        ast.parse(source)
    except SyntaxError as exc:
        location = f"Line {exc.lineno}, column {exc.offset}" if exc.lineno else "Unknown location"
        syntax = ValidationCheck("Python syntax", "FAIL", [f"{location}: {exc.msg}."])
    else:
        syntax = ValidationCheck(
            "Python syntax", "PASS", ["ast.parse accepted the complete script; imports and runtime behavior were not executed."]
        )
    return ValidationReport(
        "OpenSim 4.6 Python API script" if api_script else "Python script",
        [syntax, _python_angle_review(source, api_script)],
    )


def validate_generated_output(output: str, artifact_type: str) -> ValidationReport | None:
    if artifact_type == "OpenSim 4.6 .osim model XML":
        return validate_opensim_xml(output)
    if artifact_type == "OpenSim 4.6 Python API script":
        return validate_python_script(output, api_script=True)
    if artifact_type == "General Python code":
        return validate_python_script(output, api_script=False)
    return None
