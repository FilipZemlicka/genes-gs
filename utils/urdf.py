"""Read model metadata for callers without configured joint limits."""
from pathlib import Path
import xml.etree.ElementTree as ET


def read_joint_limits(urdf: str | Path, joint_names: tuple[str, ...]):
    """Return lower/upper limits in the requested order, independent of the robot."""
    root = ET.parse(Path(urdf)).getroot()
    joints = {node.attrib["name"]: node for node in root.findall("joint")}
    lower, upper = [], []
    for name in joint_names:
        if name not in joints:
            raise ValueError(f"Joint {name!r} not found in {urdf}")
        limit = joints[name].find("limit")
        if limit is None or "lower" not in limit.attrib or "upper" not in limit.attrib:
            raise ValueError(f"Joint {name!r} has no positional limits in {urdf}")
        lower.append(float(limit.attrib["lower"]))
        upper.append(float(limit.attrib["upper"]))
    return tuple(lower), tuple(upper)
