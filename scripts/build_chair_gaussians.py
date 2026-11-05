"""Make a geometric GS proxy of the chair, aligned to its URDF base_link."""
import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import trimesh
from utils.config import ROOT
from utils.mesh_to_gaussians import load_triangle_mesh, mesh_to_gaussian_surface, write_3dgs_ply


def build(count=4000):
    urdf = ROOT/"data/assets/chair/urdf/chair.urdf"
    link = ET.parse(urdf).getroot().find("./link[@name='base_link']/visual")
    mesh_info = link.find("geometry/mesh")
    mesh = load_triangle_mesh(urdf.parent/mesh_info.attrib["filename"])
    mesh.apply_scale(np.fromstring(mesh_info.attrib.get("scale", "1 1 1"), sep=" "))
    origin = link.find("origin")
    xyz = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ")
    rpy = np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ")
    matrix = trimesh.transformations.euler_matrix(*rpy)
    matrix[:3, 3] = xyz
    mesh.apply_transform(matrix)
    surface = mesh_to_gaussian_surface(mesh, count, color=(0.45, 0.27, 0.12), seed=0)
    path = ROOT/"data/assets/chair/gaussians/chair.ply"
    write_3dgs_ply(surface, path)
    print(f"Chair GS geometry proxy: {path} ({count} Gaussians)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=4000)
    build(parser.parse_args().count)
