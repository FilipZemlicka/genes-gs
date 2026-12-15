"""Chair variant whose URDF uses the mesh from the splat reconstruction."""
from dataclasses import replace
from math import sqrt

from configs.assets.chair.chair import CONFIG as CHAIR
from core import GaussianAssetConfig, Pose


DIRECTORY = "data/assets/chair2"

CONFIG = replace(
    CHAIR,
    name="chair2",
    file=f"{DIRECTORY}/urdf/chair.urdf",
    gaussian=GaussianAssetConfig(
        file=f"{DIRECTORY}/gaussians/chair.ply",
        pose_link="base_link",
        # Matches the URDF visual origin: translate after a +90° rotation about X.
        pose=Pose(position=(-0.015, 0.07, 0.0),
                  quaternion=(sqrt(0.5), sqrt(0.5), 0.0, 0.0)),
    ),
)
