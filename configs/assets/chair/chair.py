"""Chair used by the Chairman training scene."""
from core import AssetConfig, GaussianAssetConfig, Pose


DIRECTORY = "data/assets/chair"

CONFIG = AssetConfig(
    name="chair",
    file=f"{DIRECTORY}/urdf/chair.urdf",
    fixed=True,
    pose=Pose(position=(0.9, 0.0, 0.03)),
    gaussian=GaussianAssetConfig(
        file=f"{DIRECTORY}/gaussians/chair.ply",
        pose_link="base_link",
        # Fit of the Y-up reconstruction to the visual mesh in base_link coordinates.
        pose=Pose(position=(0.00045, 0.03692, 0.01543),
                  quaternion=(0.70453934, 0.70569694, 0.03901389, 0.06398494)),
        scale=1.0156,
    ),
)
