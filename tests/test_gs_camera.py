import io
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bridge.pose_bridge import PoseBridge
from core import MountedCameraConfig
from utils import experiment
from utils.modules import integration


def test_cuda_backend_reports_disabled_gsplat_before_loading_scene(monkeypatch):
    from bridge import cuda_renderer

    monkeypatch.setattr(cuda_renderer, "cuda_toolkit", lambda *_: None)
    monkeypatch.setitem(sys.modules, "gaussian_renderer", SimpleNamespace(load_ply=lambda _: pytest.fail("Read a PLY")))
    monkeypatch.setitem(sys.modules, "gsplat.cuda",
                        SimpleNamespace(_backend=SimpleNamespace(_C=None), _wrapper=object()))
    with pytest.raises(RuntimeError, match=r"gsplat CUDA extension is unavailable.*nvcc.*CUDA_HOME"):
        cuda_renderer.prepare_cuda_backend(None, {})


@pytest.mark.parametrize("model", ["chair", "chair2"])
def test_named_scene_profiles_supply_physics_and_gaussian_resources(monkeypatch, model):
    cfg = experiment.load_run_config("chairman_skrl/video", [f"environment.assets.chair={model}"])
    scenario = experiment.make_run_scenario(cfg)
    chair, = scenario.assets
    assert chair.name == "chair"
    assert chair.file == f"data/assets/{model}/urdf/chair.urdf"
    assert chair.fixed and chair.pose.position == (.9, 0., .03)
    assert scenario.robot.name == "g1"
    assert scenario.room.file is None  # scanning data only, no additional collision mesh

    def capture(bridge, _, settings):
        bridge.cfg = settings

    monkeypatch.setattr(PoseBridge, "__init__", capture)
    bridge = PoseBridge.from_scenario(scenario, cfg["video"]["gs"])
    gs_chair = bridge.cfg["assets"]["chair"]
    assert gs_chair["gaussian_file"].endswith(f"data/assets/{model}/gaussians/chair.ply")
    assert gs_chair["pose_link"] == "base_link"
    assert gs_chair["quaternion"] == chair.gaussian.pose.quaternion
    assert gs_chair["position"] == chair.gaussian.pose.position
    assert gs_chair["scale"] == chair.gaussian.scale
    assert bridge.cfg["room"]["position"] == (0., 0., 1.7)
    assert bridge.cfg["room"]["gaussian_file"].endswith("data/rooms/room/gaussians/splat_2.ply")


def test_chair_splat_is_registered_in_link_frame_before_live_pose():
    from configs.assets.chair2.chair2 import CONFIG

    transform = integration("gs-playground/gaussian_transform.py").transform_gaussian_object
    gaussians = SimpleNamespace(xyz=torch.tensor([[0., 1., 0.]]), rot=torch.tensor([[1., 0., 0., 0.]]),
                                scale=torch.ones(1, 3))
    renderer = SimpleNamespace(gaussians=gaussians, gaussian_start_indices={"chair": 0},
                               gaussian_end_indices={"chair": 1})
    local = CONFIG.gaussian.pose
    transform(renderer, "chair", local.position, local.quaternion)
    torch.testing.assert_close(gaussians.xyz, torch.tensor([[-.015, .07, 1.]]))
    torch.testing.assert_close(gaussians.rot, torch.tensor([local.quaternion]))

    # A different physics yaw rotates the calibrated offset instead of keeping it in world axes.
    transform(renderer, "chair", (1., 2., 0.), (0., 0., 0., 1.))
    torch.testing.assert_close(gaussians.xyz, torch.tensor([[1.015, 1.93, 1.]]))


def test_cuda_camera_batches_worlds_with_independent_depth_and_output_order(request, tmp_path):
    if not request.config.getoption("--run-gs") or not torch.cuda.is_available():
        pytest.skip("Use --run-gs with CUDA to exercise the in-process Gaussian rasterizer")
    from bridge.cuda_renderer import CUDAPoseBridge
    from core import AssetConfig, GaussianAssetConfig, RobotConfig, Scenario
    from utils.mesh_to_gaussians import GaussianSurface, SH_C0, write_3dgs_ply

    def splat(path, color, position):
        surface = GaussianSurface(np.array([position], np.float32), np.array([[1., 0., 0., 0.]], np.float32),
                                  np.full((1, 3), .25, np.float32), np.array([.99], np.float32),
                                  (np.array([color], np.float32) - .5) / SH_C0)
        write_3dgs_ply(surface, path)

    splat(tmp_path / "robot" / "pelvis.ply", (1, 0, 0), (3, 0, 0))
    splat(tmp_path / "chair.ply", (0, 0, 1), (0, 0, 0))
    scenario = Scenario(
        robot=RobotConfig(name="g1", file="robot.urdf", gaussian_dir="robot"),
        assets=(AssetConfig(name="chair", file="chair.urdf",
                            gaussian=GaussianAssetConfig(file="chair.ply", pose_link="base_link")),),
        num_envs=3, project_root=tmp_path,
    )
    camera = MountedCameraConfig(name="student", link="head_link", position=(0, 0, 0),
                                 look_at=(1, 0, 0), width=32, height=32)
    device = torch.device("cuda", torch.cuda.current_device())
    def links(names, positions):
        return SimpleNamespace(
            names=names, position=torch.tensor(positions, dtype=torch.float32, device=device),
            quaternion=torch.tensor([1., 0., 0., 0.], device=device).expand(3, len(names), -1))

    state = SimpleNamespace(
        num_envs=3, room=None,
        robot=SimpleNamespace(links=links(("pelvis", "head_link"),
                                         [[(0, 0, 0), (0, 0, 0)],
                                          [(0, 0, 0), (.6, 0, 0)],
                                          [(0, 0, 0), (0, 5, 0)]])),
        assets={"chair": SimpleNamespace(links=links(("base_link",), [[(1.5, 0, 0)], [(4, 0, 0)], [(2, 5, 0)]]))},
    )
    renderer = CUDAPoseBridge(scenario, camera, state, settings={"batch_size": 2})
    rgb = renderer.render(state)
    assert rgb.device == device and rgb.shape == (3, 32, 32, 3)
    assert rgb[0, 16, 16, 2] > rgb[0, 16, 16, 0]
    assert rgb[1, 16, 16, 0] > rgb[1, 16, 16, 2]
    assert rgb[2, 16, 16, 2] > .8
    order = torch.tensor([2, 0, 1], device=device)
    out = torch.empty_like(rgb)
    assert renderer.render(state, order, out=out) is out
    torch.testing.assert_close(out, rgb.index_select(0, order))
    torch.testing.assert_close(renderer.render(state, slice(1, 2)), rgb[1:2])


def test_gs_camera_packs_mounted_view_and_movable_chair_from_the_same_world(tmp_path):
    bridge = PoseBridge.__new__(PoseBridge)
    bridge.directory = tmp_path
    bridge.process = SimpleNamespace(stdin=io.StringIO())
    bridge.cfg = {"assets": {"chair": {"pose_link": "base_link"}}}
    half = 2 ** -.5
    robot = SimpleNamespace(links=SimpleNamespace(
        names=("head_link",), position=torch.tensor([[[7., 8., 9.]], [[1., 2., 3.]]]),
        quaternion=torch.tensor([[[1., 0., 0., 0.]], [[half, 0., 0., half]]]),
    ))
    chair = SimpleNamespace(links=SimpleNamespace(
        names=("root", "base_link"), position=torch.tensor([[[8., 0., 0.], [9., 0., 0.]],
                                                           [[0., 0., 0.], [.4, .5, .6]]]),
        quaternion=torch.tensor([[[1., 0., 0., 0.]] * 2, [[1., 0., 0., 0.], [half, 0., 0., half]]]),
    ))
    camera = MountedCameraConfig(name="head", link="head_link", env_index=1,
                                 position=(1, 0, 0), look_at=(2, 0, 0), width=4, height=2, fov=60.)
    state = SimpleNamespace(num_envs=2, robot=robot, assets={"chair": chair})

    def worker(message):
        assert message == "DONE"
        assert bridge.process.stdin.getvalue() == "RENDER\n"
        with np.load(tmp_path / "poses.npz") as payload:
            assert payload["names"].tolist() == ["head_link", "asset:chair"]
            np.testing.assert_allclose(payload["positions"], [[[1., 2., 3.], [.4, .5, .6]]])
            np.testing.assert_allclose(payload["quaternions"][0, 1], [half, 0., 0., half])
            np.testing.assert_allclose(payload["camera_position"], [1., 3., 3.], atol=1e-6)
            np.testing.assert_allclose(payload["camera_look_at"], [1., 4., 3.], atol=1e-6)
            assert payload["camera_fov"] == 60.
        np.save(tmp_path / "rgb.npy", np.full((1, 2, 4, 3), .5, dtype=np.float32))

    bridge._expect = worker
    torch.testing.assert_close(bridge.render_camera(state, camera), torch.full((2, 4, 3), 128, dtype=torch.uint8))


def test_video_preview_uses_the_same_steps_as_the_genesis_camera(monkeypatch, tmp_path):
    from utils import gs_preview

    cfg = experiment.load_run_config(
        "chairman_skrl/video", ["video.render_GS=true", "video.gs.camera=student", "video.gs.backend=worker"])
    with pytest.raises(ValueError, match=r"video\.render_GS"):
        experiment.load_run_config("chairman_skrl/video", ["video.render_GS=1"])
    scenario = experiment.make_run_scenario(cfg)
    assert tuple(camera.name for camera in scenario.cameras) == ("evaluation", "student")
    assert isinstance(scenario.cameras[1], MountedCameraConfig)
    genesis_steps, gs_steps, preview_steps, written_steps = [], [], [], []

    class Preview:
        def __init__(self, name):
            assert name == "student"
            self.is_open = True

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.is_open = False

        def update(self, rgb, state):
            preview_steps.append((int(rgb[0, 0, 0]), state.step_count))

    class Writer:
        def __init__(self, *_, **__):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def add(self, frame):
            written_steps.append(int(frame[0, 0, 0]))

    closed = []

    def gs_frame(state, camera):
        assert camera.name == "student"
        gs_steps.append(state.step_count)
        return torch.full((2, 2, 3), state.step_count, dtype=torch.uint8)

    bridge = SimpleNamespace(render_camera=gs_frame, close=lambda: closed.append(True))
    monkeypatch.setattr(PoseBridge, "from_scenario", lambda *_: bridge)
    monkeypatch.setattr(gs_preview, "GSPreview", Preview)
    monkeypatch.setattr(experiment, "FFmpegVideoWriter", Writer)
    env = SimpleNamespace(scenario=scenario, control_dt=.02, reset=lambda **_: (None, {}),
                          state=SimpleNamespace(stage=torch.zeros(1, dtype=torch.long), step_count=0))

    def genesis_frame(name, *, render):
        assert name == "evaluation" and render
        genesis_steps.append(env.state.step_count)
        return SimpleNamespace(rgb=torch.full((2, 2, 3), env.state.step_count, dtype=torch.uint8))

    def step(_):
        env.state.step_count += 4
        env.last_step_info = {"done": torch.tensor([False])}
        return None, {}

    env.sim = SimpleNamespace(get_camera_state=genesis_frame)
    env.step = step
    policy = SimpleNamespace(act=lambda *_, **__: (None, {}))
    experiment.record_video(env, policy, {**cfg["video"], "table": False, "seconds": .06}, tmp_path / "video.mp4")
    assert gs_steps == genesis_steps == written_steps == [0, 4, 8]
    assert preview_steps == [(0, 0), (4, 4), (8, 8)] and closed == [True]


def test_shared_tpv_uses_the_calibrated_camera_only_with_gs_enabled():
    classical = experiment.make_run_scenario(experiment.load_run_config(
        "chairman_skrl/video", ["video.render_GS=false"]))
    preview = experiment.make_run_scenario(experiment.load_run_config(
        "chairman_skrl/video", ["video.render_GS=true"]))
    assert len(preview.cameras) == 1
    assert preview.cameras[0].position == (-.5, -2.1, 1.8)
    assert classical.cameras[0].position != preview.cameras[0].position
    assert (classical.cameras[0].name, classical.cameras[0].fov) == (preview.cameras[0].name, preview.cameras[0].fov)
