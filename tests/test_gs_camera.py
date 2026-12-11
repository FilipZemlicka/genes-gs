import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bridge.pose_bridge import PoseBridge
from core import MountedCameraConfig
from utils import experiment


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

    cfg = experiment.load_run_config("chairman_skrl/video", ["video.render_GS=true", "video.gs.camera=student"])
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
