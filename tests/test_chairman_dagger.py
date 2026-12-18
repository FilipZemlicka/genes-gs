import json
from types import SimpleNamespace

import torch

from configs.g1 import G1_JOINT_NAMES, UPPER_JOINT_NAMES
from policy.dagger.dagger import ChairmanDAgger, StudentController, apply_head_gradients
from policy.dagger.replay import SequenceReplay
from policy.dagger.student_net import EMBEDDING_SIZE, PROPRIO_SIZE, StudentNet


MODEL = {"gru_size": 5, "shared_hidden_dims": [8], "head_hidden_dims": [6]}


def test_gru_reset_cuts_only_that_worlds_memory_and_gradient():
    torch.manual_seed(4)
    net = StudentNet(MODEL)
    rgb = torch.randn(5, 2, EMBEDDING_SIZE, requires_grad=True)
    proprio = torch.randn(5, 2, PROPRIO_SIZE)
    hidden = torch.randn(2, net.hidden_size)
    resets = torch.zeros(5, 2, dtype=torch.bool)
    resets[2, 0] = True
    states = net.unroll(rgb, proprio, resets, hidden)
    restarted = net.unroll(rgb[2:, :1], proprio[2:, :1], resets[2:, :1], torch.zeros_like(hidden[:1]))
    uninterrupted = net.unroll(rgb[:, 1:], proprio[:, 1:], resets[:, 1:], hidden[1:])
    torch.testing.assert_close(states[2:, :1], restarted)
    torch.testing.assert_close(states[:, 1:], uninterrupted)
    grads, = torch.autograd.grad(states[-1].sum(), rgb)
    assert torch.count_nonzero(grads[:2, 0]) == 0
    assert grads[:2, 1].abs().sum() > 0


def test_replay_wrap_and_resume_keep_contiguous_sequences_per_world():
    replay = SequenceReplay(5, 2, 1, 1, "cpu")
    for step in range(8):
        codes = torch.tensor([step, 100 + step], dtype=torch.float32)
        replay.append({
            "embedding": codes[:, None].expand(-1, EMBEDDING_SIZE),
            "proprio": torch.zeros(2, PROPRIO_SIZE), "target": codes[:, None],
            "reset": codes.eq(5) | codes.eq(106), "hidden": codes[:, None] - 1,
        })
    restored = SequenceReplay(5, 2, 1, 1, "cpu")
    restored.load_state_dict(replay.state_dict())
    batch, initial = restored.sample(length=4, batch=16)
    code = batch["target"][..., 0]
    assert torch.all(code[1:] - code[:-1] == 1)
    assert torch.all(initial[:, 0] == code[0] - 1)
    assert torch.equal(batch["reset"], code.eq(5) | code.eq(106))
    torch.testing.assert_close(batch["embedding"][..., 0].float(), code)


def _controller(worlds=2, *, capture_rgb=False, augmentation=None):
    robot = SimpleNamespace(
        joints=SimpleNamespace(names=G1_JOINT_NAMES, position=torch.zeros(worlds, 43),
                               velocity=torch.zeros(worlds, 43)),
        links=SimpleNamespace(names=("imu_in_pelvis",), quaternion=torch.tensor([[[1., 0, 0, 0]]] * worlds),
                              angular_velocity=torch.zeros(worlds, 1, 3)),
    )
    env = SimpleNamespace(
        state=SimpleNamespace(robot=robot), scenario=SimpleNamespace(gravity=(0, 0, -9.81)),
        device=torch.device("cpu"), num_envs=worlds, num_actions=34, control_dt=.02,
        action_names=UPPER_JOINT_NAMES + ("vx", "vy", "yaw_rate"),
        action_space=SimpleNamespace(low=torch.full((34,), -1.), high=torch.ones(34)),
        reset_generation=torch.zeros(worlds, dtype=torch.long),
    )
    renders = []

    def render(_state, selection):
        ids = torch.arange(worlds)[selection]
        renders.append(ids.tolist())
        return torch.zeros(len(ids), 1, 1, 3, dtype=torch.uint8)

    controller = StudentController(
        env, StudentNet(MODEL), lambda images: images.new_zeros(len(images), EMBEDDING_SIZE),
        SimpleNamespace(render=render),
        {"imu_link": "imu_in_pelvis", "camera_interval_steps": 5, "gs": {"batch_size": 2}},
        capture_rgb=capture_rgb, augmentation=augmentation,
    )
    return controller, renders


def test_fpv_exports_encoder_input_and_reuses_it_until_next_camera_sample():
    controller, renders = _controller(worlds=1, capture_rgb=True)
    encoded = []

    def encoder(image):
        encoded.append(image)
        return image.new_zeros(len(image), EMBEDDING_SIZE)

    controller.encoder = encoder
    _, first = controller.act(None)
    _, held = controller.act(None)
    assert first["student_rgb"] is held["student_rgb"]
    assert first["student_rgb"].data_ptr() == encoded[0].data_ptr()
    controller.env.reset_generation[0] += 1
    _, next_frame = controller.act(None)
    assert renders == [[0], [0]]
    assert next_frame["student_rgb"].data_ptr() == encoded[1].data_ptr()


def test_online_resets_hidden_and_refreshes_only_the_reset_world():
    controller, renders = _controller()
    _, first = controller.observe()
    assert first["reset"].tolist() == [True, True]
    previous = controller.hidden
    controller.env.reset_generation[1] += 1
    _, observation = controller.observe()
    assert renders == [[0, 1], [1]]
    assert observation["reset"].tolist() == [False, True]
    assert torch.count_nonzero(observation["hidden"][1]) == 0
    inputs = controller.net.recurrent_inputs(observation["embedding"], observation["proprio"])
    expected = controller.net.gru(inputs, torch.stack((previous[0], torch.zeros_like(previous[1]))))
    torch.testing.assert_close(controller.hidden, expected)


def test_student_saves_the_augmented_sensors_used_online(monkeypatch):
    monkeypatch.setattr(torch, "randn_like", torch.ones_like)
    monkeypatch.setattr(torch, "randn", torch.ones)
    controller, renders = _controller(worlds=1, capture_rgb=True, augmentation={
        "observations": {"scale": 1, "std": {"joint_position": .01}},
        "rgb_brightness_std": .1,
    })
    controller.encoder = lambda images: images[:, 0, 0, :1].expand(-1, EMBEDDING_SIZE)
    _, observation = controller.observe()
    assert renders == [[0]]
    assert controller.last_rgb[0, 0].tolist() == [26, 26, 26]
    torch.testing.assert_close(observation["embedding"], torch.full((1, EMBEDDING_SIZE), 26, dtype=torch.float16))
    torch.testing.assert_close(observation["proprio"][:, :43], torch.full((1, 43), .01))
    torch.testing.assert_close(controller.env.state.robot.joints.position, torch.zeros(1, 43))


def test_beta_selects_the_whole_action_and_always_records_teacher_targets(tmp_path):
    controller, _ = _controller()
    env = controller.env
    env.get_observations = lambda: torch.zeros(2, 1)
    applied = []

    def step(action):
        applied.append(action.clone())
        return env.get_observations(), {}

    env.step = step
    labels = torch.full((2, 34), .9)
    teacher = SimpleNamespace(act=lambda *_args, **_kwargs: (labels, {}))
    cfg = {"training": {"rollout_steps": 1, "replay_steps": 3, "learning_rate": .001}}
    trainer = ChairmanDAgger(controller, teacher, cfg, tmp_path, {})
    assert trainer.collect(beta=1) == 1
    assert trainer.collect(beta=0) == 0
    torch.testing.assert_close(applied[0], labels)
    assert not torch.allclose(applied[1], labels)
    torch.testing.assert_close(trainer.replay.state_dict()["target"], labels.expand(2, -1, -1))


def test_training_prints_dagger_table_and_keeps_structured_metrics(tmp_path, capsys):
    controller, _ = _controller()
    env = controller.env
    env.scenario.reset_curriculum_enabled = False
    env.reset = lambda **_: None
    env.get_observations = lambda: torch.zeros(2, 1)
    env.step = lambda _: (env.get_observations(), {})
    teacher = SimpleNamespace(act=lambda *_args, **_kwargs: (torch.zeros(2, 34), {}))
    cfg = {"training": {"rollout_steps": 1, "replay_steps": 3, "learning_rate": .001, "iterations": 2,
                        "beta": 1., "beta_min": 0., "beta_decay": .5, "burn_in": 0, "save_interval": 1}}
    trainer = ChairmanDAgger(controller, teacher, cfg, tmp_path, {})
    trainer.iteration, trainer.env_steps = 24, 76800  # Resumed counters are cumulative.
    losses = iter({name: mse for name in controller.models} for mse in (0.25, 0.125))
    trainer.learn = lambda: next(losses)
    trainer.save = lambda: tmp_path / f"checkpoint_{trainer.env_steps:012d}.pt"
    result = trainer.train()
    output = capsys.readouterr().out
    assert "DAgger Rollout 1/2 (50.0%) | Iteration 25" in output
    assert "Beta" in output and "Teacher" in output and "Student" in output and "steps/s" in output
    assert all(name in output for name in controller.models)
    assert "Mean" in output and "0.125 (-0.125)" in output
    assert f"Last checkpoint {result.name}" in output
    assert '"head_mse"' not in output and "\x1b[" not in output
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [row["iteration"] for row in rows] == [25, 26]
    assert rows[-1]["env_steps"] == 76804 and rows[-1]["imitation_loss"] == 0.125
    assert 0 < rows[-1]["collection_seconds"] <= rows[-1]["seconds"]


def test_each_head_keeps_its_gradient_and_shared_gradients_are_normalized():
    torch.manual_seed(12)
    net = StudentNet(MODEL)
    embeddings = torch.randn(3, 2, EMBEDDING_SIZE)
    proprio = torch.randn(3, 2, PROPRIO_SIZE)
    hidden = net.unroll(embeddings, proprio, torch.zeros(3, 2, dtype=torch.bool), torch.zeros(2, net.hidden_size))
    losses = {name: action.square().mean() for name, action in net.actions(hidden).items()}
    shared = (*net.gru.parameters(), *net.shared.parameters())
    expected = [torch.zeros_like(param) for param in shared]
    expected_heads = {}
    for name, loss in losses.items():
        head = tuple(net.heads[name].parameters())
        grads = torch.autograd.grad(loss, shared + head, retain_graph=True)
        norm = torch.cat([grad.flatten() for grad in grads[:len(shared)]]).norm()
        for value, grad in zip(expected, grads):
            value.add_(grad / (len(losses) * norm))
        expected_heads[name] = grads[len(shared):]
    apply_head_gradients(net, losses, max_norm=100)
    for parameter, gradient in zip(shared, expected):
        torch.testing.assert_close(parameter.grad, gradient)
    for name, gradients in expected_heads.items():
        for parameter, gradient in zip(net.heads[name].parameters(), gradients):
            torch.testing.assert_close(parameter.grad, gradient)
