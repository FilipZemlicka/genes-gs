"""Stage resets and bounded snapshot banks. Stage 0 comes from task/reset.py."""
from copy import deepcopy
import importlib
from uuid import uuid4
import torch


class StageResetCurriculum:
    """Bounded CPU RAM banks with optional persistent snapshot batches.

    A snapshot in bank k is created only at a successful k-1 -> k transition.
    Banks contain compact physics/controller tensors, never full link states/RGB.
    """
    def __init__(self, scenario, initial_state, *, reset_module=None):
        self.scenario = scenario
        self.device = initial_state.robot.position.device
        self.initial_state = deepcopy(initial_state)  # one-time protected template
        self.reset_module = reset_module or importlib.import_module(f"task.{scenario.task_name}.reset")
        if not callable(getattr(self.reset_module, "init_stage0", None)):
            raise ValueError("Task reset module must define init_stage0(initial_state, out=...)")
        self._stage0_targets = None
        self.banks = [None] * scenario.num_stages
        self.sizes = [0] * scenario.num_stages
        self.pointers = [0] * scenario.num_stages
        self.recorded_counts = [0] * scenario.num_stages
        self.disk_saved_counts = [0] * scenario.num_stages
        self.disk_loaded_counts = [0] * scenario.num_stages
        self.directory = scenario.resolve_path(scenario.snapshot_directory)
        # Deliberately independent of num_envs: snapshots can cross batch sizes.
        self.signature = {
            "task": scenario.task_name, "num_stages": scenario.num_stages,
            "dt": scenario.dt,
            "entities": [(entity.name, str(entity.file), entity.scale, entity.fixed,
                          entity.morph, entity.merge_fixed_links)
                         for entity in (scenario.robot, *scenario.assets)
                         + ((scenario.room,) if scenario.room is not None else ())],
            "joints": initial_state.robot.joints.names,
            "asset_joints": {name: entity.joints.names for name, entity in initial_state.assets.items()},
            "robot_links": initial_state.robot.links.names,
            "asset_links": {name: entity.links.names for name, entity in initial_state.assets.items()},
            "cameras": tuple(camera.name for camera in scenario.cameras),
        }
        if scenario.enable_disk_load:
            self.load_disk()

    @property
    def snapshot_counts(self):
        return tuple(self.sizes)

    @torch.no_grad()
    def record(self, stage, snapshot, *, persist=True):
        if not 0 < stage < self.scenario.num_stages:
            raise ValueError("Snapshots are entry states for stages 1..num_stages-1")
        if not snapshot or any(not isinstance(key, str) or not isinstance(value, torch.Tensor)
                               or value.ndim < 1 for key, value in snapshot.items()):
            raise ValueError("Snapshot must be a nonempty dictionary of batched tensors")
        count = len(next(iter(snapshot.values())))
        if any(len(value) != count for value in snapshot.values()):
            raise ValueError("Snapshot tensors must have the same batch size")
        if not count:
            return
        # Transfer only successful samples, never full link states or RGB.
        incoming = {key: value.detach().to("cpu") for key, value in snapshot.items()}
        capacity = self.scenario.snapshot_capacity_per_stage
        if self.banks[stage] is None:
            self.banks[stage] = {key: torch.empty((capacity,*value.shape[1:]),dtype=value.dtype,
                                                device="cpu") for key,value in incoming.items()}
        bank = self.banks[stage]
        if bank.keys() != incoming.keys() or any(bank[key].shape[1:] != value.shape[1:]
                                                or bank[key].dtype != value.dtype
                                                for key,value in incoming.items()):
            raise ValueError("Snapshot schema changed within a stage bank")
        if persist and self.scenario.enable_disk_save:
            self._save_disk(stage, incoming)
        if count >= capacity:
            for key,value in incoming.items():
                bank[key].copy_(value[-capacity:].detach())
            self.sizes[stage], self.pointers[stage] = capacity, 0
        else:
            slots = (torch.arange(count,device="cpu")+self.pointers[stage]) % capacity
            for key,value in incoming.items():
                bank[key].index_copy_(0,slots,value.detach())
            self.sizes[stage] = min(capacity,self.sizes[stage]+count)
            self.pointers[stage] = (self.pointers[stage]+count) % capacity
        if persist:
            self.recorded_counts[stage] += count

    def _save_disk(self, stage, snapshot):
        probability = self.scenario.disk_save_probability
        count = len(next(iter(snapshot.values())))
        if probability <= 0:
            return
        ids = (torch.rand(count, device="cpu") < probability).nonzero().flatten()
        if not ids.numel():
            return
        folder = self.directory / f"stage_{stage}"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"snapshot_{uuid4().hex}.pt"
        temporary = target.with_suffix(".tmp")
        payload = {"version": 1, "signature": self.signature, "stage": stage,
                   "tensors": {key: value.index_select(0, ids) for key,value in snapshot.items()}}
        try:
            torch.save(payload, temporary)
            temporary.replace(target)  # publish complete files only
            self.disk_saved_counts[stage] += ids.numel()
        finally:
            temporary.unlink(missing_ok=True)

    def load_disk(self):
        """Load newest batches up to each RAM bank's capacity; never re-save them.

        A missing directory is an empty bank. Incompatible archives fail early.
        Called once at startup when enable_disk_load is true.
        """
        for stage in range(1, self.scenario.num_stages):
            paths = sorted((self.directory / f"stage_{stage}").glob("snapshot_*.pt"),
                           key=lambda path: path.stat().st_mtime_ns, reverse=True)
            remaining = self.scenario.snapshot_capacity_per_stage
            for path in paths:
                if remaining <= 0:
                    break
                payload = torch.load(path, map_location="cpu", weights_only=True)
                if not isinstance(payload, dict) or payload.get("version") != 1 or payload.get("signature") != self.signature or payload.get("stage") != stage:
                    raise ValueError(f"Incompatible curriculum snapshot: {path}")
                tensors = payload.get("tensors")
                if not isinstance(tensors, dict) or not tensors or any(not isinstance(value, torch.Tensor) or value.ndim < 1 for value in tensors.values()):
                    raise ValueError(f"Invalid curriculum snapshot tensors: {path}")
                selected = {key: value[-remaining:] for key,value in tensors.items()}
                self.record(stage, selected, persist=False)
                count = len(next(iter(selected.values())))
                self.disk_loaded_counts[stage] += count
                remaining -= count

    def sample_stages(self, count):
        stages = torch.zeros(count,dtype=torch.long,device=self.device)
        available = [sid for sid in range(1,self.scenario.num_stages) if self.sizes[sid]]
        if not self.scenario.reset_curriculum_enabled or not available:
            return stages
        choices = torch.tensor(available,dtype=torch.long,device=self.device)
        selected = choices[torch.randint(len(available),(count,),device=self.device)]
        use_snapshot = torch.rand(count,device=self.device) >= self.scenario.stage0_reset_probability
        return torch.where(use_snapshot,selected,stages)

    def sample(self, stage, count):
        if not 0 < stage < len(self.banks) or not self.sizes[stage]:
            raise ValueError("No snapshots are available for this stage")
        slots = torch.randint(self.sizes[stage],(count,),device="cpu")
        return {key:value.index_select(0,slots).to(self.device) for key,value in self.banks[stage].items()}

    @torch.no_grad()
    def reset(self, env, env_ids, *, scene=None, stage0_only=False):
        ids = torch.as_tensor(env_ids,device=self.device)
        if ids.ndim != 1 or (ids.numel() and ids.dtype not in (torch.int32,torch.int64)) or ids.unique().numel() != ids.numel() or ((ids<0)|(ids>=env.num_envs)).any():
            raise ValueError("Reset needs unique valid environment indices")
        ids = ids.long()
        stages = torch.zeros_like(ids) if scene is not None or stage0_only else self.sample_stages(len(ids))
        initial_ids = ids[stages == 0]
        if initial_ids.numel():
            if scene is None:
                self._stage0_targets = self.reset_module.init_stage0(self.initial_state,out=self._stage0_targets)
                scene = self._stage0_targets
            env.sim.reset(scene,env_ids=initial_ids,return_state=False)
            env.walker.reset(initial_ids)
            env.previous_action[initial_ids] = 0
            env.last_joint_targets[initial_ids] = scene.robot.joints.position[initial_ids]
            env.sim.set_stage(initial_ids,0)
        for stage in range(1,self.scenario.num_stages):
            selected = ids[stages == stage]
            if selected.numel():
                env.restore_snapshot(self.sample(stage,len(selected)),selected,refresh_state=False)
                env.sim.set_stage(selected,stage)
        env.episode_steps[ids] = 0
        if hasattr(env,"reset_generation"):
            env.reset_generation[ids] += 1
        checker = getattr(env,"checker",None)
        if checker is not None:
            checker.reset_envs(ids)
        env.state = env.sim.get_state()  # one physics read after all reset groups
        return stages


def reset(env, env_ids, *, scene=None, stage0_only=False):
    """Public reset mechanism used by utils/checker.py and ChairmanEnv."""
    return env.curriculum.reset(env,env_ids,scene=scene,stage0_only=stage0_only)


# Earlier pipeline's CPU bank API is kept separately for compatibility.
class ResetCurriculum:
    def __init__(self, n_stages, cfg, device):
        self.cfg, self.device = cfg, torch.device(device)
        self.banks = [None] * n_stages
        self.sizes = [0] * n_stages
        self.pointers = [0] * n_stages

    @property
    def max_unlocked_stage(self):
        unlocked = 0
        for sid in range(1, len(self.banks)):
            if self.sizes[sid] < self.cfg["min_snapshots"]:
                break
            unlocked = sid
        return unlocked

    def record(self, stage, snapshot):
        if not 0 < stage < len(self.banks):
            raise ValueError("Only downstream stage entry snapshots can be recorded")
        incoming = {k: v.detach().to("cpu").clone() for k, v in snapshot.items()}
        count = len(next(iter(incoming.values())))
        if not count:
            return
        cap = self.cfg["capacity_per_stage"]
        if self.banks[stage] is None:
            self.banks[stage] = {k: torch.empty((cap, *v.shape[1:]), dtype=v.dtype, device="cpu") for k, v in incoming.items()}
        bank = self.banks[stage]
        if count >= cap:
            for key in bank:
                bank[key].copy_(incoming[key][-cap:])
            self.pointers[stage], self.sizes[stage] = 0, cap
            return
        ids = (torch.arange(count, device="cpu") + self.pointers[stage]) % cap
        for key in bank:
            bank[key][ids] = incoming[key]
        self.pointers[stage] = (self.pointers[stage] + count) % cap
        self.sizes[stage] = min(cap, self.sizes[stage] + count)

    def sample_stages(self, count):
        frontier = self.max_unlocked_stage
        if frontier == 0:
            return torch.zeros(count, dtype=torch.long, device=self.device)
        earlier = torch.randint(frontier, (count,), device=self.device)
        latest = torch.rand(count, device=self.device) < self.cfg["latest_stage_probability"]
        return torch.where(latest, frontier, earlier)

    def sample(self, stage, count):
        if stage == 0 or stage > self.max_unlocked_stage:
            raise ValueError("Stage is not unlocked for snapshot reset")
        indices = torch.randint(self.sizes[stage], (count,), device="cpu")
        return {k: v[indices].to(self.device) for k, v in self.banks[stage].items()}

    def state_dict(self):
        return {"banks": [None if b is None else {k: v[:self.sizes[s]].clone() for k, v in b.items()}
                          for s, b in enumerate(self.banks)]}

    def load_state_dict(self, state):
        if len(state["banks"]) != len(self.banks):
            raise ValueError("Checkpoint has a different number of stages")
        for sid, bank in enumerate(state["banks"]):
            if sid and bank is not None:
                self.record(sid, bank)

