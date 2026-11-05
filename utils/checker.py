"""Evaluate each configured task stage once for a vector environment."""
import importlib
import inspect
from functools import partial
import torch
from utils import reset_curiculum


class StageChecker:
    def __init__(self, scenario, device, *, checker_module=None, control_dt=.02):
        self.scenario = scenario
        self.device = torch.device(device)
        module = checker_module or importlib.import_module(f"task.{scenario.task_name}.checker")
        factory = getattr(module,"create_checker_context",None)
        self.context = factory(scenario,self.device,control_dt) if factory is not None else None
        self.timeout_strict = getattr(module,"TIMEOUT_STRICT",False)
        self.functions = []
        for sid in range(scenario.num_stages):
            function = getattr(module,f"check_stage{sid}",None)
            if not callable(function):
                raise ValueError(f"Task {scenario.task_name!r} is missing check_stage{sid}")
            if self.context is not None and "context" in inspect.signature(function).parameters:
                function = partial(function,context=self.context)
            self.functions.append(function)
        self.limits = torch.tensor(scenario.stage_time_limits,dtype=torch.float64,device=self.device)
        self._last_result = None

    def invalidate(self):
        self._last_result = None

    def reset_envs(self, env_ids):
        if self.context is not None:
            self.context.reset(env_ids)

    @torch.no_grad()
    def check(self, env):
        """Return success/term masks from the completed step, before auto-reset.

        Termination wins over simultaneous success. Intermediate success keeps
        physics running; success of the final stage completes the episode.
        Repeated calls within the same env.step return the already handled result.
        """
        if self._last_result is not None:
            return self._last_result
        state = env.state
        if self.context is not None:
            self.context.prepare(state)
        before = state.stage.clone()
        success = torch.zeros(env.num_envs,dtype=torch.bool,device=self.device)
        term = torch.zeros_like(success)
        for sid,function in enumerate(self.functions):
            passed,failed = function(state,self.scenario)
            for mask in (passed,failed):
                if mask.shape != success.shape or mask.dtype != torch.bool or mask.device != self.device:
                    raise ValueError("Stage checker masks must be bool [num_envs] on the environment device")
            active = before == sid
            success |= passed & active
            term |= failed & active
        timed_out = (state.stage_elapsed > self.limits[before] if self.timeout_strict
                     else state.stage_elapsed >= self.limits[before])
        term |= timed_out  # enforce the contract also for future/custom stage checkers
        success &= ~term
        advance = success & (before < self.scenario.num_stages-1)
        final_success = success & (before == self.scenario.num_stages-1)
        done = term | final_success
        physical_failure = torch.zeros_like(term)
        if self.context is not None:
            for name,mask in self.context.failures.items():
                if name != "stage_timeout":
                    physical_failure |= mask
        # A fall at the timeout boundary is a true terminal state, not a time-limit bootstrap.
        terminated = final_success | (term & (~timed_out | physical_failure))
        truncated = timed_out & ~terminated
        done_ids = done.nonzero().flatten()
        terminal_obs = env.get_observations() if done_ids.numel() else None

        probability = self.scenario.snapshot_probability
        if self.scenario.reset_curriculum_enabled and probability > 0:
            save = advance if probability == 1 else advance & (torch.rand(env.num_envs,device=self.device)<probability)
            for sid in range(self.scenario.num_stages-1):
                ids = (save & (before == sid)).nonzero().flatten()
                if ids.numel():
                    env.curriculum.record(sid+1,env.capture_snapshot(ids))
        for sid in range(self.scenario.num_stages-1):
            ids = (advance & (before == sid)).nonzero().flatten()
            if ids.numel():
                env.sim.set_stage(ids,sid+1)

        reset_stages = torch.full_like(before,-1)
        if done_ids.numel() and getattr(env, "auto_reset", True):
            reset_stages[done_ids] = reset_curiculum.reset(env,done_ids)
        else:
            env.state = env.sim.get_state()  # metadata update reuses cached physics tensors
        env.last_step_info = {
            "success":success, "term":term, "done":done, "timed_out":timed_out,
            "terminated":terminated, "truncated":truncated,
            "task_success":final_success, "stage_changed":advance,
            "stage_before":before, "stage_after":env.state.stage.clone(),
            "reset_stage":reset_stages, "terminal_observation":terminal_obs,
            "failure_masks": ({name: mask.clone() for name,mask in self.context.failures.items()}
                              if self.context is not None else {}),
        }
        self._last_result = success,term
        return self._last_result


def check(env):
    """Dispatch task checks and stage transitions/resets for ChairmanEnv."""
    return env.checker.check(env)
