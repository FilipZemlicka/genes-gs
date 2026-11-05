import subprocess
import sys

import pytest
import yaml

from policy.ppo.multi_ppo import load_policy_config
from utils.config import ROOT
from utils.experiment import load_run_config


@pytest.mark.parametrize('path,mode', [
    ('chairman/train_ppo','train'),
    ('chairman/eval_ppo','eval'),
    ('chairman/eval_ppo_video','eval_video'),
])
def test_task_configs_resolve(path,mode):
    config=load_run_config(path,['environment.num_envs=3'])
    assert config['task']=='chairman'
    assert config['mode']==mode
    assert config['environment']['num_envs']==(1 if mode=='eval_video' else 3)


def test_policy_config_is_task_local_and_cwd_independent(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    default=load_policy_config()
    assert default==load_policy_config('chairman/policies/ppo')
    assert default==load_policy_config(ROOT/'configs/chairman/policies/ppo.yaml')
    assert default['name']=='multi_ppo' and len(default['policies'])==6
    assert not (ROOT/'configs/policy').exists()


def test_main_print_config_does_not_require_simulator(tmp_path):
    result=subprocess.run([sys.executable,str(ROOT/'main.py'),
                           'chairman/train_ppo','--print-config'],
                          cwd=tmp_path,capture_output=True,text=True,check=True)
    assert yaml.safe_load(result.stdout)['mode']=='train'


@pytest.mark.parametrize('flags,expected', [
    ([],True),
    (['--no-headless'],False),
    (['--headless'],True),
    (['environment.headless=false'],False),
    (['environment.headless=true','--no-headless'],False),
    (['environment.headless=false','--headless'],True),
])
def test_config_headless_cli_override_reaches_scenario(tmp_path,flags,expected):
    from utils.experiment import make_run_scenario
    result=subprocess.run([sys.executable,str(ROOT/'main.py'),
                           'chairman/eval_ppo_video_legacy',*flags,'--print-config'],
                          cwd=tmp_path,capture_output=True,text=True,check=True)
    config=yaml.safe_load(result.stdout)
    assert config['environment']['headless'] is expected
    scenario=make_run_scenario(config)
    assert scenario.headless is expected
    assert scenario.real_time is (not expected)
