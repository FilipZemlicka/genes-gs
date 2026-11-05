# Šest PPO politik pro ChairmanEnv

Aktuální implementace je `multi_ppo.py`. Každá část má vlastní actor, critic,
Gaussovské rozdělení akcí a Adam optimizer. Sítě nesdílejí váhy. Každá se učí
vlastním PPO poměrem a clippingem; jejich log-probability se nesčítají do jednoho
společného poměru. Všechny politiky řídí stejnou scénu ve stejném kroku.

| Politika | Výstup | Rozměr |
| --- | --- | --- |
| `right_arm` | Pravé rameno, loket a zápěstí | 7 |
| `right_fingers` | Prsty pravé ruky | 7 |
| `left_arm` | Levé rameno, loket a zápěstí | 7 |
| `left_fingers` | Prsty levé ruky | 7 |
| `waist` | Yaw, roll, pitch pasu | 3 |
| `walking` | Rychlosti v soustavě robota `vx`, `vy`, `yaw_rate` | 3 |

```text
pozorování ChairmanEnv
  ├── výběr pravé paže  → actor + critic → 7 úhlů
  ├── výběr pravé ruky  → actor + critic → 7 úhlů prstů
  ├── výběr levé paže   → actor + critic → 7 úhlů
  ├── výběr levé ruky   → actor + critic → 7 úhlů prstů
  ├── výběr pasu        → actor + critic → 3 úhly
  └── výběr chůze       → actor + critic → vx, vy, yaw_rate
                                         ↓
                              společný vektor [N, 34]
                                         ↓
                              ChairmanEnv.step(actions)
                                         ↓
                         motion.pt dopočítá 12 úhlů nohou
```

Pořadí výsledného vektoru odpovídá `env.action_names`; při skládání se používají
jména kloubů, nikoli pořadí politik v YAML. Akce jsou přes `tanh` a afinní
transformaci převedené přímo do mezí prostředí. Výstupy pro klouby tedy jsou
absolutní radiány, pro chůzi m/s a rad/s. Politika chůze nepředpovídá úhly nohou.

## Konfigurace

Použij [configs/chairman/policies/ppo.yaml](../../configs/chairman/policies/ppo.yaml). Jde o samostatný
config nového prostředí, načítaný `load_policy_config()`. Starý `ppo.py` a
`configs/chairman/legacy/base.yaml` patří k dřívější pipeline a tento config nepoužívají.

`defaults` nastavuje společné hodnoty; každá položka v `policies` je může přepsat:

```yaml
policies:
  waist:
    actor_hidden_dims: [128, 64]
    critic_hidden_dims: [256, 128]
    activation: elu
    learning_rate: 0.0003
    initial_std: 0.5
    observations:
      - projected_gravity
      - chair_position
      - stage
      - {field: joint_position, group: waist}
      - {field: joint_velocity, group: waist}
    critic_observations:
      - joint_position
      - joint_velocity
      - chair_position
      - stage
```

Tento příklad mění pouze položku `waist`; config musí obsahovat všech šest politik.
Rozměry vstupů se odvodí z výběru pozorování, výstupy z vlastněných kloubů.
`actor_hidden_dims` a `critic_hidden_dims` určují počet i šířku skrytých vrstev;
prázdný seznam znamená lineární síť. Podporované aktivace jsou `elu`, `relu`,
`tanh`, `silu`. `initial_std` je směrodatná odchylka před `tanh`; dále se učí.

Další parametry každé politiky jsou `gamma`, `gae_lambda`, `clip_ratio`,
`value_coef`, `entropy_coef`, `max_grad_norm`, `epochs`, `minibatch_size`.
Entropická regularizace používá entropii základního Gaussovského rozdělení.

Řetězec v `observations` vybere celé pole prostředí. Zápis `{field: ..., group: ...}`
vybere jen komponenty dané skupiny z `joint_position`, `joint_velocity` nebo
`previous_action`. Skupiny mají jména politik; pro polohy/rychlosti nohou je
navíc `legs`. `walking` lze vybírat z `previous_action`, protože její výstupy
nejsou úhly kloubů. `stage` je one-hot vektor, jehož délka odpovídá počtu stages.
`critic_observations` je volitelné; bez něj critic dostane stejný vstup jako actor.

## Použití

```python
from env.chairman_env import ChairmanEnv
from policy.ppo.multi_ppo import MultiPPO, load_policy_config, observation_fields

cfg = load_policy_config("chairman/policies/ppo")
with ChairmanEnv(scenario, observation_fields=observation_fields(cfg)) as env:
    policy = MultiPPO(env, cfg)
    obs = env.reset()
    actions, rollout_data = policy.act(obs)
    obs = env.step(actions)
    # Pro vyhodnocení: policy.act(obs, deterministic=True)
```

`observation_fields(cfg)` připraví sjednocení potřebných polí prostředí. Každá
politika pak dostává pouze svůj předpočítaný výběr. Jsou podporované i
`left_hand_position` a `right_hand_position`, obě relativně k robotovi.

Pro učení je připravený skutečný sběr rolloutů, GAE a PPO update:

```python
# compute_rewards(env) musí vracet tensor [N] společný všem politikám,
# nebo slovník se šesti jmény politik a šesti tensory [N].
batch = policy.collect(env, reward_fn=compute_rewards, rollout_steps=32)
metrics = policy.update(batch)
policy.save("outputs/policy.pt")
policy.load("outputs/policy.pt", training=True)  # také optimizery a počet updatů
```

Reward funkce se volá po `env.step()`. Po auto-resetu už `env.state` obsahuje
novou scénu, proto terminální odměnu určuj z `env.last_step_info`, například
`task_success`, `term` a `terminal_observation`, nebo z výsledků task hooků.
Timeouty bootstrapují z terminálního pozorování; fyzická selhání a finální úspěch
nebootstrapují. GAE nikdy nepřechází přes reset do další epizody.

Bez explicitní `reward_fn` použije `collect()` obecný `utils/rewards.py:RewardManager`.
Funkce, výchozí váhy a stages načte z tasku; `reward_terms` a
`policies.<name>.rewards` v YAML slouží jako volitelné overrides.
Reward funkce a jejich výchozí per-policy váhy jsou implementované v
[task/chairman/rewards.py](../../task/chairman/rewards.py). RewardManager používá
stav, akce i stages dokončeného kroku před resetem. Vlastní `reward_fn` má
přednost před konfigurací; může číst `last_step_info["reward_state"]`,
`last_step_info["actions"]` a `last_step_info["previous_actions"]`.

Checkpoint obsahuje váhy, konfiguraci, rozložení vstupů/výstupů,
optimizery a počet updatů; neobsahuje stav fyziky ani reset curriculum.
Neslučitelná konfigurace při `load()` vyvolá chybu.

## Kontrola na scéně

Z kořene `genes-gs_v2`:

```bash
python main.py --headless --num-envs 2 --seconds 5 --policy-config chairman/policies/ppo
python main.py --no-headless --policy-config chairman/policies/ppo --policy-checkpoint outputs/policy.pt
```

Bez checkpointu jde o deterministické výstupy náhodně inicializovaných sítí.
Tyto příkazy bez run configu provádějí inferenci. Plné režimy jsou:

```bash
python main.py chairman/train_ppo
python main.py chairman/eval_ppo evaluation.model_directory=outputs/chairman/MUJ_BEH
python main.py chairman/eval_ppo_video evaluation.model_directory=outputs/chairman/MUJ_BEH video.checkpoint=checkpoint_000000102400.pt video.view=robot
```

Nastavení a výstupy popisuje [configs/README.md](../../configs/README.md).
