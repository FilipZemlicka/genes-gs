# ChairmanEnv — aktuální základ prostředí

`chairman_env_sk.py:ChairmanEnvSK` poskytuje nad stejným prostředím multi-agent
rozhraní pro šest politik skrl IPPO. Spouští se přes `main_skrl.py`; rozhraní,
konfigurace a příkazy popisuje [návod skrl](../configs/chairman_skrl/README.md).

```text
main.py: Scenario + zatím náhodné akce
    ↓ 34 hodnot pro každý paralelní svět
env/chairman_env.py: ChairmanEnv.step(actions)
    ├── 31 cílových úhlů pasu, paží a prstů
    ├── utils/walk.py: [vx, vy, yaw_rate] → motion.pt → 12 úhlů nohou
    └── genesis/genesis.py: set_targets → 4 × step → get_state
    ↓
obs: tensor [num_envs, 138] pro další vstup neuronky
```

## Rozhraní

```python
with ChairmanEnv(scenario) as env:
    obs, rewards = env.reset()
    actions = env.action_space.sample(env.num_envs)  # nebo neural_network(obs)
    obs, rewards = env.step(actions)
```

`reset()` i `step()` vracejí dvojici `(obs, rewards)`. `obs` je tensor
`[num_envs, num_observations]`; `rewards` je slovník s klíči `waist`, `right_arm`,
`left_arm`, `right_fingers`, `left_fingers`, `walking`, každý s tensorem `[num_envs]`.
Každá politika tak dostává svou odměnu pro každý svět. Při `reset()` jsou všechny
odměny nulové, protože se neprovedla žádná akce; i částečný reset vrací celý batch.

RewardManager vlastní prostředí jako `env.reward_manager`. Výchozí váhy se
načítají z task tříd, konfiguraci můžeš předat přes `reward_config=cfg` při
vytvoření prostředí nebo změnit přes `env.configure_rewards(cfg)`.
Prostředí samo zapne potřebné kontakty, kloubové cíle a inertial data.
`step()` spočítá odměny jednou a uloží je také do `env.rewards`.
`env.reward_manager.last_components` obsahuje jednotlivé složky.

Stage checkery, časové limity, přechody a auto-resety běží po každém řídicím
kroku. Odměna patří dokončenému kroku před resetem, zatímco `obs` může již
obsahovat počáteční pozorování nové epizody. `env.last_step_info` zachovává
výsledky checkerů, terminální pozorování a snapshot pro odměny.
PPO přebírá hotové odměny z `step()`; samo RewardManager nevytváří ani nevolá.

`action_space` a `observation_space` jsou jednoduché Torch popisy s `shape`,
`low`, `high`; nejde o Gymnasium. Rozměry neobsahují batch. Vstupy a výstupy
prostředí mají vždy první rozměr `num_envs`, i když jde o jediný svět.

## Action space: 34 hodnot

| Rozsah | Význam | Jednotky |
| --- | --- | --- |
| `0:31` | Cílové úhly v pořadí `UPPER_JOINT_NAMES` — pas, paže, prsty | rad |
| `31` | `vx`, dopředná rychlost robota | m/s |
| `32` | `vy`, boční rychlost robota | m/s |
| `33` | `yaw_rate`, rychlost otáčení | rad/s |

Úhly jsou absolutní cílové polohy, nikoli normalizované akce ani přírůstky.
Příkazy chůze jsou vztažené k tělu robota; `yaw_rate` není cílový úhel natočení.
Meze pro horní tělo určuje `RobotConfig` (případně URDF), meze příkazů chůze pohybová politika. `step()`
akce omezí na tyto meze. Pořadí lze číst přes `env.action_names`.

Periodu řízení určuje `environment.dt * environment.decimation`. Výchozí
nový trénink má `dt: 0.005`, `decimation: 4`, tedy 50 Hz. Původní SB3 model
v legacy konfiguracích má `dt: 0.01`, `decimation: 5`, tedy 20 Hz. Model nohou
se stejně jako v původním systému vyhodnotí jednou za řídicí krok a jeho fáze
se posune o skutečných 0.05 s. Cíle se drží přes všechny fyzikální kroky.
Rekurentní paměť i fázi chůze vlastní
`WalkingController`; reset prostředí je vynuluje pouze pro resetované světy.
Na disku je existující export `data/robot/g1/policies/motion.pt`. Jiný kompatibilní
TorchScript export lze zadat přes `motion_checkpoint` nebo `--motion-checkpoint`.

Veškerý kód chůze je v `utils/walk.py`: načtení modelu, příprava 47 vstupních
hodnot, LSTM inference, limity nohou a správa paměti. Použití mimo prostředí:

```python
from utils.walk import WalkingController

walker = WalkingController(num_envs=2, device="cuda", control_dt=0.02)
leg_targets = walker.walk(command, state.robot)  # command [2, 3] -> cíle [2, 12]
walker.reset([1])                              # pouze paměť druhého envu
```

Instanci vytvoř jednou a používej ji opakovaně. `walk()` neposouvá fyziku;
`ChairmanEnv` spojí cíle nohou s akcemi horního těla a předá je Genesis.
Indexy kloubů se připraví jednou pro každé pořadí názvů ve `RobotState`.
`capture_state` a `restore_state` zachovávají paměť chůze při curriculum snapshotech.

## Observation space: 138 hodnot

| Pole | Počet | Význam |
| --- | --- | --- |
| `base_linear_velocity` | 3 | Lineární rychlost v soustavě robota |
| `base_angular_velocity` | 3 | Úhlová rychlost v soustavě robota |
| `projected_gravity` | 3 | Směr gravitace v soustavě robota |
| `base_height` | 1 | Výška kořene robota |
| `joint_position` | 43 | Skutečné úhly, pořadí `G1_JOINT_NAMES` |
| `joint_velocity` | 43 | Skutečné kloubové rychlosti ve stejném pořadí |
| `chair_position` | 3 | Poloha pohyblivého dílu židle vůči robotovi |
| `chair_heading` | 2 | Sinus a kosinus relativního natočení židle |
| `right_hand_position` | 3 | Poloha pravé ruky vůči základně robota |
| `previous_action` | 34 | Předchozí aplikované úhly a příkazy chůze |

Pořadí určuje `DEFAULT_OBSERVATIONS`. Výběr a pořadí polí lze změnit parametrem
`observation_fields`; rozměry se dopočítají v `__init__`. Pro řezy použij
`env.observation_slices["chair_position"]`. Pozorování není automaticky normalizované.
Židle se sleduje přes její pohyblivý link `base_link`, nikoli ukotvený kořen URDF.

## Reset a čtení scény

```python
from copy import deepcopy

scene = deepcopy(env.get_state())
scene.robot.position[:, 2] = 0.8
scene.assets["chair"].position[:, 0] = 1.2
obs, rewards = env.reset(scene)
obs, rewards = env.reset(env_ids=[1], stage0_only=True)  # pouze svět 1, nulové odměny
```

Reset nastaví scénu přes nové rozhraní Genesis, vyčistí pohybovou paměť,
předchozí akce a čítače kroků při resetu do stage 0; při obnově snapshotu se
obnoví také rychlosti, předchozí akce a paměť chůze. `env.state` je aktuální `SceneState` po kroku/resetu;
`env.last_joint_targets` obsahuje poslední cíle všech 43 kloubů v pořadí
`env.state.robot.joints.names`.

Aktuální stage a její simulační čas jsou v `env.state.stage` a
`env.state.stage_elapsed`, oba s rozměrem `[num_envs]`. Čas je v sekundách;
počítá se z celočíselného počtu fyzikálních kroků od vstupu do dané stage.
Pro stage-podmíněnou neuronku lze do `observation_fields` přidat `"stage"`;
do pozorování přibude one-hot vektor délky `scenario.num_stages`.

`env.reset()` při aktivním curriculum vybírá stage 0 nebo dostupný snapshot.
`env.reset(stage0_only=True)` vždy použije task `init_stage0()`. Explicitní
`env.reset(scene)` považuje předanou vlastní konfiguraci za stage 0. Před úpravou
cachovaného stavu pro vlastní reset použij `deepcopy(env.get_state())`.

## Stages, časy a snapshoty

```python
scenario = Scenario(
    robot=robot_config,
    assets=(chair_config,),
    task_name="chairman",
    stage_time_limits=(10., 15., 20.),  # 3 stages; sekundy simulačního času
    reset_curriculum_enabled=True,
    snapshot_probability=0.1,          # při úspěšném přechodu do další stage
    snapshot_capacity_per_stage=1024,
    stage0_reset_probability=0.2,
    enable_disk_load=False,           # načíst banky při vytvoření prostředí
    enable_disk_save=False,           # archivovat nové snapshoty
    disk_save_probability=0.01,       # podíl snapshotů z RAM určený na disk
    snapshot_directory="outputs/snapshots/chairman",
)
```

Počet stages je délka `stage_time_limits`; pro každou musí existovat
`task/<task_name>/checker.py:check_stageN(state, scenario)`. Méně stages používá
jen příslušný začátek seznamu checkerů. Pro více než šest doplň další funkce.
Chairman má implementované podmínky všech šesti stages podle původních checkerů.
Jeho timeout nastává při překročení limitu (`stage_elapsed > limit`). Pokud nastane terminace současně s úspěchem,
má terminace přednost.

`utils/checker.py:check(env)` projde checkery a použije jejich výsledky pouze
pro envy v odpovídající stage. `step()` tuto funkci volá automaticky; opakované
volání před dalším krokem vrátí už zpracované masky `(success, term)`.
Úspěch mezistage pouze přepne stage a vynuluje její čas bez resetu fyziky.
Úspěch poslední stage dokončí epizodu a provede nový reset.

`env.last_step_info` obsahuje masky `success`, `term`, `done`, `timed_out`,
`task_success`, `stage_changed`, původní a následnou stage, vybranou reset stage
a terminální pozorování před auto-resetem. Důvody terminace jsou v `failure_masks`. `term` označuje neúspěch/timeout;
`done` zahrnuje i finální úspěch. Vrácené `obs` je už po případném resetu.

Snapshot banky jsou omezené kruhové buffery v CPU RAM, i při GPU simulaci. Ukládají
vstupy stage 1 a vyšších vzniklé skutečným úspěšným přechodem. Neobsahují RGB
ani odvozené linkové tensory; obsahují qpos, rychlosti všech DOF, kořenové pózy,
řídicí cíle, předchozí akci a rekurentní stav chůze. Kamerové pózy a místnost
jsou také zachované. Interní cache kontaktů solveru se při obnově vyčistí.

Při resetu jde zadaná pravděpodobnost do stage 0, zbývající pravděpodobnost se
rozdělí rovnoměrně mezi neprázdné banky. Bez snapshotů nebo s vypnutým
curriculum se vždy použije stage 0 přes `task/<task_name>/reset.py:init_stage0()`.
Počty uložených stavů jsou v `env.curriculum.snapshot_counts`. Při resetu se na
zařízení simulace přenášejí pouze vybrané snapshoty.

### Volitelný diskový archiv

`enable_disk_save=True` zapne ukládání do `snapshot_directory/stage_N/snapshot_*.pt`.
Pro každý nově zaznamenaný RAM snapshot se nezávisle losuje podle
`disk_save_probability`. Tato pravděpodobnost je podmíněná přijetím do RAM:
při `snapshot_probability=0.1` a `disk_save_probability=0.01` se na disk uloží
v průměru 0.1 % úspěšných přechodů. Soubory obsahují celé fyzikální i řídicí
snapshoty a metadata kompatibility. Jedno volání může uložit dávku snapshotů
do jediného souboru; finální `.pt` se objeví až po dokončení zápisu.

`enable_disk_load=True` načte archiv jednou při vytvoření prostředí do RAM.
Pro každou stage se upřednostní nejnovější soubory, nejvýše do
`snapshot_capacity_per_stage`. Načítané snapshoty se znovu nezapisují na disk.
Neexistující složka znamená prázdný archiv; nekompatibilní task nebo model
vyvolá chybu. Počet paralelních envů může být při dalším běhu jiný.

Relativní cesta se počítá od `Scenario.project_root`, standardně `genes-gs_v2`.
Oba přepínače jsou nezávislé a standardně vypnuté. Archiv na disku se automaticky
nemaže ani neomezuje RAM kapacitou. Volitelné zápisy jsou synchronní: krok,
který zapisuje, čeká na disk; ostatní kroky disk nepoužívají. I přenosy mezi RAM
a GPU mají režii oproti původním VRAM bankám.

## Spuštění

```bash
python main.py --no-headless
python main.py --headless --num-envs 4 --seconds 5
python main.py --headless --video outputs/chairman_env_demo.mp4
python main.py --headless --enable-disk-load --enable-disk-save --disk-save-probability 0.05 --snapshot-directory outputs/snapshots/chairman
```

Robot má standardně volnou základnu. `--no-free-base` ji upevní pro testování
kloubů. Náhodné akce v main jsou jen kontrola propojení; nejde o naučenou manipulaci
se židlí. Vizuální kamera při více envech zaznamenává svět 0.

Šest samostatných PPO sítí lze místo náhodných akcí zapnout přes
`--policy-config chairman/policies/ppo`; checkpoint přes `--policy-checkpoint outputs/policy.pt`.
Výběr pozorování a parametry každé sítě popisuje
[dokumentace PPO](../policy/ppo/README.md). Při spuštění bez run configu jde o inferenci;
tréninkové rozhraní `MultiPPO.collect()` a `update()` používá rewardy z konfigurace
nebo explicitně předanou reward funkci.

Historické konfigurace PPO/DAgger jsou v `configs/chairman/legacy/`; původní
`env/task_env.py` už není ve workspace. Aktuální main
spouští trénink přes `chairman/train_ppo`, reporty přes `chairman/eval_ppo` a
jedno-env video přes `chairman/eval_ppo_video`. Podrobnosti jsou v
[configs/README.md](../configs/README.md).
