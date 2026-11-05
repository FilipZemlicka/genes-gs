# Rozhraní Genesis

`Scenario` definuje objekty a parametry při vytvoření simulace. `SceneState`
popisuje jejich aktuální polohy a kloubové stavy.

## Čtení linků a jointů

```python
state = sim.get_state()
links = state.robot.links
position = links.position                # [num_envs, num_links, 3], metry
quaternion = links.quaternion            # [num_envs, num_links, 4], WXYZ
velocity = links.linear_velocity         # [num_envs, num_links, 3], m/s
angular_velocity = links.angular_velocity # [num_envs, num_links, 3], rad/s
packed = links.as_tensor()               # [num_envs, num_links, 13]

chair_links = state.assets["chair"].links  # stejné údaje pro všechny linky assetu
q = state.robot.joints.position          # [num_envs, num_joints]
dq = state.robot.joints.velocity
joint_bodies = state.robot.joints.child_links
joint_body_orientation = joint_bodies.quaternion
joint_body_velocity = joint_bodies.linear_velocity
joint_body_angular_velocity = joint_bodies.angular_velocity
```

Každý link má **13 hodnot** v pořadí `xyz`, kvaternion `wxyz`, lineární rychlost
`xyz`, úhlová rychlost `xyz`. Na sbalení do jednoho tensoru se paměť alokuje až
při zavolání `as_tensor()`. Běžné `get_state()` vrací jednotlivá pole.

Stejné rozhraní platí pro robota, všechny assety a `state.room.geometry`, pokud
místnost má fyzikální geometrii. Názvy a pořadí jsou v `links.names`.
Polohy jsou lokální pro každý paralelní env, rychlosti jsou ve světově
orientovaných osách těchto envů. Lineární rychlost odpovídá právě exportovanému
počátku linku; při posunu uživatelského rámce se upravuje o příslušný člen `ω × r`.

Joint má vlastní zobecněnou souřadnici `q` a rychlost `dq`: u rotačních kloubů
rad a rad/s, u posuvných m a m/s. `joints.child_links` poskytuje prostorové stavy
připojených těles v pořadí `joints.names`; nejde o samostatné joint-anchor rámce.
Jejich polohy, kvaterniony a rychlosti se vyberou tensorově až na vyžádání.
Mapování jmen/indexů je v Genesis připravené jednou a opakovaně se používá.

Čtení neposouvá fyziku ani nerenderuje. Vrácené tensory jsou odpojené od solveru,
takže další krok simulace nezmění dříve přečtený stav. Kořenová pole entity jsou
pohledy na odpovídající kořenový link stejného snapshotu.

V rámci jednoho kroku se celý `SceneState` ukládá do cache: opakované `get_state()`
vrací stejný objekt bez dalšího čtení solveru. `step()` a `reset()` cache zneplatní.
RGB se na první žádost doplní samostatně a také se v daném kroku renderuje jen
jednou. Cachovaný stav používej pro čtení; před úpravami pro reset si vytvoř kopii
pomocí `deepcopy(state)`. Po přímém zásahu přes nízkoúrovňové handly, například
`sim.robot.set_pos(...)`, zavolej `sim.invalidate_state_cache()`.

## Vytvoření scény a reset

```python
import torch
from copy import deepcopy
from core import Scenario, RobotConfig, AssetConfig, Pose
from utils.modules import integration

Genesis = integration("genesis/genesis.py").Genesis
scenario = Scenario(
    robot=RobotConfig(
        name="g1", file="data/robot/g1/urdf/g1_mygym.urdf",
        pose=Pose(position=(0.0, 0.0, 0.8)),
    ),
    assets=(AssetConfig(
        name="chair", file="data/assets/chair/urdf/chair.urdf", fixed=True,
        pose=Pose(position=(0.9, 0.0, 0.03)),
    ),),
    backend="cuda",
    headless=False,  # True = bez okna, False = živé interaktivní okno
    real_time=True, # zpomalí příliš rychlou simulaci na simulační čas
)

with Genesis(scenario) as sim:
    scene = deepcopy(sim.get_state())
    scene.robot.position[:] = torch.tensor([0.0, 0.0, 0.9], device=sim.device)
    scene.robot.joints.position[:] = 0.0
    scene.assets["chair"].position[:] = torch.tensor([1.2, 0.0, 0.03], device=sim.device)
    scene.assets["chair"].joints.position[:] = 0.0
    state = sim.reset(scene)

    sim.set_targets(state.robot.joints.position)
    sim.step()
    state = sim.reset()  # návrat k původnímu stavu po vytvoření simulace
```

`reset(scene)` nastaví kořenové polohy/orientace, kloubové polohy, místnost a
kamerové pózy. Vynuluje rychlosti, vyčistí stav solveru a nastaví kloubové cíle
robota na nové polohy. Neprovádí fyzikální krok. Polohy linků jsou dopočítané;
vstupní rychlosti, RGB a časová razítka se nepřebírají. Kamera se nastavuje přes
`position`, `look_at`, `up`; její kvaternion se odvodí z těchto hodnot.

Pro paralelní světy lze použít `sim.reset(scene, env_ids=[1, 3])`. Vstup stále
obsahuje celý batch `[num_envs, ...]`; změní se pouze vybrané světy a jejich
kamery. Celkový reset vynuluje i čas/počet kroků scény. Částečný reset ponechá
společný čas běžet dál. Prázdné `env_ids=[]` znamenají žádnou změnu.

Reset nastavuje existující objekty; modely, počet envů a rozměry kamer definuje
`Scenario` při vytvoření simulace. `headless` se také volí při vytvoření.
`real_time=True` omezuje příliš rychlý běh; při náročném vykreslování může být
simulace pomalejší. Nahrávání kamery funguje v obou režimech.

## Stage a snapshoty pro curriculum

`state.stage` obsahuje aktuální stage každého envu, `state.stage_elapsed` čas
od jejího začátku v sekundách. `sim.set_stage(env_ids, stage)` nastaví stage
a vynuluje její čas bez změny fyziky. `step()` čas posouvá podle `Scenario.dt`;
`reset()` vrací vybrané světy do stage 0 s nulovým časem. Samotný Genesis
nevyhodnocuje úspěch ani timeout; to zajišťuje `utils/checker.py`.

`sim.capture_snapshot(env_ids)` zachytí kompaktní fyzikální stav, včetně všech
DOF rychlostí a řídicích cílů. `sim.restore_snapshot(snapshot, env_ids)` ho obnoví
bez fyzikálního kroku; následnou stage nastaví curriculum. `ChairmanEnv` k němu
přidává také paměť chůze a předchozí akci. Tento mechanismus se používá pro
pokračování vyšších stages; běžný `reset(scene)` nadále nuluje rychlosti.

Spustitelná ukázka G1 se židlí, resetem a videem:

```bash
python scripts/random_joint_demo.py --no-headless --seconds 10
python scripts/random_joint_demo.py --headless --seconds 10
```
