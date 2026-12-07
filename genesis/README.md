# Rozhraní Genesis

`Scenario` definuje objekty a parametry při vytvoření simulace. `SceneState`
popisuje jejich aktuální polohy a kloubové stavy.

## Konfigurace robota

`core/robot.py` obsahuje model, podklady pro renderování a fyzikální parametry
robota. Původní `file`, `kp`, `kd` a `force_limit` zůstávají podporované.

```python
from core import RobotConfig, Pose

robot = RobotConfig(
    name="robot",
    urdf_file="data/robot/example/robot.urdf",  # alternativa k file
    gaussian_dir="data/robot/example/gaussians",
    gaussian_files={"hand": "data/robot/example/custom_hand.ply"},
    pose=Pose(position=(0., 0., .8)),
    fixed=False,
    joint_names=("elbow", "wrist"),
    link_names=("arm", "hand"),
    base_link_name="base",
    merge_fixed_links=True,
    links_to_keep=("hand",),
    initial_joint_positions=(0., 0.),
    kp={"elbow": 100., "wrist": 20.},
    kd=2.,
    stiffness=0.,
    damping=(.1, .05),
    armature=.01,
    frictionloss=.02,
    force_limit=(30., 5.),
    velocity_limit=(2., 3.),
    joint_lower_limits=(-1., -.5),
    joint_upper_limits=(1., .5),
    friction=.7,
    gravity_compensation=0.,
)
```

- `joint_names` vybírá řízené skalární klouby a jejich pořadí. Prázdné pole
  znamená všechny skalární klouby z modelu. Názvy se ověřují proti modelu.
- `kp`, `kd`, `stiffness`, `damping`, `armature`, `frictionloss`, `force_limit`,
  `velocity_limit` a oba polohové limity přijímají jednu společnou hodnotu,
  vektor v pořadí `joint_names`, nebo kompletní slovník podle jmen kloubů.
  `initial_joint_positions` je vektor v tomto pořadí.
- `kp` a `kd` jsou zesílení PD regulátoru. `stiffness` a `damping` nastavují
  pasivní pružinu a tlumení fyzikálního kloubu. `armature` přidává setrvačnost
  pohonu a `frictionloss` tření kloubu. `None` ponechá hodnotu modelu/Genesis.
- `force_limit` omezuje sílu či moment pohonu symetricky. Dvojice
  `joint_lower_limits`, `joint_upper_limits` mění limity přímo v solveru;
  řídicí cíle a rozsah akcí `ChairmanEnv` se omezují na stejné meze.
- `velocity_limit` omezuje vzdálenost řídicího cíle od aktuální polohy na
  `velocity_limit * Scenario.dt` při každém fyzikálním kroku. Jde o regulaci
  cíle polohy, nikoli tvrdý limit skutečné rychlosti: setrvačnost, kontakty
  nebo vnější síly jej mohou překročit. U rotačních kloubů jsou jednotky
  rad, rad/s a N·m; u posuvných m, m/s a N.
- `link_names` deklaruje požadované linky, `base_link_name` ověřuje kořenový
  link. Stav nadále obsahuje všechny linky modelu. Požadované linky,
  `links_to_keep` a explicitně mapované Gaussian linky se zachovají při
  slučování fixních spojů.
- `gaussian_dir` hledá PLY soubory pojmenované přesně `<link>.ply`.
  `gaussian_files` přiřazuje vlastní soubory konkrétním linkům a má přednost.
  `sim.get_robot_gaussian_files()` vrací absolutní cesty pro externí renderer;
  samotný Genesis tím nezačne vykreslovat splaty. Soubory mají být v lokálním
  rámci odpovídajícího linku. Chybějící explicitní soubor nebo adresář je chyba;
  link bez odpovídajícího souboru v adresáři se vynechá.
- `convexify`, `recompute_inertia` a `requires_jac_and_IK` řídí import geometrie.
  `friction` je kontaktní tření, `density` hustota pro odhad hmotnosti z geometrie
  a `gravity_compensation=1` kompenzuje gravitaci. Hmotnosti a tenzory setrvačnosti
  se standardně načítají z URDF; `density` je automaticky nepřepíše.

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

Pro těžiště a hmotnosti robotích linků použij volitelný snapshot:

```python
state = sim.get_state(include_link_inertials=True)
centers = state.robot.links.center_of_mass  # [num_envs, num_links, 3], metry
masses = state.robot.links.mass             # [num_links] nebo [num_envs, num_links], kg
parents = state.robot.links.parent_names    # rodič každého linku, None pro kořen
```

Genesis World 1.4.5 čte těžiště přes `get_links_pos(ref=gs.link_ref_frame.link_COM)`
a aktuální hmotnosti přes `get_links_mass()`. Starší rozhraní používá
`get_links_pos(ref="link_com")` a přičítá změny hmotností z polí `mass_shift`.
Používá se načtený model, včetně slučování fixních linků a změn setrvačnosti.
Tyto údaje se načítají pouze na žádost, jednou pro daný snapshot. Bez žádosti
jsou `center_of_mass` a `mass` rovné `None`; topologie je dostupná vždy.
Snapshot drží vlastní kopie tensorů, které nezmění další krok ani reset.
Těžiště používají stejné souřadnicové osy jako ostatní prostorové stavy;
zohledňují fyzikální inertial offsety místo počátku linku.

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
