# Trénink a evaluace podle konfigurace

Větev se šesti politikami přes knihovnu **skrl IPPO** se spouští přes
`main_skrl.py`; její kompletní konfigurace a příklady jsou v
[chairman_skrl/README.md](chairman_skrl/README.md).

Vizuální student DAgger se spouští přes `python main.py chairman_dagger/train`.
Konfiguraci sběru sekvencí, evaluace a videa popisuje
[chairman_dagger/README.md](chairman_dagger/README.md).

## Šum při tréninku a evaluaci Chairman

Každá varianta má vlastní soubor s nastavením šumu.
[`chairman_share/noise.yaml`](chairman_share/noise.yaml),
[`chairman_skrl/noise.yaml`](chairman_skrl/noise.yaml),
[`chairman_dagger/noise.yaml`](chairman_dagger/noise.yaml).

Hodnoty `std` jsou směrodatné odchylky v jednotkách daného vstupu nebo povelu.
Šum vstupů a povelů se zapíná samostatně přes `augmentation.observations.scale`
a `augmentation.actions.scale`. Hodnota `0` šum vypne a `1` použije uvedené
odchylky. Obě škály jsou ve výchozím nastavení nulové.

```bash
python main.py chairman_share/train augmentation.observations.scale=1
python main_skrl.py chairman_skrl/train augmentation.observations.scale=1
python main.py chairman_dagger/train augmentation.observations.scale=1 augmentation.rgb_brightness_std=0.03
python main.py chairman_dagger/eval augmentation.observations.scale=1 augmentation.rgb_brightness_std=0.03
```

Stejné přepínače fungují v konfiguracích `eval` a `video`. Pro měření vlivu
šumu spusť evaluaci stejného checkpointu se stejným seedem nejdřív s nulovými
hodnotami a pak s hodnotami, které chceš otestovat.
Pro distilaci nově natrénovaného sdíleného teachera nastav v DAgger tréninku
`teacher.kind=chairman_share` a `teacher.checkpoint` na jeho uložený model.

Teacher dostává šum do spojitých měření. DAgger používá čistý povel teachera
jako cíl a ukládá přesně tu propriocepci a obrazové příznaky, které viděl
student. `rgb_brightness_std` přidává jeden posun jasu na nový snímek jako
podíl z rozsahu 0–255. Při zapnutém šumu akce se perturbace přidá k povelu,
který byl vybrán pro vykonání, před limity kloubů a rychlosti změny povelu.

```text
configs/
├── robots/g1.py                # G1, kloubové parametry, URDF a složka splatů
├── assets/chair/chair.py       # židle, URDF a kalibrace splatu k linku
├── assets/chair2/chair2.py     # druhá varianta fyzické židle
├── rooms/room/room.py          # sken místnosti a jeho transformace do scény
└── chairman/
    ├── train_ppo.yaml          # skutečný trénink šesti PPO sítí
    ├── eval_ppo.yaml           # všechny checkpointy → CSV + šest grafů
    ├── eval_ppo_video.yaml     # jeden checkpoint → video, vždy jeden env
    ├── base.yaml               # společná scéna, curriculum a výchozí nastavení
    └── policies/ppo.yaml       # architektury sítí, vstupy a PPO hyperparametry
```

G1 se nastavuje v `configs/robots/g1.py`. `G1_CONFIG` je instance `core.robot.RobotConfig`;
tabulka `JOINTS` definuje pro každý kloub `(kp, kd, torque_limit, lower_limit,
upper_limit, initial_position)`. Z ní se odvozují všechny kloubové parametry
i jejich pořadí. Soubor obsahuje také cesty k URDF, modelu chůze a Gaussian
souborům, jména linků, výchozí pózu a volby importu.

```python
from configs.robots.g1 import make_g1_config

robot = make_g1_config()              # pevná základna podle původního configu
walking_robot = make_g1_config(fixed=False)
```

Každé volání vrátí nezávislou kopii konfigurace. `main.py` i joint demo používají
tento zdroj; běhové `free_base`, `robot_position` a případně `robot_urdf` ho mohou
přepsat. Python kód v `data/robot/g1` není; jména a parametry se importují přímo
z `configs.robots.g1`, inference chůze je v `utils/walk.py`, mapování splatů v
`utils/gaussians.py` a obecné čtení URDF limitů v `utils/urdf.py`.
Původní actuator `stiffness/damping` jsou zde `kp/kd`;
pasivní `stiffness/damping` se ponechávají modelu. Globální přepínače kolizí
patří do `Scenario`. USD/MJCF a volby pro jiné simulátory nejsou součástí
konfigurace používané tímto Genesis URDF rozhraním.

## Objekty a kamery ve scéně

Scéna odkazuje na modely jménem. Odkaz `chair: chair` přiřadí model
z `configs/assets/chair/chair.py` objektu, který úloha zná jako `chair`.

```yaml
environment:
  robot: g1
  assets:
    chair: chair
  room: room
```

Varianta `chair: {model: chair2}` používá URDF i splat druhé židle.
Mapování s `model` může obsahovat i scénové přepisy jako `file` a `pose`.
Dosavadní definice s `file`, `morph` (`urdf` nebo `mesh`) a `pose` fungují
pro vlastní objekty. Fyzická `pose` platí při vytvoření scény. Chairman při
resetu fáze 0 vybírá pózu robota a židle podle `task/chairman/reset.py`.

V profilu židle určuje `gaussian.pose` lokální posun a orientaci splatu vůči
`gaussian.pose_link`. Bridge po této korekci přidá aktuální pózu linku z Genesis.
Kvaterniony jsou v pořadí WXYZ. `gaussian.scale` je násobek fyzického měřítka.
Profil místnosti nastavuje pózu skenu a jeho měřítko ve světě.

Kamera má vlastní `position`, `look_at`, `up`, `width`, `height`, `fov` a
volitelný `env_index`. Položka `enabled: false` umožňuje použít kameru jen pro
video. Video ji aktivuje podle jména v `video.camera`.

Další úloha má vlastní složku `configs/<task>/`. Reward třídy, výchozí váhy a
stages patří do `task/chairman/rewards.py`; `policies/ppo.yaml` je může přepsat.
Tyto soubory se samostatně načítají do checkpointu, aby evaluace používala
stejnou architekturu, výběr pozorování a konfiguraci rewardů jako trénink.
Samotné Python reward třídy se do checkpointu nekopírují: evaluace používá
aktuální task kód, proto pro srovnání modelů zachovej jeho verzi.

Všechny příkazy spusť z `genes-gs_v2`, případně použij absolutní cestu k main.py.
Relativní cesty k modelům, checkpointům a výstupům začínají v `genes-gs_v2`,
nezávisle na pracovní složce. `extends` se počítá od kořene `configs/`.

## Trénink

```bash
python main.py chairman/train_ppo
python main.py chairman/train_ppo environment.num_envs=2 training.iterations=2 training.rollout_steps=8
python main.py chairman/train_ppo --print-config
```

Trénink volá `collect()` a `update()` s aktivními gradienty. Každý běh vytvoří
`outputs/chairman/<model_name>_<čas>/` obsahující:

- `config.yaml` a `policy_config.yaml`;
- `metrics.jsonl` s odměnou a loss pro každou politiku;
- `tensorboard/` s event soubory;
- počáteční `checkpoint_000000000000.pt`, periodické checkpointy a poslední model.

Číslo checkpointu je celkový počet přechodů všech envů, tedy
`num_envs × rollout_steps × počet updatů`, nikoli počet samotných řídicích kroků.
Checkpoint obsahuje všech šest actorů/criticů, optimizery a počítadla. Pro resume
nastav `training.checkpoint` na cestu ke konkrétnímu `.pt` souboru. `iterations`
pak určuje počet dalších updatů a vznikne nová výstupní složka. Fyzikální stav
ani banky curriculum nejsou součástí PPO checkpointu; scéna se při resume resetuje.
Archivované curriculum snapshoty lze načítat přes `environment.enable_disk_load`.

**Reward funkce i checkery jsou převedené z původního Chairman systému.**
Trénink už používá jejich skutečné hodnoty a per-policy váhy; úspěšnost závisí
na učení a případném dalším ladění odměn.
Výchozí časy stages jsou 16, 8, 6, 16, 4, 4 s, timeout nastává při jejich překročení.
Podmínky a pevné referenční body židle popisuje [task README](../task/chairman/README.md).

## TensorBoard

`chairman` i `chairman_skrl` zapisují metriky po každém rolloutu.
V interaktivním terminálu se přehled tréninku průběžně překresluje. Při
přesměrování výstupu se tabulka vypíše po prvním, každém padesátém a posledním
rolloutu. Rozdíl v závorce u odměny a lossu se počítá vůči průměru až deseti
předchozích rolloutů. `Active avg` ukazuje průměrný počet prostředí ve fázi
a `Completed` počet jejích ukončených pokusů v daném rolloutu.
Příkaz spusť ve stejném prostředí jako trénink.

```bash
tensorboard --logdir outputs
```

Osa X je `env_steps`, součet řídicích kroků všech prostředí. Zápis lze vypnout
přes `training.tensorboard=false`.

- `stages/` sleduje obsazenost, dokončené pokusy, úspěchy, timeouty, důvody
  ukončení a průměrnou dobu pokusu. Úspěšnost fáze počítá z jejích dokončených
  pokusů. Při nulovém počtu pokusů se bod aktuální úspěšnosti vynechá.
- `episodes/` sleduje úspěšnost celé úlohy, délku a součet odměn za epizodu.
  Pro úspěšnost od začátku úlohy použij `episodes/from_stage_0/`. Curriculum
  může resetovat prostředí rovnou do pozdější fáze.
- `reward_terms/` ukazuje průměr každé používané složky před vážením.
  `active_mean` bere jen kroky ve fázích, kde je složka aktivní.
  `all_steps_mean` zahrnuje i nulové hodnoty z ostatních fází.
  `reward_contributions/` ukazuje vážený příspěvek pro každou politiku.
- `curriculum/` sleduje pro každou fázi obsazenost banky v RAM, počet nově
  zaznamenaných snapshotů a počet zapsaných či načtených z disku v tomto běhu.
- `performance/` ukazuje propustnost, časy a při tréninku na CUDA i paměť.
  `fps` je počet přechodů všech prostředí za skutečnou sekundu sběru a aktualizace.
- `policies/` a `actions/` ukazují odměny a optimalizační metriky politik,
  průměrné hodnoty a změny povelů a podíl povelů blízko limitu.

## Evaluace všech checkpointů

V `eval_ppo.yaml` nastav `evaluation.model_directory` na složku tréninku:

```bash
python main.py chairman/eval_ppo evaluation.model_directory=outputs/chairman/MUJ_BEH
```

Vyhodnotí se všechny číslované `.pt` soubory podle `checkpoint_pattern`, seřazené
podle kroku. Použije se policy konfigurace uložená v checkpointu. Každý vybraný
env představuje jednu epizodu, takže `episodes` je omezené počtem envů. Hotové
envy se do statistik znovu nezapočítávají. Evaluace vždy začíná od stage 0,
vypne curriculum i snapshot disk I/O a před každým modelem obnoví seed.

Epizody zbývající po `total_step_cap` se standardně započítají jako neúspěšné;
`count_timeouts_as_failures: false` je vyřadí. Běžný timeout stage je terminací
úlohy. Odměnu pro souhrnný graf určuje `reward_aggregation`: `sum`, `mean` nebo
jméno jedné politiky. Per-policy odměny jsou také v CSV. Sdílené termy se při
`sum` započítají ve všech politikách, kterým jsou přiřazené.

V podsložce modelu `evaluation_<čas>/` vznikne:

- `eval_ppo_summary.csv`: průměry, směrodatné odchylky, variance, úspěšnost,
  posunutí židle, počty kroků a konce epizod podle stages;
- `eval_ppo_episodes.csv`: jedna řádka pro každou hodnocenou epizodu;
- `eval_ppo_reward_plot.png`, `eval_ppo_success_plot.png`, `eval_ppo_length_plot.png`;
- `eval_ppo_chair_displacement_plot.png`, `eval_ppo_stage_stacked_bar.png`,
  `eval_ppo_end_stage_counts_plot.png`.

Grafy odpovídají dodané předloze. Posunutí židle je XY vzdálenost pohyblivého
`base_link` od začátku epizody do přesného koncového kroku před auto-resetem.
Osa X je celkový počet tréninkových přechodů. Pro starší checkpoint bez počítadla
se použije číslo v jeho názvu. Používají se nové MultiPPO `.pt` checkpointy;
Stable-Baselines `.zip` z předlohy mají odlišný formát.

## Evaluační video

V `eval_ppo_video.yaml` nastav složku modelu a konkrétní checkpoint:

```bash
python main.py chairman/eval_ppo_video evaluation.model_directory=outputs/chairman/MUJ_BEH video.checkpoint=checkpoint_000000102400.pt video.view=third_person
python main.py chairman/eval_ppo_video evaluation.model_directory=outputs/chairman/MUJ_BEH video.checkpoint=checkpoint_000000102400.pt video.view=robot
```

`video.checkpoint` je relativní ke složce modelu nebo absolutní. Video vždy běží
s jedním envem. `third_person` používá pevnou pózu kamery vybrané přes
`video.camera` z `environment.cameras`. `robot` sleduje `head_link` včetně jeho rotace; lokální
odsazení kamery a pohled určují `video.robot.position_offset` a `look_at_offset`.
Tento režim používá Genesis RGB renderer. `headless: true` video nevypíná.

Výstup standardně vznikne v `model_directory/videos/` s checkpointem a pohledem
v názvu. Cestu lze přepsat pomocí `video.output`. Délku, FPS a rozlišení nastavíš
v `video`; FPS je kladné celé číslo a může se lišit od frekvence řízení.
Při vyšším FPS se aktuální obraz podle potřeby opakuje, aby délka videa
odpovídala simulačnímu času. Výchozí `stop_on_done: true` skončí na první
terminaci/úspěchu a zaznamená koncový stav bez resetu. Při `false` zaznamenává
opakované epizody do časového limitu. Vyžaduje se `ffmpeg`.
Volba `video.table=true` otevře během evaluace samostatné okno kloubů
horní části těla. Zelená výplň ukazuje aktuální úhel a červená čárka cíl
předaný simulátoru. Okno vyžaduje Tkinter a grafickou relaci.

Staré náhodné demo zůstává dostupné jako `python main.py --headless --seconds 5`.
Přepínače dema (například `--num-envs`) nepoužívej pro config režimy; zde patří
nastavení do YAML nebo do `environment.num_envs=...` overrides.
