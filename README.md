# genes-gs v2

Aktuální základ se staví kolem `Scenario`, `SceneState` a `genesis/genesis.py`.
`main.py` nyní vytváří G1 se židlí a předává náhodné akce do
`env/chairman_env.py`. Prostředí vrací tensor pozorování; chůzi zajišťuje
`utils/walk.py` přes existující `motion.pt`. Rewardy jsou převedené z původního Chairman systému. Checkery stages, časové limity a reset curriculum
jsou zapojené; šest fyzických checkerů už odpovídá původní úloze Chairman.

```bash
python main.py --no-headless
python main.py --headless --num-envs 4 --seconds 5
python main.py --headless --video outputs/chairman_env_demo.mp4
```

Popis akcí, pozorování a resetů: [env/README.md](env/README.md).
Popis fyzikálního rozhraní: [genesis/README.md](genesis/README.md).

Typované konfigurace scény jsou rozdělené podle účelu v `core/`:

- `scenario.py` — složení scény a společné nastavení simulace a úlohy (`Scenario`).
- `assets.py` — fyzické assety (`AssetConfig`).
- `robot.py` — robot, klouby a parametry řízení (`RobotConfig`).
- `room.py` — místnost a metadata pro GS renderer (`RoomConfig`).
- `camera.py` — umístění a parametry kamer (`CameraConfig`).
- `pose.py` — sdílená pozice a orientace (`Pose`).

Všechny tyto třídy lze nadále importovat přímo z `core`.

Konkrétní hodnoty G1 jsou na jednom místě v [configs/robots/g1.py](configs/robots/g1.py).
`make_g1_config()` vytvoří nezávislou instanci `RobotConfig`; používá ji
hlavní běh i joint demo. Zde se upravují gainy, momenty, polohové limity,
výchozí klouby, URDF a Gaussian modely.

`data/robot/g1` obsahuje pouze URDF/meshe, Gaussian soubory a model `motion.pt`.
Chůze je v `utils/walk.py`, mapování splatů v `utils/gaussians.py` a čtení
kloubových limitů z URDF v `utils/urdf.py`.

Aktuální šestice PPO politik má společné parametry v
[configs/chairman/policies/ppo.yaml](configs/chairman/policies/ppo.yaml).
Režim běhu vybírá samostatná konfigurace:

```bash
python main.py chairman/train_ppo
python main.py chairman/eval_ppo evaluation.model_directory=outputs/chairman/MUJ_BEH
python main.py chairman/eval_ppo_video evaluation.model_directory=outputs/chairman/MUJ_BEH video.checkpoint=checkpoint_000000102400.pt video.view=robot
```

Trénink nyní provádí skutečné PPO aktualizace a ukládá checkpointy. Evaluace
vytváří CSV a šest grafů; video běží vždy s jedním envem a volbou pohledu.
Rewardy používají původní výpočty a nezávislé váhy pro šest politik. Checkery už implementují šest stages
původní úlohy včetně fyzických selhání, držení podmínek a ochranných intervalů.
Veškeré nastavení a výstupy popisuje [configs/README.md](configs/README.md).

Původní model ze šesti SB3 ZIP souborů lze evaluovat přímo, bez instalace SB3
do prostředí Genesis. Konfigurace už obsahují cestu k dodanému běhu:

```bash
python main.py chairman/eval_ppo_video_legacy
python main.py chairman/eval_ppo_video_legacy --no-headless
python main.py chairman/eval_ppo_video_legacy video.view=robot video.output=outputs/chairman/legacy_robot.mp4
python main.py chairman/eval_ppo_legacy
# Pouze poslední checkpoint, rychlejší zkouška:
python main.py chairman/eval_ppo_legacy evaluation.checkpoint_pattern=model_final.zip
```

Konkrétní checkpoint se vybírá například `video.checkpoint=model_50000000.zip`;
stejný název musí existovat ve všech šesti podsložkách modelu. Výchozí video
je `outputs/chairman/legacy_model_final_third_person.mp4`. Evaluace ukládá grafy
a CSV do nové podsložky `outputs/chairman/legacy_evaluation/`.

Původní model běží na **20 Hz**: v `eval_ppo_legacy.yaml` je
`environment.dt: 0.01` a `environment.decimation: 5`. Každá akce i inference
chůze tedy platí 0.05 s a cíle se drží přes pět fyzikálních kroků. Fáze
chůze používá stejnou periodu jako původní wrapper. Nový trénink má výchozí
50 Hz (`dt: 0.005`, `decimation: 4`). FPS videa se plánuje podle simulačního
času, takže například 25 FPS při řízení na 20 Hz nezrychlí přehrávání.

`env/legacy_chairman_env.py` sestavuje původní plný vektor 328 hodnot a vybírá
vstupy podle `separate_policy_manifest.json`: pas 279, obě paže po 99,
prsty po 80 a směr chůze 84. Historie obsahuje dvě poslední lokální oříznuté
akce, nejnovější první; při resetu se pro daný env vynuluje. Stage má sedm
one-hot položek včetně koncové, přestože fyzických stages je šest.
Pořadí kloubů v pozorování odpovídá nativnímu pořadí Genesis, akce se mapují
podle jmen. Historické solverové rychlosti se v adaptéru čtou a cachují zvlášť.

`policy/ppo/legacy_sb3.py` vytvoří původní actor i critic podle manifestu,
načte jejich váhy a zachová Tanh mezi vrstvami a absolutní akce oříznuté na
fyzické limity. Nevynuluje natrénované finger actors. Přehled významu skupin,
pořadí linků a limitů je v `configs/chairman/policies/legacy_sb3.yaml`.
Pro první zkoušku jsou vybrané původní URDF soubory, protože nový G1 má jiné
offsety koncových bodů rukou. Jejich cesty lze změnit v legacy konfiguraci.

Tento import slouží k evaluaci; pokračování tréninku používá nativní MultiPPO
checkpoint. Shoda pozorování a sítí sama nezaručuje stejné úspěšnosti:
simulace stále používá současný reset scény, řízení a fyzikální parametry.

## Předchozí pipeline

Následující dokumentace popisuje dříve vytvořenou PPO/DAgger pipeline, která je
zachovaná ve `scripts/train_pipeline.py`. Její původní `env/task_env.py` už není
součástí workspace; její běhové příklady níže jsou historické. Vypsání konfigurace
přes `--print-config` funguje bez tohoto prostředí. Pro aktuální šestici sítí
použij `MultiPPO` s `ChairmanEnv`.

První funkční verze systému s úlohami oddělenými od prostředí, politik a backendů.
Hlavní úloha `chairman` má naučit G1 dojít k židli a odtáhnout ji. Aktuální odměny
a checkery jsou jednoduchý výchozí návrh pro další ladění.

## Struktura

```text
genes-gs_v2/
├── main.py                       # aktuální ukázka přes ChairmanEnv
├── configs/
│   └── chairman/
│       ├── train_ppo.yaml          # trénink
│       ├── eval_ppo.yaml           # všechny checkpointy, grafy a CSV
│       ├── eval_ppo_video.yaml     # jeden checkpoint, jedno-env video
│       ├── base.yaml              # společná scéna a parametry režimů
│       └── policies/ppo.yaml      # šest sítí a jejich vstupy/hyperparametry
├── task/
│   ├── chairman/
│   │   ├── setup.py              # sestavení popisu scény
│   │   ├── reset.py              # počáteční rozdělení scény pro stage 0
│   │   ├── reward.py             # vektorizované odměny
│   │   └── checker.py            # úspěch, selhání, předání snapshotu curriculum
│   └── reach/                    # stejná rozhraní; zatím sdílí funkce s chairman
├── env/
│   ├── task_env.py               # observation/action space, step, reset, stages
│   └── tensor_backend.py         # syntetická dynamika pro rychlé testy
├── policy/
│   ├── ppo/ppo.py                # PPO, GAE, checkpointy
│   ├── dagger/dagger.py          # DAgger, agregovaný dataset, student
│   └── grpo/README.md            # rezervováno, implementace zatím není
├── data/
│   ├── assets/
│   │   ├── manager.py            # společné načítání a reset assetů
│   │   ├── chair/
│   │   │   ├── chair.py          # popis a přidání židle
│   │   │   ├── urdf/             # URDF a všechny odkazované meshe
│   │   │   └── gaussians/        # geometrická GS aproximace židle
│   │   └── table/table.py        # zatím procedurální box; standardně vypnutý
│   ├── robot/g1/
│   │   ├── urdf/
│   │   ├── gaussians/
│   │   └── policies/motion.pt
│   └── rooms/room/
│       ├── room.py               # popis vizuálního prostředí
│       └── gaussians/
├── genesis/backend.py            # skutečná paralelní fyzika Genesis
├── gs-playground/
│   ├── worker.py                 # GS renderer v samostatném procesu
│   └── gaussian_transform.py
├── bridge/pose_bridge.py         # synchronní přenos póz a RGB pro studenty
├── utils/
│   ├── config.py                 # skládání YAML a kontrola přepínačů
│   ├── reset_curiculum.py        # omezené banky snapshotů a volba reset stage
│   ├── modules.py                # načtení integrací z backendových složek
│   ├── mesh_to_gaussians.py
│   └── video.py
├── scripts/build_chair_gaussians.py
├── tests/                        # rychlé testy i volitelné fyzikální/GS testy
├── docs/architecture.md          # podrobnosti rozhraní a resetů
├── requirements.txt
├── pytest.ini
├── .gitignore
└── outputs/                      # vzniká při spuštění, nepatří do Gitu
    └── <task>_<policy>_<mode>_<UTC timestamp>/
        ├── config.yaml
        ├── metrics.jsonl         # při trénování
        ├── checkpoint_*.pt
        ├── evaluation.json       # při vyhodnocení
        └── genesis.mp4           # v režimu eval_video
```

Používáme jednotně `task/`, `data/robot/`, `data/rooms/` a malá písmena v názvech.
`genesis/` záměrně nemá `__init__.py`, aby nepřekrýval nainstalovaný balíček
Genesis. Obě backendové integrace mají vlastní načítání; `gs-playground/` tedy
může zachovat požadovaný název s pomlčkou. Kopie externích repozitářů zde nejsou.

## Jak spolu části souvisejí

```mermaid
flowchart TD
    YAML[configs: YAML parametry] --> Main[scripts/train_pipeline.py]
    Main --> Env[env: TaskEnv]
    Main --> Policy[policy: PPO nebo DAgger]
    Policy -->|akce| Env
    Env -->|pozorování, odměna, done| Policy
    Env --> Setup[task: setup.py]
    Setup --> Data[data: assets / robot / rooms]
    Env --> Reward[task: reward.py]
    Env --> Checker[task: checker.py]
    Checker -->|úspěšný přechod| Curriculum[utils/reset_curiculum.py]
    Env -->|reset stage 0| Reset[task: reset.py]
    Env -->|reset vyšší stage| Curriculum
    Env --> Genesis[genesis: fyzika]
    Genesis -->|pózy robotů a assetů| Bridge[bridge]
    Bridge --> GS[gs-playground: renderer]
    GS -->|RGB odpovídající dodaným pózám| Student[DAgger student]
    Policy --> Outputs[outputs: logy a checkpointy]
```

## Spuštění

Použij Python prostředí s PyTorch, NumPy a PyYAML. Zde je k dispozici existující
conda prostředí `genesis`, které má také Genesis a pytest. Příkazy níže se
spouštějí ze složky `genes-gs_v2`; načítání dat a konfigurací funguje i při
spuštění `main.py` absolutní cestou z jiné pracovní složky.

```bash
conda activate genesis
cd /home/roboversepc/code/genes-gs/genes-gs_v2

# Pouze vypsat výslednou konfiguraci, bez spuštění simulace.
python scripts/train_pipeline.py chairman/legacy/train --print-config

# První rychlé ověření kompletního PPO běhu na syntetickém CPU backendu.
python scripts/train_pipeline.py chairman/legacy/train_smoke

# Skutečný Genesis s G1 a židlí, standardně GPU a 64 envů.
python scripts/train_pipeline.py chairman/legacy/train

# Krátký fyzikální běh na GPU.
python scripts/train_pipeline.py chairman/legacy/train env.num_envs=2 policy.iterations=2 policy.rollout_steps=8

# Přímé řízení všech 43 kloubů místo hierarchických 34 akcí.
python scripts/train_pipeline.py chairman/legacy/train env.action_mode=joint_positions

# Fyzika může běžet i na CPU; bude pomalejší.
python scripts/train_pipeline.py chairman/legacy/train env.device=cpu env.num_envs=2
```

Přepínače používají existující YAML klíče, například `env.num_envs=16` nebo
`reset_curriculum.enabled=false`. Překlep v názvu klíče se odmítne. YAML soubory
mohou pomocí `extends` skládat další soubory relativně ke `configs/`; slovníky
se sloučí, seznamy se nahrazují celé. Parametry běhu jsou v `configs/chairman/legacy/base.yaml`
a v příslušné sestavě. Robotí specifikace a funkce assetů zůstávají u jejich dat.

```bash
# Vyhodnocení checkpointu; cestu nahraď skutečným souborem z outputs/.
python scripts/train_pipeline.py chairman/legacy/eval checkpoint=/cesta/checkpoint_000050.pt

# Video z Genesis, vyžaduje ffmpeg na PATH.
python scripts/train_pipeline.py chairman/legacy/eval_video checkpoint=/cesta/checkpoint_000050.pt eval_steps=500

# Pokračování trénování včetně optimizeru a bank reset curriculum.
python scripts/train_pipeline.py chairman/legacy/train checkpoint=/cesta/checkpoint_000050.pt policy.iterations=100

# Vizuální student: učitel poskytuje akce, student vidí RGB z GS.
python scripts/train_pipeline.py chairman/legacy/train_dagger policy.dagger.teacher_checkpoint=/cesta/checkpoint_000050.pt

# DAgger bez rendereru, student používá své stavové pozorování.
python scripts/train_pipeline.py chairman/legacy/train policy.name=dagger policy.dagger.teacher_checkpoint=/cesta/checkpoint_000050.pt
```

Checkpointy v2 obsahují také konfiguraci, která určuje architekturu a význam
pozorování. Checkpointy původního RSL-RL se touto implementací přímo nenačítají.
Při vyhodnocení či pokračování zachovej odpovídající konfiguraci modelu; například
model ze `chairman_smoke` používá menší síť a syntetický backend.

GS worker používá vlastní Python nastavený v `rendering.python`; externí projekt
určuje `rendering.gs_root`. V tomto workspace obě cesty ukazují na existující
`gs_playground`. GS renderer vyžaduje dostupnou CUDA. Každý krok student dostane
synchronně vykreslené aktuální pózy. První verze renderuje paralelní světy postupně
v rámci jednoho workeru; zatím nepoužívá rychlejší společnou rasterizaci celé dávky.
Pro kompilaci GS rozšíření určuje `rendering.cuda_home` odpovídající CUDA toolkit
(zde 12.8), `compile_jobs` počet souběžných kompilací a `timeout_seconds` dobu
čekání na worker. První spuštění může několik minut kompilovat CUDA rozšíření;
další běhy používají cache. Na jiném stroji uprav cesty v této skupině YAML.

## Chairman a reset curriculum

Výchozí stages jsou `approach_chair`, `reach_handle`, `pull_chair`. První kontroluje
vzdálenost základny robota od přístupového bodu, druhá vzdálenost pravé ruky od
cíle a třetí posun skutečného dílu židle k požadovanému místu. Každá má samostatný
limit kroků, toleranci a počet po sobě jdoucích úspěšných kontrol v YAML.

Splnění mezistage pokračuje ve stejné fyzické scéně. Nevytváří konec epizody ani
teleport. Checker předá vstupní snapshot následující stage do curriculum. Vyšší
stage se odemkne až po nasbírání `reset_curriculum.min_snapshots` platných vstupů.
Při resetu stage 0 se volá `task/chairman/reset.py`; při resetu odemčené vyšší stage
se obnoví snapshot. S vypnutým curriculum se vždy resetuje do stage 0.

Snapshot obsahuje robotí i objektové polohy a rychlosti, řídicí cíle, předchozí
akci, cíle úlohy i rekurentní paměť pohybové politiky. Snapshoty jsou přenositelné
mezi paralelními envy. Banky jsou omezené kapacitou a ukládají se na CPU i do
checkpointu. Checkpoint obnovuje trénování a banky; právě rozběhnuté rollouty
neukládá a po načtení začne novým resetem.

## Assety a současná omezení

URDF, robotí GS data, místnost a pohybová politika byly zkopírovány do v2; jejich
načítání už nepotřebuje původní `src/` ani `assets/`. Externí Genesis a GS-Playground
zůstávají samostatnými závislostmi.

Židle používá původní URDF s ukotveným kořenem a posuvnými/otočným kloubem;
`fixed: true` kotví kořen, pohyblivý díl `base_link` se může posouvat. Proto se při
kontrole odtažení i GS vykreslování sleduje `base_link`. Nastavení židle včetně
cesty ke splatu a jeho lokální kalibrace je v `configs/assets/chair/chair.py`.
Skript níže vyžaduje trimesh a scipy a vytvoří samostatný soubor
`chair_proxy.ply`, povrchovou aproximaci URDF meshe v soustavě `base_link`.

```bash
python scripts/build_chair_gaussians.py --count 4000
```

Místnost slouží jako vizuální pozadí; sama nepřidává kolize. Stůl je zatím fyzikální
box a pro vizuálního studenta by potřeboval vlastní GS soubor. Pokud aktivnímu
objektu chybí GS reprezentace, renderer běh odmítne místo jeho vynechání z obrazu.

Aktuální model **není naučený odtahovat židli**. Rewardy a checkery jsou základ pro
experimentování; `reach_handle` zatím používá blízkost ruky bez ověření úchopu.
Robot musí židli rozpohybovat skutečným fyzikálním kontaktem, automatické přichycení
ruky není implementované. PPO používá jednu politiku podmíněnou stage. GRPO a
samostatní učitelé pro každou stage zatím nejsou implementované.

## Testy

```bash
# Rychlé testy: paralelní resety, stages, snapshoty, PPO a DAgger.
python -m pytest tests -q

# Skutečná CUDA fyzika, přenos snapshotu mezi envy, volitelně také GS renderer.
python -m pytest tests/test_genesis_integration.py --run-genesis --run-gs -q -s
```

Fyzikální test používá zjednodušené dosažitelné cíle pro ověření propojení systému;
neprokazuje naučení celé úlohy. Více o kontraktech v [docs/architecture.md](docs/architecture.md).
Výsledky skutečně provedených kontrol jsou v [docs/verification.md](docs/verification.md).
