# Chairman se skrl IPPO

V aktivním prostředí s Genesis nainstaluj závislosti:

```bash
python -m pip install -r requirements-skrl.txt
```

Integrace používá API `skrl==2.1.1`. `main_skrl.py` spouští trénink,
evaluaci i video. Všechny jeho YAML konfigurace jsou v této složce:

| Soubor | Obsah |
| --- | --- |
| `base.yaml` | Společná scéna, simulace, curriculum a cesta k výstupům |
| `policy.yaml` | Šest sítí, jejich pozorování, řízení a hyperparametry IPPO |
| `train.yaml` | Trénink, ukládání checkpointů a váhy rewardů |
| `big_train.yaml` | Společný trénink přes více GPU na jednom stroji |
| `eval.yaml` | Adresář checkpointů a nastavení evaluace |
| `video.yaml` | Výběr checkpointu, nastavení videa a živý panel kloubů |

Fyzické parametry robota určuje `configs/g1.py` a profil v `policy.control`. YAML `extends` se
počítá od `configs/`, ostatní relativní cesty od kořene projektu.
`video.yaml` dědí adresář checkpointů z `eval.yaml`.

## Spuštění

Dva paralelní světy a otevřený viewer:

```bash
python main_skrl.py chairman_skrl/train environment.num_envs=2 --no-headless
```

Trénink bez vieweru a kontrola výsledné konfigurace:

```bash
python main_skrl.py chairman_skrl/train environment.num_envs=256 --headless
python main_skrl.py chairman_skrl/train --print-config
```

## Trénink na více GPU

```bash
python main_skrl.py chairman_skrl/big_train
```

`big_train.yaml` dědí architekturu a váhy rewardů z `train.yaml`. Nastav v něm
`distributed.num_gpus` a celkový počet `environment.num_envs`. Výchozích
15 000 prostředí na dvou GPU se rozdělí na 7 500 na každé kartě. Stejná
nastavení lze přepsat na příkazové řádce.

Spusť jeden launcher na stroji s alespoň požadovaným počtem viditelných CUDA GPU.
Launcher spustí `torchrun` a SKRL synchronizuje gradienty všech šesti policies.
Každý worker vidí svoji přidělenou kartu jako `cuda:0`. Procesy v logu rozlišuje
globální `rank`.
Do jednoho adresáře se ukládají checkpointy a TensorBoard s globálními počítadly
kroků a FPS. Curriculum má samostatnou banku pro každý proces. Při zapnutých
diskových snapshotech používá každý proces podadresář `rank_*`.
Obnova RNG jednotlivých procesů používá distribuovaný checkpoint se stejným
počtem GPU. Při jiném počtu GPU se použijí seedy odvozené od `environment.seed`.
Velikost lokálního rolloutu musí být dělitelná počtem minibatchů každé policy.

Před sestavením scény proběhne kontrola NCCL broadcastu a all-reduce. Pokud má
uzel potíže s přímým přenosem mezi GPU, spusť krátký test s vypnutým P2P.

```bash
NCCL_DEBUG=INFO python main_skrl.py chairman_skrl/big_train \
    distributed.nccl_p2p=false environment.num_envs=32 training.iterations=1
```

`distributed.nccl_p2p: null` ponechá výchozí chování NCCL nebo nastavení
`NCCL_P2P_DISABLE` ze Slurm jobu. Explicitní `false` nebo `true` tuto proměnnou
pro workery přepíše.

## Debug: počáteční póza a chůze bez politiky

```bash
python main_skrl.py chairman_skrl/train debug=true environment.num_envs=2 --no-headless
```

`debug` je standardně `false`. Při `true` se místo inference používá jediná
funkce `ChairmanEnvSK.debug_actions(joint_positions=None, command=None)` v
`env/chairman_env_sk.py`. Vrací fyzické akce `[num_envs, 34]`: horní část těla
drží inicializační úhly z `RobotConfig`, nohy řídí model chůze podle commandu.
Výchozí command je `[0.3, 0.0, 0.0]`, tedy dopředu rychlostí 0.3 m/s.

V `base.yaml` lze nastavit jiné cíle:

```yaml
debug: true
debug_actions:
  command: [0.2, 0.0, 0.3]  # vx, vy [m/s], yaw_rate [rad/s], v soustavě robota
  joint_positions:
    waist_yaw_joint: 0.1    # rad; ostatní klouby zachovají inicializační úhly
```

Případně přes CLI:

```bash
python main_skrl.py chairman_skrl/train debug=true 'debug_actions.command=[0.2,0.0,0.3]' 'debug_actions.joint_positions={waist_yaw_joint: 0.1}' --no-headless
```

Povely i cíle musí respektovat limity. Přepis poloh je určen horní části těla;
polohy nohou dál vytváří `utils/walk.py`. Debug dál vyhodnocuje odměny,
checkery a resety, ale nepoužívá PPO aktualizace ani neukládá checkpointy.
Délku běhu určují `training.iterations * training.rollout_steps` řídicí kroky.
Do složky s příponou `_debug_<čas>` ukládá konfiguraci a odměny v `metrics.jsonl`.
S `debug=false` běží standardní policy větev.

Debug funguje i pro evaluaci a video bez checkpointu:

```bash
python main_skrl.py chairman_skrl/video debug=true video.seconds=5 video.stop_on_done=false
```

V tomto případě se MP4 standardně uloží do `outputs/chairman_skrl/videos/`.

## Nastavení tréninku

Každá iterace nasbírá `training.rollout_steps` řídicích kroků ve všech světech
a provede IPPO update. `policy.ippo.mini_batches` musí dělit
`num_envs * rollout_steps`. Globální hyperparametry jsou v `policy.ippo`;
jednotlivé politiky je mohou přepsat například přes
`policy.policies.walking.learning_rate`. `time_limit_bootstrap` musí zůstat
`true`, aby se při časovém limitu použila hodnota koncového stavu a oddělily epizody.

Nové běhy používají Kp/Kd z profilu `unitree_rl_lab` pro rotaci pasu (200/5),
ramena a lokty (40/1). Náklony pasu používají 300/3 pro stabilitu chůze.
`policy.control.action_rate_limits`
udává maximální rychlost změny cílového úhlu horních kloubů (4 rad/s) a
maximální zrychlení povelů `vx`, `vy` a `yaw_rate` (1,5 m/s², 1,5 m/s²
a 3 rad/s²). Povely po omezení vstupují do původního modelu chůze.
Pokračování tréninku, evaluace i video použijí řízení uložené v checkpointu.
Starší checkpointy používají původní parametry.

Váhy rewardů upravíš v `train.yaml` pod `policy.reward_weights`. Každá policy má
vlastní seznam aktivních rewardů a váha `0.0` daný reward vypne. Pro jednorázovou
změnu lze použít třeba `policy.reward_weights.left_arm.PolicyDeltaAction_left_arm=-0.05`.
Checkpoint si ukládá váhy pro evaluaci a pokračování tréninku.

Ve stage 3 používají `PullChairReward` a `Stage3ReverseVelocityReward` společný
profil brzdění zapnutý v `policy.reward_terms`. Brzdění začíná ve vzdálenosti
55 cm od cíle židle, na hranici splnění 40 cm je cílová rychlost přibližně
0,123 m/s a od 30 cm je nulová. Nejvyšší skóre tahu uvnitř této oblasti
vyžaduje zastavení židle i robota.

Výsledky vzniknou v `outputs/chairman_skrl/g1_skrl_ippo_<čas>/`: konfigurace,
`metrics.jsonl` s per-policy reward/loss, číslované `.pt` checkpointy a
[TensorBoard metriky](../README.md#tensorboard) v podsložce `tensorboard/`.
Číslo checkpointu je počet přechodů všech světů dohromady, tedy
`num_envs * rollout_steps * počet_updatů`. Jeden checkpoint obsahuje všech šest
actorů, šest criticů, jejich optimizéry, konfiguraci a počítadla.

Pokračování vyžaduje stejnou policy konfiguraci a délku rolloutu jako při uložení:

```bash
python main_skrl.py chairman_skrl/train training.checkpoint=outputs/chairman_skrl/MUJ_BEH/checkpoint_000000003200.pt
```

`training.iterations` udává počet dalších updatů. Vznikne nová složka výstupů;
fyzikální stav, paměť chůze a RAM curriculum se inicializují novým resetem.

## Evaluace a video

Nahraď `MUJ_BEH` a jméno checkpointu skutečnými cestami:

```bash
python main_skrl.py chairman_skrl/eval evaluation.model_directory=outputs/chairman_skrl/MUJ_BEH
python main_skrl.py chairman_skrl/video evaluation.model_directory=outputs/chairman_skrl/MUJ_BEH video.checkpoint=checkpoint_000000003200.pt video.view=third_person
python main_skrl.py chairman_skrl/video evaluation.model_directory=outputs/chairman_skrl/MUJ_BEH video.checkpoint=checkpoint_000000003200.pt video.view=robot
```

Evaluace načte architekturu, pozorování a reward konfiguraci z checkpointu,
vypne curriculum a uloží CSV i šest grafů do `evaluation_<čas>/`. Používá
sdílený formát `eval_ppo_*.csv/png`; `evaluation.episodes` je omezené počtem envů.
Video používá Genesis RGB renderer a vyžaduje `ffmpeg`; výchozí umístění je
`MUJ_BEH/videos/`. `headless` nebrání záznamu. `video.stop_on_done=true` ukončí
video na prvním konci epizody; `false` zaznamenává opakované epizody.
Volba `video.table=true` otevře během evaluace samostatné okno se všemi
31 horními klouby. Zelená výplň zobrazuje aktuální úhel v rozsahu kloubu
a červená čárka cíl předaný simulátoru. Okno vyžaduje Tkinter a grafickou
relaci. Můžeš ho zavřít během běhu a záznam MP4 bude pokračovat.

`video.diagnostic_graphs=true` uloží do `MUJ_BEH/diagnostic/<název záznamu>/`
jedno PNG za každou stage dosaženou v první epizodě. Grafy ukazují hodnoty
aktivních reward funkcí před vážením a u každé policy uvádějí použitou váhu.
V záhlaví je důvod konce epizody nebo dosažení časového limitu videa.
Soubor `policy_totals.png` ukazuje vážený součet rewardů v každém kroku pro
každou policy na jedné časové ose napříč všemi dosaženými stage.

`video.render_GS=true` otevře živé okno GS-Playground během záznamu. Výchozí
kamera `video.gs.camera=evaluation` je pevný pohled z třetí osoby. Pro pohled
z hlavy použij `video.gs.camera=student`. Okno v titulku uvádí krok fyziky a
simulační čas. Po zavření okna pokračuje záznam Genesis.
V režimu `video.view=third_person` používají při společné kameře `evaluation`
oba renderery stejný pohled zevnitř naskenované místnosti podle
`video.gs.camera_overrides.evaluation`.

```bash
python main_skrl.py chairman_skrl/video video.render_GS=true
```

Náhled potřebuje grafickou relaci s Tkinterem a prostředí GS-Playground s CUDA.
Cesty se nastavují přes `video.gs.gs_root`, `video.gs.python` a
`video.gs.cuda_home`. První vykreslení může kompilovat rozšíření `gsplat`.
Pro čtení snímků v kódu použij `PoseBridge.from_scenario(scenario, gs_settings)`
a `bridge.render_camera(scene_state, camera_config)`, které vrací RGB `uint8`
tvaru `[H, W, 3]`. Jeden snapshot je zdrojem póz robota, židle i kamery.

## Propojení

`env/chairman_env_sk.py:ChairmanEnvSK` adaptuje společné prostředí pro šest agentů:
`right_arm`, `right_fingers`, `left_arm`, `left_fingers`, `waist`, `walking`.
Každý má vlastní actor, critic, paměť a odměnu `[num_envs, 1]`.
Výběr vstupů je samostatný; critic může použít `critic_observations`.

`reset()` vrací `(observations, infos)` a nulové odměny jsou v
`infos['reset_rewards']`. `step()` vrací
`(observations, rewards, terminated, truncated, infos)` jako Torch tensory
na zařízení simulace. Šest akcí se složí do jedné fyzikální akce, takže se
prostředí posune jen jednou. Rewardy stále počítá společný `ChairmanEnv`.
Koncová pozorování před auto-resetem se použijí pro bootstrap criticů.

`policy/skrl/models.py` obsahuje sítě odpovídající rozhraní knihovny.
`policy/skrl/ippo.py` řídí její veřejný lifecycle, checkpointy a metriky;
PPO loss, GAE, paměti i optimizéry zajišťuje přímo `skrl.IPPO`.
Gaussian akce se pomocí `tanh` převedou na fyzické limity. Do skrl paměti se
ukládají původní Gaussian akce, takže pravděpodobnosti při učení odpovídají vzorkování.
Chůze zachovává existující model `motion.pt` přes `utils/walk.py`.

Checkpointy této větve mají vlastní označení `chairman_skrl_ippo`; pro inferenci
a pokračování používej `main_skrl.py`. Původní `main.py` používá jiný formát.

## Ověření

```bash
python -m pytest -q tests/test_skrl.py
python -m pytest -q tests/test_skrl.py --run-genesis
```

První příkaz testuje skutečné skrl aktualizace všech šesti sítí se syntetickou
fyzikou, obnovu optimizérů, timeout bootstrap, CLI a všechny režimy runneru.
Druhý přidává krátký CUDA běh v Genesis, evaluaci a oba pohledy videa.
