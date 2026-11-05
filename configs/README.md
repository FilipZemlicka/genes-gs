# Trénink a evaluace podle konfigurace

```text
configs/
└── chairman/
    ├── train_ppo.yaml          # skutečný trénink šesti PPO sítí
    ├── eval_ppo.yaml           # všechny checkpointy → CSV + šest grafů
    ├── eval_ppo_video.yaml     # jeden checkpoint → video, vždy jeden env
    ├── base.yaml               # společná scéna, curriculum a výchozí nastavení
    └── policies/ppo.yaml       # architektury sítí, vstupy a PPO hyperparametry
```

Další úloha má vlastní složku `configs/<task>/`. Reward funkce, výchozí váhy a
stages patří do `task/chairman/rewards.py`; `policies/ppo.yaml` je může přepsat.
Tyto soubory se samostatně načítají do checkpointu, aby evaluace používala
stejnou architekturu, výběr pozorování a konfiguraci rewardů jako trénink.
Samotné Python reward funkce se do checkpointu nekopírují: evaluace používá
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
s jedním envem. `third_person` používá pevnou pozici a cíl kamery nastavené v
`video.third_person`. `robot` sleduje `head_link` včetně jeho rotace; lokální
odsazení kamery a pohled určují `video.robot.position_offset` a `look_at_offset`.
Tento režim používá Genesis RGB renderer. `headless: true` video nevypíná.

Výstup standardně vznikne v `model_directory/videos/` s checkpointem a pohledem
v názvu. Cestu lze přepsat pomocí `video.output`. Délku, FPS a rozlišení nastavíš
v `video`; FPS je kladné celé číslo a může se lišit od frekvence řízení.
Při vyšším FPS se aktuální obraz podle potřeby opakuje, aby délka videa
odpovídala simulačnímu času. Výchozí `stop_on_done: true` skončí na první
terminaci/úspěchu a zaznamená koncový stav bez resetu. Při `false` zaznamenává
opakované epizody do časového limitu. Vyžaduje se `ffmpeg`.

Staré náhodné demo zůstává dostupné jako `python main.py --headless --seconds 5`.
Přepínače dema (například `--num-envs`) nepoužívej pro config režimy; zde patří
nastavení do YAML nebo do `environment.num_envs=...` overrides.
