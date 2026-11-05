# Rozhraní systému

## Úloha

`task/<name>/` má čtyři programy. `__init__.py` pouze označuje Python balíček.

| Soubor | Rozhraní | Odpovědnost |
| --- | --- | --- |
| `setup.py` | `setup(cfg) -> scene_spec` | Výběr robota a objektů, sestavení popisu před vytvořením scény. |
| `reset.py` | `reset(env, env_ids)` | Skutečný počáteční stav a cíle úlohy pro vybrané světy. |
| `reward.py` | `compute(env) -> reward, terms`; `distance(env)` | Tensorové odměny a metrika aktivní stage. |
| `checker.py` | `check(env) -> success, failed`; `on_stage_completed(...)` | Kontrola úlohy a předání platného vstupu další stage do curriculum. |

`reward`, `success` a `failed` mají tvar `[num_envs]`. Tenzory zůstávají na zařízení
prostředí. Maska aktivní stage určuje metriku, toleranci i počet nutných úspěšných
kroků. Čítač úspěšných kroků se při změně stage či resetu vynuluje.

Aktuální `chairman` používá jednoduché metriky `base_xy`, `hand` a `chair_xy`.
Cíle se při počátečním resetu odvodí od polohy a orientace židle. Pro odtažení
zůstává cílové místo vztažené k počáteční poloze, aby neposouvalo cíl spolu s židlí.
Budoucí checker úchopu může místo vzdálenosti používat kontakt a stav prstů.

## Prostředí

`TaskEnv` vlastní stage, délku epizody, akce, cíle, úspěšné série a reset curriculum.
Backend vlastní fyzikální a řídicí stav. Politika nevolá reset úlohy přímo.

```python
env = TaskEnv(cfg)
observations, info = env.reset()       # všechny světy
observations, info = env.reset([1, 4]) # pouze vybrané světy
observations, reward, done, info = env.step(actions)
env.close()
```

Pozorování jsou slovník tensorů `[num_envs, observation_dim]`. Jednotlivé skupiny
určuje seznam polí v `env.observations`; jejich pořadí je součástí významu modelu.
`policy` používá PPO učitel; `student` stavový DAgger student. Vizuální student
dostává RGB přes `student_observations()` a bridge. RGB má pořadí HWC a hodnoty
v rozsahu `[0, 1]`.

`observation_space` popisuje rozměry skupin a `action_space` rozměr a meze akcí.
Jsou to lehké popisné slovníky, ne objekty Gymnasium. Výstup `step` odpovídá
vektorovému rozhraní se společnou maskou `done`; rozlišení důvodu je v `info`.

`env.action_mode=hierarchical` znamená 31 akcí horní části těla a 3 příkazy chůze.
`joint_positions` znamená 43 normalizovaných kloubových akcí; převod na cílové
úhly používá `env.joint_action_scale`, výchozí úhly a limity z URDF.

Po kroku se provede:

1. Aplikace omezených akcí a fyzikální podkroky podle `sim.decimation`.
2. Načtení stavu, výpočet odměn a checkerů aktivní stage.
3. Rozlišení selhání, úspěchu stage a časových limitů.
4. Při mezistage úspěchu změna stage bez fyzického resetu a zachycení vstupu.
5. Při konci epizody uložení terminálního pozorování a reset pouze skončených envů.

`info.terminated` označuje selhání nebo finální úspěch. `info.truncated` označuje
časový limit. `done` je jejich sjednocení. PPO používá
`info.terminal_observation` k bootstrapu hodnoty při časovém limitu a nepřenáší GAE
do nově resetované epizody. Selhání má přednost před úspěchem; úspěch stage na
jejím posledním povoleném kroku má přednost před stage timeoutem.

`info.stage_after` popisuje výsledek přechodu před automatickým resetem. Stage
obsažená ve vráceném pozorování už může být výsledkem nového curriculum resetu.

## Reset curriculum

`utils/reset_curiculum.py` obsahuje implementaci bank a losování. Pravopis názvu
souboru zachovává původně požadované `reset_curiculum`; konfigurační skupina má
název `reset_curriculum`.

```mermaid
flowchart LR
    Initial[task/reset.py] --> S0[stage 0]
    S0 -->|úspěch, bez resetu| S1[stage 1]
    S1 -->|úspěch, bez resetu| S2[stage 2]
    S0 -->|vstup do stage 1| B1[banka 1]
    S1 -->|vstup do stage 2| B2[banka 2]
    B1 -.->|reset po odemčení| S1
    B2 -.->|reset po odemčení| S2
```

Stage 0 je vždy dostupná. Další stage se odemykají postupně až po dosažení
minimálního počtu snapshotů ve všech předchozích bankách. Parametr
`latest_stage_probability` je pravděpodobnost výběru nejvyšší odemčené stage;
zbývající pravděpodobnost se rozdělí rovnoměrně mezi dřívější odemčené stages.

Každá banka je kruhová s pevnou kapacitou. Nepřepisuje jiné banky. Ukládá odpojené
kopie tensorů explicitně na CPU, nezávisle na globálním zařízení nastaveném Genesis.
Stage 0 žádnou banku nemá. Při resetu pozdější stage se `task/reset.py` nevolá.

Fyzikální snapshot ukládá qpos, rychlosti všech DOF a kořenové pózy robota a
objektů. Souřadnice volného kořene jsou očištěné od posunu paralelního světa,
aby šel snapshot obnovit v jiném envu. Dále ukládá cíle řízení, rekurentní stav
locomotion, akce a cíle úlohy. Nepersistuje interní cache kontaktů solveru;
jde o obnovu fyzikálního a řídicího stavu, nikoli o bitově totožný replay solveru.

## Backend a bridge

Backend nabízí `reset(ids)`, `state()`, `advance(actions)`, `capture(ids)`,
`restore(ids, snapshot)`, `asset_pose(name)` a `close()`. Genesis navíc poskytuje
linky robota pro GS a RGB kameru pro video. `tensor_backend` má pouze jednoduchou
syntetickou dynamiku pro ověření logiky, bez důkazu fyzikální správnosti politiky.

GS worker běží přes `rendering.python` odděleně od Genesis. Posílají se jména linků,
WXYZ kvaterniony a polohy v lokálních souřadnicích envu. Bridge čeká na dokončení
každého renderu a vrací dávku obrazů ve stejném pořadí jako světy. Vizuální DAgger
proto sbírá učitelovu akci i studentův obraz ze stejného fyzikálního stavu.

Přenos používá dočasné NPZ/NPY soubory a jednoduchý synchronní protokol. Tento
základ upřednostňuje přehlednost; pro velké dávky lze později vyměnit transport
za sdílenou paměť a renderer za skutečnou dávkovou rasterizaci bez změny tasků.

## Politiky

PPO obsahuje tanh omezenou Gaussovskou politiku, hodnotovou síť, clipped objective
a GAE. DAgger načte PPO učitele, kombinuje jeho akce se studentem podle `beta`,
agreguje navštívená pozorování a učí studentův výstup na učitelových akcích.
Vizuální student používá malou CNN; stavový student MLP. Dataset je omezený
kapacitou a vizuální záznamy jsou uloženy jako uint8 na CPU.

Checkpointy obsahují váhy, optimizer, iteraci, konfiguraci a případné banky
curriculum; DAgger navíc agregovaný dataset. Cílem obnovení je pokračovat v učení,
ne reprodukovat rozběhnutý rollout včetně stavu generátorů náhody. Formát v2 je
oddělený od checkpointů původního RSL-RL.
