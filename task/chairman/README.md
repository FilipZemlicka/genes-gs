# Task chairman: checkery a reset

Funkce používají společný `SceneState`. `ChairmanEnv.step()` je volá přes
`utils/checker.py`; automatické resety zajišťuje `utils/reset_curiculum.py`.
Reward třídy pro šest PPO politik jsou v `rewards.py`; vzorce jsou převedené
z původního systému a jsou zapojené do tréninku.

## Checkery

Checkery jsou převedené z dodané MetaSim implementace. Každý vrací dva bool
vektory `[num_envs]` v pořadí **`(success, term)`**. `term` je pouze neúspěšná
terminace; úspěšné dokončení mezistage provede přechod bez resetu fyziky.
Při souběhu má terminace přednost. Původní `(terminated, success)` se tedy
nepřebírá doslovně, protože jeho `terminated` zahrnovalo také úspěch.

| Stage | Podmínka úspěchu | Držení podmínky při 50 Hz |
| --- | --- | --- |
| 0 | Pelvis u bodu za opěradlem, čelem k židli, XY rychlost < 0.2 m/s | 10 kroků |
| 1 | Oba end-effektory < 5 cm od targetů, orientace a rychlost rukou v toleranci | 3 kroky |
| 2 | Obě ruce a všech 14 prstových kloubů v cílové poloze | 4 kroky |
| 3 | Zachovaná cílová poloha rukou/prstů, židle odtažená, robot i židle stojí | 10 kroků |
| 4 | Ruce zůstávají u targetů, prsty otevřené, robot a židle stabilní | 0.10 s |
| 5 | Osm kloubů ramen/loktů blízko nuly, prsty otevřené, stabilní robot a židle | 0.10 s |

Společná terminace sleduje pád: průměr výšek `left_shoulder_roll_link` a
`right_shoulder_roll_link` pod 0.4 m. Časový limit určuje
`Scenario.stage_time_limits`; Chairman zachovává původní striktní **`čas > limit`**.
Výchozí task konfigurace je `(16, 8, 6, 16, 4, 4)` sekund. Stage 2 ve zdroji
používala 300 kroků při 50 Hz, tedy 6 s; komentář uvádějící 8 s nebyl použit.

Ve stages 0–2 nesmí židle opustit okolí původního referenčního bodu o více než
0.4 m. Ve stages 2–4 vede opuštění 20cm recovery obálky rukou k terminaci až po
0.15 s, tedy 8 po sobě jdoucích krocích při 50 Hz. Ve stages 4–5 je pohyb nad
0.2 m/s tolerován po dobu 0.20 s; vyjetí židle z cílové oblasti ukončí epizodu
okamžitě. Chyba orientace nebo prstů sama o sobě není driftovou terminací.

### Referenční geometrie

Používají se stejné linky jako v původním systému: `pelvis`, `endeffector`,
`left_endeffector` a pohyblivé `chair/base_link`, `target_hand_right`,
`target_hand_left`. Všechny jsou v aktuálních URDF dostupné; prsty se vybírají
podle názvů kloubů, takže nezáleží na jejich pořadí v tensoru.

Stejně jako původní kód jsou referenční body židle pevné v lokální soustavě envu:
počáteční `(0.75, 0, 0.1)`, odtažená `(-0.25, 0, 0.1)`; minimální tah je
`0.75 - chair_x >= 1.0 m`. Nejde o automaticky odvozenou vzdálenost od
randomizovaného počátečního stavu. Při budoucí změně zadání uprav tyto konstanty
spolu s resetem/rewardy. Kontrola pohybu židle nevyžaduje její původní orientaci,
protože původní checker sice dot product spočítal, ale nepoužil ho jako fail.

Příchodový bod je 0.65 m na lokální +Y straně židle, tolerance 0.15 m; tato
hodnota pochází z původního `chair_navigation.py`. Používá se výkonná hodnota,
nikoli starší komentář o 0.77 m. Rychlost pelvisu se posuzuje v XY rovině;
u židle a rukou se používá celá 3D lineární rychlost.

### Paměť a samostatné volání

`ChairmanEnv.step()` checkery vyhodnocuje automaticky přes `utils/checker.py`.
Počítadla držení, debounce a tensorové cache jsou v obecném
`utils/checker_state.py:CheckerContext`, odděleně od read-only `SceneState`.
Reset přes curriculum vyčistí jen vybrané envy, včetně obnovy snapshotu do stejné
stage. Změna stage také vynuluje stará počítadla. Opakované čtení stejného
snapshotu nezapočítá další krok. Python cykly nejsou vedené přes jednotlivé envy.

```python
from task.chairman.checker import check_stage0, create_checker_context

context = create_checker_context(scenario, sim.device, control_dt=0.02)
# Uchovávej context napříč kroky; po každém řídicím kroku:
state = sim.get_state()
success, term = check_stage0(state, scenario, context=context)
# Při vlastním resetování mimo ChairmanEnv/curriculum:
context.reset(env_ids)
```

Volání bez `context` vytvoří dočasnou paměť: fyzický fail se vyhodnotí okamžitě,
ale požadované držení přes více kroků se nezachová. Bez `scenario` se použijí
výchozí task časové limity. Pro běžný trénink není potřeba context obsluhovat.
`env.last_step_info["failure_masks"]` obsahuje důvody aktuální terminace, například
`fall`, `stage_timeout`, `chair_displacement`, `stage2_drift_failure` nebo
`stage4_motion_failure`; důvody se zachovají i po automatickém resetu.
`terminated`/`truncated` v info odlišují skutečný konec úlohy od čistého timeoutu
pro PPO bootstrap. Pokud nastane fyzický fail současně s timeoutem, má fyzický
fail přednost. Pole `term` nadále označuje všechny neúspěšné konce, včetně timeoutu.

Původní pomocné kontaktní testy nejsou součástí podmínky stages 2/3: dodané
checkery definují úchop polohou a orientací end-effektorů a cílovými úhly prstů.
Starý diskový snapshot/reset kód se nekopíruje; dál ho zajišťuje nové curriculum.

## Počáteční stav stage 0

```python
from task.chairman.reset import init_stage0

# Zachytit jednou po vytvoření požadovaného počátečního nastavení scény.
initial_state = sim.get_state()
targets = init_stage0(initial_state)

# Opakovaná příprava do stejných předalokovaných tensorů:
targets = init_stage0(initial_state, out=targets)
```

Výstup je `SceneState` kompatibilní s `Genesis.reset(scene)`. Pozice robota
a židle v XY se losují nezávisle pro každý env podle konstant `STAGE0_*_RANGE`
v `reset.py`, výška kořene robota je 0,8 m a židle 0 m. Natočení židle se losuje jako yaw
v radiánech podle `STAGE0_CHAIR_ROT_RANGE` a převádí se na jednotkový kvaternion
WXYZ: `(cos(yaw/2), 0, 0, sin(yaw/2))`. Používá se Torch RNG, takže losování
respektuje nastavený seed a probíhá přímo na zařízení vstupních tensorů.
Ostatní pózy a kloubové polohy se přebírají ze vzoru, rychlosti a časové čítače
se vynulují. `Tensor.uniform_()` zapisuje přímo do předalokovaných bufferů.

Funkce nemá Python cyklus přes envy, čtení simulátoru, render ani přenosy na CPU.
Cyklus přes několik typů objektů nezávisí na počtu paralelních světů. Při použití
`out` se znovu nealokují resetové tensory. Počet envů, tvary, dtype a zařízení
musí odpovídat původnímu vzoru; po změně struktury připrav nový výstup.

Kvůli rychlosti jsou `links` a `env_origins` sdílené se vzorem a určené pouze
ke čtení. Linkové polohy se při přípravě nepřepočítávají. Checkery proto později
vyhodnocuj nad čerstvým stavem ze simulace po aplikaci resetu. Kořenové polohy,
orientace, kloubové stavy a pózy kamer mají vlastní zapisovatelné buffery;
kamerové RGB se nekopíruje.

Příprava podporuje celý batch včetně 10 000 envů. Aktivní curriculum si výstupní
buffery uchovává a používá tuto funkci při resetu do stage 0. Při resetu do vyšší
stage obnovuje snapshot včetně rychlostí a paměti chůze.
Měření samotné přípravy tensorů není měřením výkonu fyziky ani celého resetu
Genesis. Starší `check(env)`, `on_stage_completed(...)` a `reset(env, env_ids)`
zůstávají kvůli kompatibilitě původní pipeline oddělené od těchto nových funkcí.

Orientační měření na RTX 3060 pro 10 000 envů (43 kloubů robota, židle, místnost,
kamera; 500 opakování po zahřátí, synchronizace před/po měření): příprava s `out`
průměrně 0,157 ms, příprava s alokací 0,237 ms.
Časy zahrnují Python volání i dokončení tensorových operací na GPU.

## Rewardy pro jednotlivé politiky

`rewards.py` obsahuje všech **64 konkrétních rewardů** z dodané přílohy jako
třídy a šest lokálních `PolicyDeltaAction` tříd. Každá má vlastní `__init__`
a `__call__`. Jména termů odpovídají
původním třídám, aby se snadno porovnávaly konfigurace. Převzaté jsou i starší
volitelné varianty; není nutné je všechny zapnout.

Výchozí váhy odpovídají původnímu `chairman_separate/train_ppo.yaml`, přičemž
politika `direction` se v nové architektuře jmenuje `walking`:

| Politika | Hlavní výchozí rewardy |
| --- | --- |
| Pas | Horní COM nad pánví, natočení trupu k židli, penalizace rychlosti pasu a terminace |
| Levá/pravá paže | Její vlastní stage-0 póza, vzdálenost a orientace ruky, rychlost, drift, tah židle |
| Levé/pravé prsty | Otevření v 0/1, cílové úhly v 2/3, podepsaný postup otevření ve 4 |
| Chůze | Přiblížení a zastavení, natočení pánve, couvání s židlí, tah a stabilita u kotvy |

Každá politika navíc dostává svou lokální penalizaci změny akcí. `PulledChairStillnessReward`
je sdílený všemi šesti. Přesné váhy, stages a parametry jsou v konstruktoru:

```python
class RightHandDistanceReward(RewardTerm):
    def __init__(self, *, stages=(1, 2, 3, 4), distance_scale=0.20):
        super().__init__(stages=stages, weights={"right_arm": 1.2})
        _positive(distance_scale=distance_scale)
        self.distance_scale = distance_scale

    def __call__(self, ctx: RewardContext):
        return torch.exp(-_distance(ctx, "right") / self.distance_scale)
```

`__call__` dostává `RewardContext`: stav dokončeného kroku, aplikované a předchozí
akce, předchozí fyzikální stav a výsledky checkerů. Nečte simulátor a neprovádí
resety. Výstup je float tensor `[num_envs]` na zařízení simulace; maskování
stages, váhy a validaci zajišťuje `utils/rewards.py`. Parametry se ověřují při
vytvoření instance, nikoli při každém kroku. Samostatné volání instance vrací
syrovou hodnotu; stage masku a váhu aplikuje manager.

Manager vytvoří instance při inicializaci. Každou použitou odměnu spočítá jednou
nad celým batchem a sdílí ji mezi politikami. Vážené součty vznikají jedním
maticovým násobením v Torch. Smyčky nad envy nejsou potřeba. Indexy, konstantní
tensory a kontaktní mapování se cachují; kontaktní síly se redukují tensorově.

### Konfigurace

Výchozí `configs/chairman/policies/ppo.yaml` má `reward_terms: {}`: běžně se
upravují jen třídy a váhy v tasku. YAML může nastavení přepsat:

```yaml
reward_terms:
  RightHandDistanceReward:
    stages: [1, 2, 3, 4]
    params: {distance_scale: 0.15}
policies:
  right_arm:
    rewards:
      RightHandDistanceReward: 2.0
      RightHandOrientationReward: 0.8
      PolicyDeltaAction_right_arm: -0.02
```

Položka `policies.<name>.rewards` **nahrazuje celý výběr dané politiky**. Její
vynechání zachová task výchozí váhy, `{}` vypne všechny její rewardy. Nulová
váha vypne term; `stages: null` znamená všechny stages a `[]` žádnou stage.
Více konfigurací může používat stejnou třídu s různými parametry a vlastní historií.
Vlastní název termu se přiřazuje klíčem `class`:

```yaml
reward_terms:
  PreciseRightHand:
    class: RightHandDistanceReward
    stages: [2, 3]
    params: {distance_scale: 0.05}
```

Takový term se zapne uvedením `PreciseRightHand` ve vahách příslušné politiky.

Například `ArmDownReward`, `KeepFingersOpenPenalty`, `MultiPolicyStageCompletionReward`
a kontaktní odměny byly v původní samostatné konfiguraci nepoužité. Jsou dostupné,
ale výchozí váhy je automaticky nepřidávají. Pro jejich použití je přiřaď
konkrétním politikám. `WaistStageProgressReward` záměrně vrací nulu podle
původní tabulky `(0, 0, 0, 0, 0, 0)`; nejde o zbývající placeholder.

### Historie a reset

`PullChairReward`, odměny za otevření prstů a spuštění paží používají podepsaný
postup mezi dvěma po sobě jdoucími měřeními. Směr pohybu se nesmí zaměnit za
pouhou dobrou polohu: couvnutí proti cíli nebo opětovné zavření dává záporný signál.
`StayNearAnchorReward` a `Stage2UpperBodyPoseRetentionReward` zachovávají referenci
z počátku příslušné stage.

`CenteredUpperBodyCOMReward.center_of_mass(ctx)` počítá těžiště přímo v reward
třídě: vybere `root_link` (výchozí `torso_link`) a jeho potomky podle topologie
načtené v Genesis a provede vážený průměr jejich těžišť a hmotností přes Torch.
Data dostává z `state.robot.links.center_of_mass`, `mass` a `parent_names`.
Nečte URDF ani neotáčí lokální inertial offsety. Výběr indexů se cachuje;
výsledek pro stejný kořen se v jednom kroku sdílí s `UpperBodyCenterOfMassPenalty`.
Obě třídy porovnávají XY polohu COM vůči `reference_link` (výchozí `pelvis`).
Načtené údaje zahrnují sloučené linky i aktuální změny hmotností v solveru.

Odměny s historií dědí z `StatefulRewardTerm`. Každá instance vlastní samostatný
`RewardHistory` z `utils/reward_state.py` a zděděný `reset(env_ids=None)`.
Její `__call__` začíná `ctx = self.context(ctx)`, aby historie fungovala také
při samostatném použití bez manageru. Vlastní stav lze čistit přepsáním `reset`
a zavoláním `super().reset(env_ids)`. Odměny bez paměti dědí z `RewardTerm`
a reset nepotřebují.

Manager detekuje hranice epizod a stages jednou pro celý batch a volá reset
pouze pro odpovídající řádky. Jednotlivé envy ani aliasy stejné třídy se
nemíchají. `reset_generation` odliší i reset do téže stage se stejným časovým
čítačem. Odměna terminálního kroku se nejdřív spočítá ze stavu před resetem;
v novém běhu se historie zahodí. Změna stage také zahodí staré průběžné rozdíly.
Opakované zavolání manageru pro stejný dokončený krok vrátí cachovaný výsledek.

Pro explicitní vymazání historie použij `manager.reset(env_ids)`; bez argumentu
vymaže celou historii. Reset paměti nemění simulaci. Při auto-resetu prostředí
jej nevolej před vyhodnocením terminální odměny; manager hranici pozná z metadat
následujícího dokončeného kroku.

Čtení kontaktů a kopie předchozích kloubových cílů se standardně neprovádějí.
Zapnou se pouze při použití příslušných termů. `GraspForceReward`,
`LeftGraspForceReward`, `RightGraspForceReward` a `MaintainAnyGraspReward`
čerpají ze skutečných robot–židle párů a sil, ne z pouhé blízkosti rukou.
Kontakty jsou volitelný `ContactState` v `state.robot.contacts`, cachovaný
spolu se stavem scény. Prázdný seznam párů dává nulový úchop.

### Použití a diagnostika

```python
batch = policy.collect(env, rollout_steps=32)
metrics = policy.update(batch)

# Odměny vlastní a počítá prostředí:
obs, rewards_by_policy = env.step(actions)
raw_terms = env.reward_manager.last_components
```

Konfiguraci předej jako `ChairmanEnv(..., reward_config=cfg)` nebo použij
`env.configure_rewards(cfg)`. Prostředí samo nastaví kontakty, kopie kloubových
cílů a čtení inertial dat podle potřeb aktivních rewardů. `step()` vrací
slovník tensorů `[num_envs]` pro jednotlivé politiky. `reset()` vrací stejně
strukturované nulové odměny a čistí historii pouze resetovaných světů.
PPO hotové odměny přebírá; žádný RewardManager nevlastní.

Pro samostatný výpočet ze snapshotů je nadále dostupný
`RewardManager(cfg, scenario.num_stages, device, task_module=rewards)`
z `utils.rewards`. Jeho opakované volání nad stejným dokončeným krokem
prostředí vrací cache. Po explicitním resetu není dokončený krok k dispozici.

Samostatné COM reward třídě předej kontext vytvořený ze snapshotu získaného přes
`sim.get_state(include_link_inertials=True)`. Chybějící data vyvolají jasnou chybu;
žádný náhradní výpočet z URDF se neprovádí. `ChairmanEnv.step()` údaje zachytí
ještě před případným auto-resetem, společně s ostatními vstupy pro odměny.

Testovací referenční data byla vytvořená spuštěním původních 64 tříd nad osmi
po sobě jdoucími kroky ve 12 světech s různými stages: 6 144 porovnávaných hodnot.
Další testy ověřují podepsaný postup, reset historie, kontaktní síly a PPO update.
