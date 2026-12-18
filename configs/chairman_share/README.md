# Chairman se sdíleným actorem

```bash
python main.py chairman_share/train
python main.py chairman_share/big_train
python main.py chairman_share/eval
python main.py chairman_share/video
```

Trénink zapisuje checkpointy, výslednou konfiguraci, metriky a TensorBoard do
`outputs/chairman_share`. `big_train` rozdělí celkový počet envů mezi dva GPU
procesy na jednom uzlu. Gradienty se synchronizují přes PyTorch DDP.
Závislosti jsou v [requirements-skrl.txt](../../requirements-skrl.txt).
Při `evaluation.model_directory=null` hledají evaluace a video nejnovější běh
ve výstupní složce. Konkrétní běh lze vybrat přes `evaluation.model_directory`,
checkpoint pro video přes `video.checkpoint`.
Video se standardně uloží jako Genesis MP4. Živý GS náhled zapíná
`video.render_GS=true`.

## Kde co nastavit

| Soubor | Nastavení |
|---|---|
| [train.yaml](train.yaml) | `environment.num_envs` na jedné GPU, iterace, délka rolloutu, checkpointy a TensorBoard |
| [big_train.yaml](big_train.yaml) | `environment.num_envs` celkem přes všechny GPU, `distributed.num_gpus` a vlastní nastavení tréninku |
| [eval.yaml](eval.yaml) | `environment.num_envs` pro paralelní evaluaci, počet epizod, limit kroků a cesta k běhu |
| [video.yaml](video.yaml) | Jedno prostředí, cesta k běhu nebo checkpointu, kamera, rozlišení a délka videa |
| [base.yaml](base.yaml) | Scéna, fyzika, krok řízení, kurikulum, počáteční seed a výstupní adresáře |
| [policy.yaml](policy.yaml) | Vstupy, architektura, meze rychlosti akcí, PPO a váhy odměn pro šest hlav |
| [noise.yaml](noise.yaml) | Šum pozorování a akcí |

Každý spouštěcí soubor bere společná nastavení z místního `base.yaml` a ten
načítá místní `policy.yaml` a `noise.yaml`. Trénink používá úlohu
`chairman` s původními odměnami pro šest hlav. Evaluace a video používají
úlohu, architekturu a odměny z vybraného checkpointu.

```bash
python main.py chairman_share/train environment.num_envs=4000
```

## Vstupy a síť

Actor dostává 170 hodnot. Patří sem polohy a rychlosti všech 43 kloubů,
poloha pánve v souřadnicích envu, rychlosti a gravitace v soustavě robota,
relativní poloha kořene a základny židle, natočení a rychlost židle,
polohy end-effektorů a úchopových cílů, shoda orientací při úchopu, vektor
k cíli posunu židle, poslední použitá akce, fáze úkolu a uplynulá část jejího
časového limitu.

Společná MLP má vrstvy 170 → 256 → 192. Každá hlava dostane stejných
192 hodnot. Šířka vlastní vrstvy je 96 u obou paží a chůze a 32 u obou
prstových hlav a pasu. Hlavy dávají dohromady 34 středních hodnot latentní
Gaussovské distribuce. Při evaluaci se použijí přímo střední hodnoty.
Před aplikací se akce mapují přes `tanh` do fyzických mezí původního controlleru.
Samostatný sdílený critic je MLP 170 → 320 → 256 → 224 → 6.

| Síť | Chairman SKRL | Chairman Share |
|---|---:|---:|
| Actor včetně log směrodatných odchylek | 170 180 | 169 476 |
| Critic | 195 334 | 195 814 |
| Celkem | 365 514 | 365 290 |

PPO počítá pro každou hlavu vlastní návratnost, GAE a ořezaný poměr
pravděpodobností její akce. Critic má jeden výstup na skupinu odměn.
Sdílený actor dostává gradient průměru šesti actor lossů.
Při časovém limitu se pro bootstrap použije skutečné poslední pozorování
před auto-resetem.

## Použití jako teacher v DAggeru

```bash
python main.py chairman_dagger/train teacher.kind=chairman_share \
  teacher.checkpoint=outputs/chairman_share/MUJ_BEH/checkpoint_XXXXXXXXXXXX.pt
```

Výchozí `teacher.kind=skrl_ippo` vybírá původního IPPO teachera. Při evaluaci
studenta se typ teachera vybere z konfigurace uložené v jeho checkpointu.
