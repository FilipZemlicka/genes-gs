# Vizuální student Chairman

```bash
python main.py chairman_dagger/train
python main.py chairman_dagger/eval
python main.py chairman_dagger/video
```

V [train.yaml](train.yaml) určuje `teacher.checkpoint` jeden skrl IPPO
checkpoint se šesti teachery. `environment.num_envs` určuje počet světů
a sekce `training` nastavuje beta, délku rolloutů, replay a optimalizaci.
Výchozí checkpoint odpovídá běhu Chairman nastavenému v původním GS videu.
Závislosti jsou v [requirements-dagger.txt](../../requirements-dagger.txt).
Torchvision má odpovídat verzi PyTorche a CUDA v prostředí Genesis.
Na clusteru zjistíš verzi CUDA použité PyTorchem příkazem
`python -c 'import torch; print(torch.version.cuda)'`. Před spuštěním
načti odpovídající modul CUDA a ověř `nvcc --version`. Kořen toolkitu lze
nastavit v `CUDA_HOME` nebo `student.gs.cuda_home`. První spuštění může
několik minut kompilovat CUDA rozšíření `gsplat`.
Na clusteru lze do `student.pretrained_weights` dát cestu k lokálním ImageNet
vahám ResNet-18. Výchozí volba používá cache torchvision.

```bash
python main.py chairman_dagger/train environment.num_envs=8 training.beta=1.0
python main.py chairman_dagger/eval evaluation.model_directory=outputs/chairman_dagger/MUJ_BEH
python main.py chairman_dagger/video evaluation.model_directory=outputs/chairman_dagger/MUJ_BEH
```

Bez explicitní složky hledají evaluace a video nejnovější uložený studentův
checkpoint. Evaluace prochází checkpointy podle `evaluation.checkpoint_pattern`
a ukládá CSV a grafy. Video vezme poslední checkpoint nebo hodnotu
`video.checkpoint`. Výchozí Genesis MP4 ukazuje třetí osobu. Vedle něj se
uloží druhé MP4 s příponou `_gs_fpv.mp4` ze studentovy hlavové kamery.
Oba soubory mají stejnou časovou osu. GS video používá stejný RGB vstup
jako ResNet a drží obraz mezi aktualizacemi kamery. `video.save_gs_fpv=false`
vypne ukládání druhého MP4. Pro živý GS náhled slouží `video.render_GS`
a `video.gs.camera`.

## Vstupy a akce

- Kamera na hlavě poskytuje studentovi RGB 640 × 360 přímo na CUDA.
  `student.camera_interval_steps` určuje frekvenci nových embeddingů. Při
  50 Hz řízení a výchozí hodnotě 5 má kamera 10 Hz. GRU i propriocepce běží
  při každém řídicím kroku.
- Zmražený ResNet-18 používá ImageNet normalizaci RGB a vrací embedding délky
  512. Vedle něj student dostává polohy a rychlosti 43 kloubů G1, tři složky
  gyra v soustavě `imu_in_pelvis` a odhad směru gravitace v soustavě IMU.
  Normalizace propriocepce se aktualizuje z tréninkových dat a ukládá se
  do checkpointu.
- GRU předává výstup společné MLP a šesti hlavám. Každá hlava má MSE z akcí
  škálovaných do rozsahu `[-1, 1]`. Sdílené parametry dostávají průměr
  L2-normalizovaných gradientů šesti lossů. Akce se převádějí do fyzických
  mezí a Genesis na ně aplikuje řídicí profil teachera včetně omezení
  rychlosti změny akcí.

## Sběr dat a paměť

V každém řídicím kroku má každý env pravděpodobnost `beta` pro celou akci
teachera. Ukládají se teacherovy akce pro oba zdroje řízení. Studentova GRU
sleduje pozorování i při řízení teacherem. Reset konkrétního envu vynuluje
jeho GRU před prvním novým pozorováním a zároveň vynutí čerstvý snímek.

Replay na GPU ukládá embeddingy v FP16, propriocepci, teacherovy akce,
počáteční stav GRU a příznaky resetu. Každá tréninková sekvence zachová
chronologické kroky ze stejného envu. Před částí s lossem GRU přepočítá
`burn_in` předchozích kroků z uloženého stavu bez gradientů. Reset maska
platí i uprostřed sekvence. Po změně vah se živá paměť obnoví přepočtem
posledních `burn_in` kroků.

Checkpointy jsou v `outputs/chairman_dagger`. Ve výchozím nastavení se replay
používá pro učení na GPU a checkpoint ho vynechá. `training.checkpoint` obnoví
studenta, optimizér, počítadlo beta a replay, pokud ho načítaný checkpoint obsahuje.
Obnovení uloženého replaye vyžaduje stejný počet světů. Simulace se po obnovení
resetuje. V evaluaci robota řídí student.

Terminál zobrazuje beta, skutečný podíl řízení teachera a studenta,
rychlost sběru a MSE každé hlavy i průměr. Změny v závorce se počítají vůči
průměru předchozích až deseti iterací. Živý terminál tabulku překresluje.
Při přesměrování výstupu se vypíše první, každá padesátá a poslední iterace.
`metrics.jsonl` ukládá metriky každé iterace včetně doby sběru
(`collection_seconds`) a doby sběru a učení dohromady (`seconds`).

## Měření propustnosti na A40

Spusť každý test samostatně na jedné GPU, se stejnou scénou a nastavením kamery.
Pro první měření použij 128 kroků replaye na env. Při 5 000 envech zabere
samotný replay zhruba 1,22 GiB. S výchozími 512 kroky by zabral 4,87 GiB.
Při kratší historii ověř kvalitu studenta při evaluaci.

```bash
python main.py chairman_dagger/train environment.num_envs=5000 \
  student.gs.batch_size=4 training.replay_steps=128 training.iterations=20
```

Se stejnou dávkou renderu porovnej 1 000, 2 500, 4 000 a 5 000 envů. Pro počet
envů s nejvyšší propustností a rezervou VRAM vyzkoušej dávky renderu 4, 8 a 16.
V alokaci průběžně zaznamenávej paměť a využití GPU, například příkazem
`nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv -l 1`.
Porovnej medián `rollout_steps × num_envs / seconds` z iterací 6–20 a špičku
paměti ze vzorků. Vybranou konfiguraci ověř delším během, který zahrne
checkpointy a fázi, ve které většinu akcí vybírá student. Při 5 000 iteracích
a `training.save_interval=100` zabere 50 checkpointů přibližně 2,9 GB.
