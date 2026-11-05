# Ověření první funkční verze

Ověřeno 27. října 2026 v tomto workspace. Nebyl spuštěn dlouhý trénink celé úlohy.

| Kontrola | Výsledek |
| --- | --- |
| `python -m pytest tests -q` | 16 passed, 1 skipped; GPU test je standardně volitelný. |
| `python -m pytest tests/test_genesis_integration.py --run-genesis --run-gs -q --tb=short` | 1 passed; skutečná GPU fyzika a GS. |
| `python main.py chairman/legacy/train_smoke` | Dvě PPO iterace v osmi syntetických světech, uložený checkpoint a metriky. |
| Krátké PPO v Genesis na CPU | Jedna aktualizace ve dvou skutečných fyzikálních světech, uložený checkpoint. |
| CLI z jiné pracovní složky | Trénování, vyhodnocení checkpointu a pokračování v učení; součást rychlé sady. |

GPU test na NVIDIA RTX 3060 ověřuje fyzikální kroky dvou světů, přenos celého
snapshotu z envu 0 do envu 1 včetně řídicí paměti, přechody do stages 1 a 2,
odemčení bank a curriculum reset. Dále provede jednu PPO aktualizaci, vykreslí
oba světy přes externí GS worker a provede jednu aktualizaci vizuálního DAgger
studenta s reálnými GS obrazy. Cíle jsou v testu zjednodušené, aby ověřoval
rozhraní a stavové přechody bez potřeby natrénované politiky.

První GPU test s kompilací GS rozšíření trval přibližně šest minut. Toolkit 12.8
se vybírá přes `rendering.cuda_home`; externí zdrojové soubory GS ani systémový
toolkit se neupravovaly. Využívá se standardní cache kompilovaných rozšíření.

Existující prostředí Genesis při běhu upozorňuje, že jeho PyTorch je starší než
doporučovaná verze 2.8. Výše uvedené testy přesto prošly. Verze instalovaných
závislostí se během převodu neměnily.

Zvlášť nebyl ověřován export videa ani fyzikální trénování s přímým řízením všech
43 kloubů. Tato rozhraní jsou implementovaná; hlavní GPU test používá hierarchické
řízení G1. Úspěšné testy neprokazují naučení úchopu ani odtažení židle.
