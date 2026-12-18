# Chairman s odměnou za změnu postupu

`task: chairman_new` používá vlastní checker, reset a odměny. Existující
checkpointy této varianty jsou v `outputs/chairman_share_new`. Při jejich
evaluaci a exportu videa se úloha vybere z checkpointu.

## Odměna

Každá ze šesti fází představuje šestinu celkového skóre 0–1. Částečný
postup se měří od skutečného stavu při vstupu do fáze, i když se do ní
robot dostane resetem ze snapshotu. Učení používá rozdíl skóre před a po
řídicím kroku. Po přechodu je dokončená šestina součástí skóre, ale
nevytváří další odměnu v dalších krocích. Zhoršení situace může skóre
aktuální fáze snížit. Srovnávají se stavy ze stejné fáze před
automatickým resetem.

Každá hlava dostává společný rozdíl skóre a menší rozdíl vlastní kvality.
Například hlava paže ve stage 0 získává odměnu za přiblížení k referenční
póze a ve stage 1 za přiblížení ruky a orientace k úchopu. Hlava chůze ve
stage 3 dostává signál z přiblížení židle k cíli a ze zastavení u cíle.
Prsty při puštění dostávají průběžný signál z nejvíc zavřeného kloubu.
Pokud se skóre v kroku nezmění, odměna je nula.

## Stage 0 a poloha paží

Podmínky přiblížení a zastavení doplňuje kontrola všech 14 kloubů paží.
Pro přechod musí být každý v toleranci 0,45 rad od referenční pózy po
stejných 10 krocích jako poloha a rychlost robota. Pokud některý kloub
zůstane déle v odchylce přes 1,20 rad, checker po 0,20 s ukončí pokus.
Toleranci a obálku lze upravit v [checker.py](checker.py).
