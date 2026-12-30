# Compito per lo sviluppo (Codex): F14.4, luna e stelle verificate su GPU

> **Archivio storico.** Incarico concluso. Il [resoconto delle verifiche](F13-F14-CLOSURE-BRIEF-2026-11-10.md) documenta gli esiti e i limiti delle prove.

Data: 2026-11-11. Assegnato dalla chat aggregatrice mentre lavora sul denoise
speculare. Contesto: `docs/plans/F13-F14-CLOSURE-BRIEF-2026-11-10.md`, §3.2
(riga F14.4) e §12–13.

## Perché

Il piano F14.4 chiede una transizione giorno/notte ripetibile, con notte,
luna e stelle corrette. Oggi l'oracolo numerico dei volumi su GPU confronta
trasmittanza, multi-scattering, sky-view e il **solo disco solare**. Disco
lunare con la sua fase (`shaders/atmosphere.metal`, ramo
`ATMOSPHERE_ENABLE_MOON`) e campo stellare (`atmoStars`, ramo
`ATMOSPHERE_ENABLE_STARS`) sono verificati solo da test CPU. Su GPU non sono
mai confrontati con un riferimento indipendente.

## Base di partenza

Sul branch
`codex/f13-f14-dynamic-closure`:

```sh
git merge --ff-only phase/f13-f14-closure
```

È un fast-forward: `phase/f13-f14-closure` contiene la tua punta 03d2874 più 11
commit verificati. Tra questi: ruoli dei riferimenti nel runner
(`reference_role`), opzioni `--atmo-*` per i parametri estremi, ruolo
`repeatability-pair`. La build va configurata con
`-DPHOSPHOR_METALFX_DENOISED_FACTORY=ON -DPHOSPHOR_SHADER_DEBUG_INFO=OFF`.

## Cosa scrivere

1. **Nuove righe dell'oracolo GPU**, accanto a `VOLUME_NUMERIC_SOLAR`:
   - `lunar_disk`: raggi verso il centro della luna, fuori dal disco e
     tangenti, come le tre identità del disco solare;
   - `star_field`: almeno 64 direzioni fisse del cielo notturno, fuori da
     sole e luna e sopra l'orizzonte.

   La GPU deve valutare la **stessa funzione del passo cielo**: niente copie
   semplificate.
2. **Riferimenti indipendenti CPU** in `src/renderer/volume_oracle.cpp`, dalle
   stesse funzioni dei test CPU esistenti su luna e stelle:
   - radianza del disco lunare = irradianza lunare / fase, per il termine di
     Lambert sulla normale del disco, diviso (2/3)·π·sin²r;
   - stelle con la rotazione `starRotation` dello stesso frame.

   Il riferimento si ricostruisce dalle parole ABI del blocco atmosfera di
   quel frame, come `physics()` fa per il mezzo.
3. **Ricontrollo indipendente in Python** in
   `tools/volume_snapshot_check.py` (`analytic_component`), almeno per
   `lunar_disk`, alla maniera di `solar_disk`.
4. **Tolleranze dichiarate prima di misurare** in `VOLUME_GATES`, motivate.
   Non vanno allargate dopo aver visto i risultati.
5. **Caso runner `atmo-night`** in `tools/f13_f14_check.py`, ruolo
   `numerical`:
   - un'ora di notte con la luna sopra l'orizzonte e fase > 0, scelta e
     motivata dal clock (`DayNightSettings`);
   - `--day-length` lungo, perché la scena resti notturna per tutti i 300
     frame.
6. **Controllo negativo** `negative-f14-moon` con `--debug-volume-corrupt moon`
   o equivalente: deve fallire con exit 1 e dominio `lighting`.
7. **Test unitari** dei riferimenti CPU e del parsing della nuova corruzione.

## Come si verifica

- `ctest` verde.
- Piano congelato con `--only 'atmo-night' --only 'negative-f14-moon'`.
  `atmo-night` passa con righe `lunar_disk` e `star_field` presenti, confronti
  > 0 e 0 errori; il negativo fallisce davvero.
- `atmo-zenith`, `atmo-horizon`, `atmo-space`, `atmo-extreme-dense`,
  `atmo-extreme-thin` e `daynight-a` passano ancora, con il conteggio di
  confronti invariato per i tipi già esistenti.
- Riportare comandi, conteggi e massimi errori misurati. Nessun numero stimato.

## Regole

- **File da non toccare** (ci lavora la chat aggregatrice):
  `shaders/denoise*.metal`, `shaders/reflection*.{h,metal}`, `shaders/restir*`,
  `shaders/light_cluster.metal`, `shaders/material_shading.h`,
  `shaders/visibility_resolve.metal`,
  `src/platform/metal/{denoise,reflection,direct_lighting}_passes.cpp`.
  Su `tools/f13_f14_check.py` aggiungere solo i nuovi casi in un blocco
  proprio.
- **GPU:** un processo alla volta. Prima di ogni esecuzione GPU controllare
  `pgrep -x phosphor`.
- **Batteria:** il portatile ha un alimentatore da 80 W con limite di carica
  all'80%.
  - Al massimo un lavoro pesante alla volta e al massimo 8 thread di CPU.
  - Tra un blocco di prove e l'altro:

    ```sh
    python3 tools/battery_pause.py --rest 300 --gain 15
    ```
- Nessuna modifica al sistema operativo.
- Commit con ID `F14.4: …`, uno per modifica verificata, nessun push.
- Un caso F14.4 verde non chiude F14.4. Resta aperto il non determinismo sotto
  `MTL_SHADER_VALIDATION` + `--volume-oracle` (commit 448bca7). Se mentre lavori
  ne trovi la causa, riportala con la riproduzione.
