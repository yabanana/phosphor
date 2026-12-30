# Compito per lo sviluppo (Codex): F14.2 e F14.3, i casi di verifica mancanti

> **Archivio storico.** Incarico concluso. Il [resoconto delle verifiche](F13-F14-CLOSURE-BRIEF-2026-11-10.md) documenta gli esiti e i limiti delle prove.

> **Superato (2026-11-12).** Il proprietario ha scelto di far eseguire questo
> compito alla chat aggregatrice, sul branch `phase/f13-f14-closure`. Non va
> ripreso da Codex: esiti e residui sono nel brief di chiusura, §18.

Data: 2026-11-11, scritto dalla chat aggregatrice. Contesto:
`docs/plans/F13-F14-CLOSURE-BRIEF-2026-11-10.md`, §3.2 (mappa delle prove
F14) e §13, punto 12.

## Perché

Il piano chiede, per F14.2 nebbia froxel:
- densità costante analitica;
- slicing;
- luce mobile e disocclusioni;
- costo per volume.

Per F14.3 nuvole chiede:
- volo dentro la nube;
- controluce e bordo schermo;
- ghosting e conservazione della copertura.

Il runner (`tools/f13_f14_check.py`) oggi copre solo:
- `fog-homogeneous-oracle`, la densità costante;
- la coppia `clouds-full` / `clouds-reconstructed` con la camera fuori dalle nubi;
- `all-volumes-moving`;
- la storia statica e i negativi `negative-f14-*`.

Tutto il resto non è mai stato misurato. Senza questi casi F14.2 e F14.3 non
si possono spuntare.

## Base di partenza

Sul branch
`codex/f13-f14-dynamic-closure`:

```sh
git merge --ff-only phase/f13-f14-closure
```

È un fast-forward. `phase/f13-f14-closure` (HEAD 34ca3e2 o successivo)
contiene, oltre al tuo lavoro:
- la chiusura del budget;
- l'accumulo stazionario e l'aumento dei campioni speculari;
- la decisione D5 (k = 8);
- la correzione GTAO;
- gli strumenti di riferimento.

Configura la build con `-DPHOSPHOR_METALFX_DENOISED_FACTORY=ON
-DPHOSPHOR_SHADER_DEBUG_INFO=OFF`.

## Cosa scrivere

Ogni caso nuovo entra nel runner in un blocco proprio, con il ruolo del
riferimento (`reference_role`) dichiarato.

### F14.2

1. **`fog-slicing`, ruolo `numerical`.** Nebbia omogenea su una scena con
   profondità estese. Oracolo: la trasmittanza analitica exp(−σ·d) e
   l'in-scattering di un mezzo omogeneo, confrontati per pixel su più
   distanze, vicine e lontane rispetto alla distribuzione delle fette.
   L'errore deve restare entro una tolleranza dichiarata per ogni fascia di
   profondità; l'errore dovuto alla discretizzazione delle fette va
   riportato, non nascosto. Riusa l'oracolo `fog-homogeneous` dove possibile.
2. **`fog-moving-light`, ruolo `full-rate-pair` o `numerical`.** Una luce
   che si muove dentro la nebbia, con il volume visibile. Verifica che la
   storia del froxel non lasci scie: ghost e recupero con le metriche F8
   del runner, contro una variante senza storia, cioè la coppia a piena
   frequenza, o contro l'oracolo omogeneo.
3. **`fog-disocclusion`, stesso ruolo del punto 2.** Un oggetto che si sposta e
   scopre nebbia dietro di sé, con recupero entro i 4 frame F8.
4. **`fog-cost`**, una misura e non un gate di qualità. Tempo GPU dei passi
   froxel (sorgente, temporale, integrazione, composizione) al variare di:
   - dimensione del volume;
   - distanza massima;
   - numero di luci.

   Protocollo del budget: `--gpu-timing-serial`, 128 frame di
   riscaldamento, 256 misurati, A/B/A a macchina tranquilla, risultati in
   `docs/perf-log.md`.

### F14.3

5. **`clouds-flight`, ruolo `full-rate-pair`.** Camera che vola attraverso lo
   strato di nubi: sotto, dentro e sopra. Se manca, aggiungi
   un'opzione per una traiettoria di quota della camera. Confronto con
   `--cloud-full-rate`; il caso deve attraversare davvero la nube, e lo
   dimostra un controllo della quota per frame.
6. **`clouds-backlit`, ruolo `full-rate-pair`.** Sole dietro le nubi, a pochi
   gradi, con camera fissa. Lo scattering in avanti deve conservare l'energia
   del bordo: la differenza dalla piena frequenza deve stare entro le soglie
   F8 del runner.
7. **`clouds-screen-edge`, ruolo `full-rate-pair`.** Camera che ruota, con
   le nubi che entrano dal bordo dello schermo. Ghosting e recupero al bordo,
   dove la ricostruzione a bassa risoluzione non ha storia.
8. **Conservazione della copertura**, nei casi 5–7. La frazione di cielo
   coperta (trasmittanza < 0,5) nella ricostruita contro la piena frequenza,
   frame per frame, con un limite dichiarato.

### Negativi

9. Almeno un controllo negativo per famiglia, che deve fallire con exit 1:
   - storia del froxel non invalidata quando la luce si muove;
   - ricostruzione delle nubi senza rifiuto ai bordi.

   Puoi riusare `--debug-volume-corrupt` o aggiungere un caso nuovo.
10. Test unitari per gli oracoli nuovi e per il parsing delle opzioni nuove.

## Come si verifica

- `ctest` verde.
- Piano congelato con `--only` per ogni caso nuovo, eseguito con `--run`. Ogni
  caso positivo passa con 0 errori e i confronti attesi, e ogni negativo fallisce
  davvero.
- Ripassano invariati: i casi F14 esistenti (`fog-homogeneous-oracle`,
  `clouds-*`, `all-volumes-moving`, `volume-history-static-positive`,
  `negative-f14-*`, `atmo-*`, `daynight-*`), con i conteggi dei confronti
  invariati.
- Riporta comandi, conteggi, massimi errori e tempi misurati. Nessun numero
  stimato.

## Regole

- **File da non toccare** (ci lavora la chat aggregatrice):
  - `shaders/denoise*.metal`, `shaders/reflection*.{h,metal}`, `shaders/ao.metal`;
  - `shaders/restir*`, `shaders/material_shading.h`, `shaders/visibility_resolve.metal`;
  - `src/platform/metal/{denoise,reflection,direct_lighting}_passes.cpp`;
  - `src/renderer/denoise_*`.

  In `tools/f13_f14_check.py` aggiungi solo blocchi tuoi. In
  `src/core/launch_options.*` aggiungi le opzioni nuove senza cambiare i
  default esistenti.
- **Soglie:** si dichiarano prima di misurare e non si allargano dopo. Se un
  caso fallisce, si riporta il fallimento con la diagnosi.
- **GPU:** un processo alla volta; prima di ogni esecuzione controlla
  `pgrep -x phosphor`.
- **Batteria:** l'alimentatore è da 80 W con limite di carica all'80%.
  - Al massimo un lavoro pesante alla volta e 8 thread di CPU.
  - In background gira il rendering delle clip di riferimento k = 8 (CPU, a
    bassa priorità): non avviare misure di tempo mentre è attivo, controlla
    con `pgrep -f f13_reference_clip`.
  - Tra un blocco di prove e l'altro:

    ```sh
    python3 tools/battery_pause.py --rest 300 --gain 15
    ```
- Nessuna modifica al sistema operativo.
- Commit con ID `F14.2: …` / `F14.3: …`, uno per modifica verificata, nessun
  push.
- Un caso verde non chiude la fase. Il residuo per ID si riporta per intero.
