# Phosphor — Perf log

Registro delle misure di prestazione, in ordine cronologico (le più recenti in
fondo a ogni sezione). Ogni voce riporta commit, macchina, condizioni e metodo:
un numero senza contesto non vale. Le ottimizzazioni sperimentali vanno in
[`opt-log.md`](opt-log.md); qui restano le baseline e le misure di chiusura fase.

## Metodo

- Build **Release** senza validazione Metal:
  `cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release`.
- `tools/bench_all.sh build/release 600 3`: per ogni testbench 3 esecuzioni da
  120 frame di warm-up + 600 misurati, `--no-vsync --no-ui`; la riga riporta
  l'esecuzione con il frame time medio mediano. I JSON completi finiscono in
  `build/release/bench-results/`.
- Finestra di default 1600×900 punti = **3200×1800 pixel** sul display Retina,
  finestra visibile e in primo piano (macOS rallenta le finestre coperte).
- Colonne (vedi `src/diagnostics/bench_report.h`):
  - **Frame ms**: tempo tra due frame consecutivi; FPS = 1000 / media.
  - **CPU ms**: tempo CPU per produrre il frame (eventi, simulazione,
    estrazione, encoding, submit), **escluse** le attese in `beginFrame()`.
  - **GPU ms**: intervallo inizio→fine del command buffer sulla GPU (commit
    feedback MTL4). Se la GPU sovrappone frame consecutivi l'intervallo include
    la sovrapposizione: è un **limite superiore** del costo GPU del frame, non il
    tempo di occupazione. Dal F4.1 il report ha i tempi per pass
    (`passes`, `gpu_pass_sum_ms`: contributo esclusivo di ogni unità alla
    timeline della coda).
  - **Wait ms**: CPU bloccata in `beginFrame()` (slot di frame libero +
    `nextDrawable()`).
  - Tra parentesi il p99 (nearest-rank).

---

## F0 — baseline (F0.8)

**2026-09-28** · branch `phase/f0-close` · M5 Max (T2) · Mac17,6, GPU 40 core,
128 GB · macOS 27.2 (26B5091g) · Xcode 27.0, Metal 32023.921 · display
interno 3456×2234 Retina a 120 Hz · **a batteria (39%), powermode 2 = High
Power** · Release, `--no-vsync --no-ui`, 3×600 frame.

| # | Bench | Resolution | FPS | Frame ms (p99) | CPU ms (p99) | GPU ms (p99) | Wait ms (p99) |
|---|---|---|---|---|---|---|---|
| 1 | Torus Demo | 3200x1800 | 345 | 2.898 (11.764) | 0.115 (0.209) | 1.337 (3.026) | 2.774 (11.599) |
| 2 | PBR Material Grid | 3200x1800 | 418 | 2.393 (10.333) | 0.115 (0.226) | 0.812 (2.024) | 2.265 (10.154) |
| 3 | Stress Test (100K) | 3200x1800 | 238 | 4.195 (9.392) | 2.985 (3.24) | 3.044 (3.917) | 1.21 (6.307) |
| 4 | Scene Viewer (glTF) | 3200x1800 | 365 | 2.739 (10.516) | 0.112 (0.214) | 1.308 (2.633) | 2.627 (10.279) |
| 5 | Many Lights (1024) | 3200x1800 | 17 | 58.897 (127.24) | 0.107 (0.145) | 108.735 (171.948) | 58.703 (127.123) |
| 6 | Cornell Box (GI) | 3200x1800 | 434 | 2.305 (9.829) | 0.106 (0.201) | 0.829 (2.083) | 2.199 (9.667) |
| 7 | Culling Visualization | 3200x1800 | 316 | 3.166 (11.201) | 0.91 (1.306) | 1.987 (5.3) | 2.247 (10.479) |

**T0 (M3/M4/M5 base)**: da misurare, nessun dispositivo T0 disponibile in
questa sessione (regola O12). Stesso comando su T0 e nuova tabella qui sotto.

### Ripetizione su alimentazione di rete (F0.8)

**2026-09-28 (notte)** · stesso codice `phase/f0-close` · **alimentazione di
rete**, powermode High Power · ambiente non limitato · Release,
`--no-vsync --no-ui`, 3×600 frame.

| # | Bench | Resolution | FPS | Frame ms (p99) | CPU ms (p99) | GPU ms (p99) | Wait ms (p99) |
|---|---|---|---|---|---|---|---|
| 1 | Torus Demo | 3200x1800 | 415 | 2.41 (17.845) | 0.097 (0.177) | 0.942 (1.558) | 2.312 (17.679) |
| 2 | PBR Material Grid | 3200x1800 | 469 | 2.13 (16.021) | 0.106 (0.183) | 0.756 (1.114) | 2.023 (15.885) |
| 3 | Stress Test (100K) | 3200x1800 | 281 | 3.562 (17.148) | 2.757 (3.031) | 2.152 (2.883) | 0.785 (14.355) |
| 4 | Scene Viewer (glTF) | 3200x1800 | 474 | 2.11 (16.314) | 0.093 (0.175) | 0.872 (1.361) | 2.017 (16.116) |
| 5 | Many Lights (1024) | 3200x1800 | 19 | 51.319 (108.206) | 0.101 (0.205) | 91.543 (147.554) | 51.21 (108.102) |
| 6 | Cornell Box (GI) | 3200x1800 | 471 | 2.123 (17.261) | 0.093 (0.161) | 0.651 (0.92) | 2.033 (17.099) |
| 7 | Culling Visualization | 3200x1800 | 423 | 2.362 (14.523) | 0.861 (1.143) | 1.245 (1.944) | 1.502 (13.638) |

Rispetto alla misura a batteria: CPU ms quasi uguali, GPU ms più bassi
sullo Stress Test (2,15 contro 3,04 ms); le altre differenze stanno nella
variabilità di presentazione descritta sotto. **Questa è la baseline M5 Max
di riferimento per F0.**

### Osservazioni

- **Scene leggere (1, 2, 4, 6, 7) limitate dalla presentazione, non dall'engine.**
  CPU ≈ 0,1 ms e GPU ≈ 1 ms, ma il frame dura 2,3–3,2 ms: il resto è attesa del
  drawable (Wait ≈ Frame). Il p99 del frame (~10–11 ms) coincide con il p99 di
  Wait: è `nextDrawable()` che ogni tanto aspetta circa un refresh a 120 Hz,
  cioè il compositor di macOS in modalità finestra. In queste scene l'FPS senza
  vsync misura quindi il sistema di presentazione, e varia molto tra
  esecuzioni: una prima esecuzione identica ha dato 417 fps sul Torus e 437 sul
  PBR Grid, contro 345 e 418 qui. Per confrontare il costo dell'engine su
  queste scene usare CPU ms e GPU ms, non l'FPS.
- **Stress Test (100K)**: l'unico limitato dalla CPU. 3,0 ms per estrarre e
  copiare 100.000 istanze a ogni frame (ECS → `GPUInstance`, ordinamento per
  mesh, memcpy). È il costo che F5 (GPU scene persistente, aggiornamenti delta)
  deve eliminare.
- **Many Lights (1024)**: limitato dalla GPU, 17 fps. Il forward di F0 valuta
  tutte le 1.024 luci per ogni pixel (5,76 M pixel × 1.024 luci). La GPU ms
  (109 ms) supera il frame time (59 ms) perché la GPU esegue due frame in
  parallelo: non c'è dipendenza tra frame consecutivi (drawable diversi,
  nessuna barriera). Il costo reale per frame è ≈ il frame time. Obiettivo di
  F11 (ReSTIR DI / cluster di luci).
- **Culling Visualization**: 10.001 istanze, CPU 0,9 ms (estrazione) e GPU 2 ms
  senza alcun culling: base di confronto per F5/F6.
- **DVFS**: sul Torus con vsync attivo (120 fps) la GPU ms media sale da 1,15 a
  1,67 ms: con poco carico la GPU abbassa la frequenza, quindi un pass costa
  di più in millisecondi. I confronti di GPU ms vanno fatti nelle stesse
  condizioni di vsync e di carico.
- **Da rifare su alimentazione di rete**: questa baseline è stata presa a
  batteria (High Power attivo). Ripetere `tools/bench_all.sh` collegati alla
  rete e aggiungere la tabella sotto questa.

### Condizioni che hanno cambiato le misure durante F0.7

- Con `MTL_SHADER_VALIDATION=1` Many Lights scende a ~3 fps (GPU ~450 ms):
  la validazione degli shader non va mai usata per misurare.
- Build Debug (`-O0`, che attiva da sola la validazione API): lo Stress Test
  passa da 2,9 a 32,9 ms di CPU per frame (30 fps invece di 239). Per il perf
  log usare sempre Release.

---

## F1 — memoria, heap e residency

**2026-09-28 (sera)** · branch `phase/f1` · stessa macchina · **alimentazione
di rete** · Release, `--no-vsync --no-ui`, 3×600 frame.

**Attenzione: l'ambiente è cambiato rispetto alla baseline F0.** Nel
pomeriggio il sistema ha iniziato a limitare la presentazione senza vsync a
~80 fps (12,5 ms per frame), con CPU/GPU ms più alti a parità di codice
(probabile riduzione delle frequenze). Il codice di F0 ricompilato e misurato
subito prima di F1 dà gli stessi numeri: **il confronto valido è quello
consecutivo qui sotto, non con la tabella della baseline.**

| # | Bench | F0 CPU ms (p99) | F1 CPU ms (p99) | F0 GPU ms (p99) | F1 GPU ms (p99) |
|---|---|---|---|---|---|
| 1 | Torus Demo | 0.25 (0.356) | 0.243 (0.351) | 1.141 (1.617) | 1.142 (1.717) |
| 2 | PBR Material Grid | 0.269 (0.377) | 0.277 (0.377) | 0.816 (1.575) | 0.815 (1.277) |
| 3 | Stress Test (100K) | 4.362 (4.66) | 4.297 (4.652) | 5.979 (8.311) | 5.585 (8.4) |
| 4 | Scene Viewer (glTF) | 0.245 (0.347) | 0.247 (0.357) | 0.876 (1.018) | 0.877 (1.139) |
| 5 | Many Lights (1024) | 0.107 (0.203) | 0.115 (0.238) | 103.454 (164.216) | 102.711 (160.943) |
| 6 | Cornell Box (GI) | 0.241 (0.356) | 0.244 (0.353) | 0.654 (0.748) | 0.649 (0.723) |
| 7 | Culling Visualization | 1.17 (1.359) | 1.152 (1.334) | 3.516 (6.057) | 3.553 (6.056) |

Nessuna regressione: le differenze stanno nel rumore tra esecuzioni.

### Criteri di uscita di F1

- **Allocazioni GPU nel frame**: 0 su tutti i 7 bench (1.200 frame misurati;
  contatore di `GpuMemory`, colonna `gpu_allocations` dei JSON).
- **Heap CPU**: `malloc_zone_statistics` (tutte le zone) tra inizio e fine
  della misura: +1.000…+2.100 blocchi (~50–120 KB) **indipendentemente dal
  numero di frame** (600 → 4.800 frame: stessa crescita), con e senza UI.
  È una fluttuazione limitata di cache di sistema/driver, non una perdita
  per frame. L'unica allocazione per frame nota è `MTL4CommitOptions` (un
  oggetto riusato smette di consegnare il feedback: misurato 0 su 600 frame).
- **Allocazioni CPU nel frame (strumenti Apple)**. Serve un binario
  debuggable: le build ora sono firmate ad hoc con `get-task-allow`
  (`PHOSPHOR_DEBUGGABLE`, predefinito ON); prima `xctrace`/`leaks` non
  potevano agganciarsi e una traccia Allocations lanciata con `sudo` era
  vuota (12 KB di dati).
  - `malloc_history -allByCount` a 20 s e 80 s di Stress Test (Release,
    ~4.800 frame nel mezzo), differenza per stack: **frame loop
    (`Engine::frame`) −3 allocazioni vive**, processo intero −165. I ±45
    tra `beginFrame` e `submitFrame` sono oggetti dei frame in volo.
  - `leaks --atExit` dopo 1.200 frame: **0 leak**.
  - Una prima misura con `heap` aveva mostrato +26.548 blocchi in 45 s:
    erano CoreSVG/CoreUI, le icone del menu Finestra caricate in modo
    lazy da AppKit dopo `makeKeyAndOrderFront` (costo di sistema una
    tantum, stack verificati con `malloc_history`), non codice Phosphor.
  - Traccia Instruments Allocations completa (30 s, 126 MB) registrata
    senza `sudo`; `xctrace export` non espone la tabella delle
    allocazioni, quindi si ispeziona aprendo il file in Instruments.
- **F1.6 stress**: `--memory-stress 10000` e `30000` con validazione API:
  la memoria del device torna esattamente alla baseline (192,81 MiB) e i
  contatori per categoria sono ripristinati; picco di 9 heap e 704,81 MiB
  con heap trattenuti **identici** a 10k e 30k cicli (il pool è limitato dal
  picco di dati vivi, non dal numero di operazioni).
- **F1.5 pressione di memoria reale**: con l'app in esecuzione (Stress Test),
  `sudo memory_pressure -S -l warn|critical|normal` → l'app riceve ogni
  livello e reagisce tra due frame ("warning" → "back to normal",
  "critical" → "back to normal"). Trim di 0 MiB perché l'unico heap del bench
  è in uso; il rilascio effettivo degli heap vuoti è coperto da `--memory-stress`.
- **Budget** (M5 Max): working set interrogato 107,5 GiB, budget engine
  80,6 GiB; tier rilevato "T2 Max + T3 Neural". Lo Stress Test usa fino a
  18 MiB di upload per frame (48,6 dei 64 MiB dell'anello in volo).

### F1 — chiusura definitiva (audit severo dei residui)

**2026-09-28 (notte)** · `phase/f1` · alimentazione di rete · Release,
`--no-vsync --no-ui`, 3×600 frame. L'ambiente è tornato non limitato
(come la baseline F0 del mattino), quindi questa tabella è confrontabile con
quella della baseline.

| # | Bench | Resolution | FPS | Frame ms (p99) | CPU ms (p99) | GPU ms (p99) | Wait ms (p99) |
|---|---|---|---|---|---|---|---|
| 1 | Torus Demo | 3200x1800 | 461 | 2.168 (16.191) | 0.098 (0.168) | 0.878 (1.609) | 2.071 (16.065) |
| 2 | PBR Material Grid | 3200x1800 | 470 | 2.129 (15.394) | 0.113 (0.185) | 0.8 (0.989) | 2.015 (15.18) |
| 3 | Stress Test (100K) | 3200x1800 | 266 | 3.758 (18.072) | 2.853 (3.119) | 2.181 (3.031) | 0.881 (15.245) |
| 4 | Scene Viewer (glTF) | 3200x1800 | 478 | 2.094 (14.15) | 0.085 (0.198) | 0.873 (1.327) | 2.008 (13.962) |
| 5 | Many Lights (1024) | 3200x1800 | 18 | 54.625 (116.693) | 0.102 (0.209) | 101.323 (160.207) | 54.515 (116.515) |
| 6 | Cornell Box (GI) | 3200x1800 | 478 | 2.09 (16.731) | 0.095 (0.162) | 0.625 (0.777) | 1.993 (16.583) |
| 7 | Culling Visualization | 3200x1800 | 417 | 2.4 (16.766) | 0.889 (1.161) | 1.235 (2.278) | 1.51 (15.653) |

Rispetto alla baseline F0 (a batteria): nessuna regressione; Stress Test
CPU 2,85 ms (F0: 2,99), GPU 2,18 ms (F0: 3,04).

Residui trovati dall'audit e chiusi:
- **F1.1 heap transitorio** (la casella era stata spuntata con l'heap
  rimandato a F2.2): `TransientHeap` + `--transient-test` → buffer e
  texture sovrapposti con barriera `ResourceAlias` letti correttamente,
  sovrapposizione reale della memoria verificata. PASS, validazione a zero.
- **Dimensioni dei pool dal budget** (erano costanti "per tier in F1.4"):
  su M5 Max anello frame 128 MiB, staging 256 MiB, pagine heap 128 MiB;
  16 MiB sulle macchine piccole (test in `test_memory_budget.cpp`).
- **Heap di riserva purgeable** (previsto dal piano per F1.5): lo heap vuoto
  tenuto dopo un trim è `Volatile`, torna `NonVolatile` prima del riuso.
- **Fallimenti intermittenti del visual check**: benchmark e catture
  reagivano a tastiera/mouse (la finestra prende il focus all'avvio):
  riprodotto con `--inject-input` (filtro spento → PSNR 9–11 dB), risolto
  ignorando l'input in modalità benchmark; `visual_check.sh` ora inietta
  sempre input. 5 visual check consecutivi puliti.
- **Heap CPU**: +3.200…+3.600 blocchi indipendentemente da 600 o 6.000 frame
  e dall'input iniettato: fluttuazione limitata, nessuna crescita per frame.
- Instruments: la traccia Allocations si registra senza `sudo` ma non è
  esportabile da riga di comando; il criterio è verificato con
  `malloc_history` (−3 allocazioni vive nel frame loop, vedi sopra).

---

## F2 — render graph

**2026-09-29 (mattina)** · branch `phase/f2` (commit `e4116dd`; i commit
successivi non toccano il percorso misurato) · M5 Max, **alimentazione di
rete** · Release, `--no-vsync --no-ui`, `tools/bench_all.sh build/release`
(3×600 frame). `main` (`e17d684`) ricompilato in un worktree e misurato
**subito prima**, stessa sessione: il confronto valido è tra queste due
tabelle.

`main` (prima di F2):

| # | Bench | Resolution | FPS | Frame ms (p99) | CPU ms (p99) | GPU ms (p99) | Wait ms (p99) |
|---|---|---|---|---|---|---|---|
| 1 | Torus Demo | 3200x1800 | 434 | 2.306 (18.359) | 0.089 (0.18) | 0.72 (1.357) | 2.217 (18.21) |
| 2 | PBR Material Grid | 3200x1800 | 413 | 2.421 (18.352) | 0.106 (0.199) | 0.8 (1.105) | 2.314 (18.233) |
| 3 | Stress Test (100K) | 3200x1800 | 236 | 4.237 (20.024) | 2.874 (3.423) | 2.249 (3.22) | 1.368 (17.039) |
| 4 | Scene Viewer (glTF) | 3200x1800 | 437 | 2.288 (16.771) | 0.083 (0.169) | 0.858 (1.316) | 2.205 (16.63) |
| 5 | Many Lights (1024) | 3200x1800 | 19 | 52.26 (112.878) | 0.105 (0.194) | 95.699 (156.72) | 52.268 (112.713) |
| 6 | Cornell Box (GI) | 3200x1800 | 415 | 2.407 (16.797) | 0.109 (0.233) | 0.652 (0.767) | 2.297 (16.564) |
| 7 | Culling Visualization | 3200x1800 | 381 | 2.623 (16.234) | 0.845 (1.15) | 1.024 (3.287) | 1.802 (16.015) |

`phase/f2` (frame eseguito dal render graph, back-face culling attivo):

| # | Bench | Resolution | FPS | Frame ms (p99) | CPU ms (p99) | GPU ms (p99) | Wait ms (p99) |
|---|---|---|---|---|---|---|---|
| 1 | Torus Demo | 3200x1800 | 391 | 2.559 (17.552) | 0.101 (0.187) | 0.969 (1.585) | 2.457 (17.42) |
| 2 | PBR Material Grid | 3200x1800 | 449 | 2.226 (16.979) | 0.109 (0.205) | 0.574 (1.055) | 2.085 (15.675) |
| 3 | Stress Test (100K) | 3200x1800 | 313 | 3.198 (18.107) | 1.912 (2.349) | 1.805 (2.65) | 1.287 (16.119) |
| 4 | Scene Viewer (glTF) | 3200x1800 | 432 | 2.313 (16.85) | 0.093 (0.182) | 0.83 (1.356) | 2.22 (16.674) |
| 5 | Many Lights (1024) | 3200x1800 | 19 | 51.472 (116.585) | 0.108 (0.198) | 93.844 (151.917) | 51.336 (116.388) |
| 6 | Cornell Box (GI) | 3200x1800 | 437 | 2.286 (14.737) | 0.094 (0.162) | 0.627 (0.87) | 2.191 (14.581) |
| 7 | Culling Visualization | 3200x1800 | 360 | 2.78 (17.365) | 0.722 (0.968) | 1.059 (2.979) | 2.066 (16.83) |

Gli FPS sono dominati dall'attesa del drawable (Wait ≈ Frame) e non dicono
nulla sul costo del frame: si confrontano CPU e GPU ms.

- **Stress Test**: CPU −33% (2,87 → 1,91 ms), GPU −20% (2,25 → 1,81 ms).
  CPU: l'ordinamento delle istanze ora usa chiavi a 64 bit precalcolate
  (mesh, classe di culling, indice) invece di `stable_sort` su struct da 80
  byte; la prima versione di F2, con il lookup del materiale nel comparatore,
  era **+0,5 ms** (3,375 ms, misurato e corretto). GPU: back-face culling.
- **PBR Grid** GPU 0,80 → 0,57 ms, **Culling Viz** CPU 0,85 → 0,72 ms.
- **Torus Demo** GPU 0,72 → 0,97 ms in questo run: rumore. Run alternati
  main/F2 (3 coppie, 600 frame): main 0,883 / 0,967 / 0,897 ms, F2 0,936 /
  0,941 / 0,896 ms. Idem per Scene Viewer (main 0,824–0,875, F2 0,808–0,848)
  e Cornell (main 0,637–0,654, F2 0,623–0,644).
- **Allocazioni GPU nei frame misurati: 0** in tutti i 21 report. Heap CPU
  +2.479…+3.442 blocchi, stesso intervallo di `main` (+1.869…+3.583):
  fluttuazione limitata già documentata in F1, non crescita per frame.
- Il grafo si compila **una volta**: 1 compilazione in 300 frame con
  `--switch-every 20` (15 cambi bench); con `--resize-every 25` una per
  cambio di dimensione del drawable (8 in 200 frame).
- Traffico DRAM stimato dal grafo (O1, `--dump-graph`): 21,97 MiB/frame a
  3200×1800 = solo lo store del drawable (depth memoryless, overlay fuso).

Flag di debug (Debug + validazione, bench 1, solo verifica funzionale, non
prestazioni): `--debug-async-compute` porta la CPU a ~72 ms/frame perché la
sonda ricalcola ogni frame sulla CPU il riferimento esatto (64K elementi ×
128 iterazioni, build Debug); con più submission per frame il GPU ms misura
solo l'ultima submission grafica. Il guadagno reale di F2.5/F2.6 si misura
in F5/F8, come previsto dal piano.

### F2 — residui chiusi dopo il merge (audit, 2026-09-29)

Branch `phase/f2-residues`. Correzioni di sincronizzazione tra frame
(`ImportPerFrame` e barriera di primo uso per le risorse importate
persistenti; il frame grafico N attende il lavoro async del frame N-1), queue
sync nel dump, documentazione. Il frame normale non cambia: 0 punti di
barriera (1 con `--capture`, invariato), quindi le tabelle sopra restano
valide. Verifiche nuove:

- **O7 lato CPU** (Release, bench 1): heap +3.608 blocchi dopo 600 frame e
  +3.651 dopo 6.000; con `--debug-graph-transients --debug-split-encoding`
  +2.083 / +2.265; con `--debug-async-compute` −200 / −633. Nessuna crescita
  per frame; allocazioni GPU 0 in tutti i casi.
- `leaks --atExit` con tutti i flag, `--switch-every 30 --resize-every 40`:
  **0 leak**.
- `--debug-split-encoding`: i 4 chunk di ogni frame girano sul main thread e
  sui 3 worker `phosphor-worker-0…2` (strumentazione temporanea, rimossa).
- Frame con UI + split + async ispezionato: overlay corretto nel command
  buffer di coda.
- Con `--debug-async-compute` la verifica esatta della sonda costa 27,6 ms di
  CPU per frame in Release (72 ms in Debug): costo della verifica, non del
  frame; PASS su 3.120 frame.

## F3 — pipeline: compilazione asincrona e archivi AOT

**2026-09-29** · branch `phase/f3` · M5 Max, macOS 27.2, Xcode 27.0 ·
Release, `--no-vsync --no-ui` salvo dove indicato. Strumento: `FrameTrace`
(`--frame-trace`, riga `SWITCH`): per ogni cambio bench le fasi
(waitIdle, setup, upload, GC, richieste pipeline, compilazione sul render
thread) e i 10 frame successivi confrontati con la soglia del bench di
arrivo, max(1,5 × p99, p99 + 0,5 ms) sui frame stazionari. Il frame del
cambio (caricamento sincrono, lavoro di F22) è riportato a parte; il
caricamento iniziale non è un cambio.

### Nessun hitch al cambio testbench

`--frames 1050 --switch-every 70` (14 cambi, tutti i bench due volte).

| Configurazione | Run | Hitch | Compilazione sul render thread | Chiamate al compilatore | Note |
|---|---|---|---|---|---|
| Archivio (default Release) | 3 | 0 / 0 / 0 | 0 ms | 0 (4 hit) | frame post-cambio peggiore 0,60–0,81 × soglia |
| Senza archivio, cache shader OS calda | 3 | 0 / 0 / 0 | 0 ms | 4 (~2 ms, dalla cache OS) | |
| Senza archivio, compilazioni **a freddo** (`--pipeline-salt` unico) | 6 | 1 / 1 / 0 / 0 / 0 / 0 | 0 ms | 4 (70–91 ms, max 48–69 ms) | i 2 frame segnalati non coincidono con eventi pipeline (vedi sotto) |
| **Controllo negativo** `--pipeline-sync`, a freddo | 2 | 1 / 1 | 29,1 ms / 0,5 ms | 4 | il cambio che richiede una variante la compila sul render thread → hitch |

Fasi del cambio (archivio, media/max ms): totale 18–25 / 55–110, di cui
waitIdle 10–17 / 50–110 (Many Lights: ~95 ms di GPU per frame in volo), setup
6–8 / 17–34, upload 0,8–1,4 / 1,7–3,0, GC 0,03 / 0,06, richieste pipeline
0,00 / 0,02. La compilazione non compare mai nel frame.

I due "hitch" a freddo sono frame con flag 0 (nessuno swap, nessun
fallback): 1,1 ms su Culling Viz (+3…+5 dopo il cambio) e 3,75 ms su PBR (+9,
dopo lo swap al frame +4). Il primo passaggio a PBR, dove la variante v1
compila a freddo in parallelo, ha CPU massima ≤ 0,16 ms in 5 run su 6
(0,26–0,34 ms con l'archivio). Picchi isolati di 5–46 ms compaiono anche in
stato stazionario, lontano dai cambi, **con l'archivio** e su `main` (28–46 ms
su Many Lights/Cornell; un 137 ms su Many Lights senza cambi non riprodotto in
16 coppie alternate `main`/F3, max ≤ 2,5 ms): rumore di sistema che a volte
cade nella finestra di 10 frame. Nota di metodo: in zsh `$RANDOM` nel primo
elemento di una pipeline gira in una subshell e ripete lo stesso valore; i
sali vanno passati espliciti, altrimenti la "compilazione a freddo" viene
servita dalla cache dell'OS.

### Avvio a freddo

`--bench 1 --frames 5`, 3 run per riga; cache shader dell'OS svuotata
spostando da parte `$(getconf DARWIN_USER_CACHE_DIR)com.apple.metal` e
ripristinandola.

| Configurazione | Primo frame dopo il lancio | Pipeline di avvio pronte | Chiamate al compilatore |
|---|---|---|---|
| Archivio, cache OS calda | 138–151 ms | 0,0 ms | **0** (2 hit) |
| Archivio, cache OS vuota | 147–155 ms | 5,5 ms | **0** (2 hit) |
| Senza archivio, cache OS calda | 136–147 ms | 0,0 ms | 2 (1,7–2,3 ms) |
| Senza archivio, cache OS vuota | 166–178 ms | 27–30 ms | 2 (79–85 ms) |

Run completo con archivio, UI, `--switch-every 20` e tutti i flag di debug
F2: 12 richieste, **12 hit, 0 compilazioni**. I primi due frame costano
16–28 ms di CPU in ogni configurazione: è `processEvents` (SDL/Cocoa alla
comparsa della finestra), non il rendering (`frame()` < 0,6 ms, misurato con
strumentazione temporanea).

### O7 e leak

- **Allocazioni GPU nei frame misurati: 0** in tutti i report (bench singoli,
  anche con i flag di debug; con `--switch-every` le allocazioni sono quelle
  dei cambi bench, 99 su `main` come su F3).
- **Heap CPU, 600 contro 6000 frame** (bench 1): senza flag +1974 / +1548
  blocchi; `--debug-graph-transients --debug-split-encoding` F3 +1057 / −43 e
  +1196 / +1174 (`main` +1080 / +3, +2054 / −47); `--debug-async-compute` F3
  +491 / −384, −393 (`main` +6 / −610, −477 / −594). Oscillazioni di qualche
  migliaio di blocchi in entrambe le build.
- **Crescita trovata solo sui run lunghi** (`--debug-async-compute`, 12000
  frame): F3 +35.509 blocchi, `main` **+69.240**: difetto preesistente da F0.
  Due istantanee `malloc_history -allByCount` a 4 minuti di distanza
  (`MallocStackLogging=lite`) mettono tutta la crescita in `processEvents` →
  SDL `Cocoa_PumpEvents` → `-[NSApplication nextEventMatchingMask:…]`: AppKit
  mette oggetti in autorelease e solo `frame()` aveva un pool. Con un pool
  attorno al pompaggio degli eventi: **+6.746 / +8.629** blocchi a 12000
  frame. Il residuo (~0,08 blocchi/frame nelle istantanee) sono continuazioni
  `libdispatch` allocate dentro IOGPU/QuartzCore/FramePacing (commit, attese
  sugli eventi, metriche) e le IOSurface del pool dei drawable (3
  allocazioni da 23 MB ricreate da `CAMetalLayer`): nessuna allocazione del
  motore. Resta da verificare che si stabilizzi su run ancora più lunghi.
- `leaks --atExit` con tutti i flag, `--switch-every 30 --resize-every 40`:
  **0 leak**.

### `bench_all` contro `main`

`main` (`9ed8448`) ricompilato in Release in un worktree temporaneo e
misurato subito prima di F3 (`4d61dd3`), stessa sessione, `tools/bench_all.sh
build/release 600 3`, alimentazione di rete.

`main`:

| # | Bench | Resolution | FPS | Frame ms (p99) | CPU ms (p99) | GPU ms (p99) | Wait ms (p99) |
|---|---|---|---|---|---|---|---|
| 1 | Torus Demo | 3200x1800 | 339 | 2.947 (10.998) | 0.079 (0.176) | 0.896 (3.564) | 2.867 (10.913) |
| 2 | PBR Material Grid | 3200x1800 | 349 | 2.865 (12.316) | 0.123 (0.223) | 0.56 (2.741) | 2.734 (12.138) |
| 3 | Stress Test (100K) | 3200x1800 | 199 | 5.017 (14.713) | 2.482 (4.128) | 2.857 (4.699) | 2.541 (12.565) |
| 4 | Scene Viewer (glTF) | 3200x1800 | 349 | 2.864 (10.968) | 0.099 (0.173) | 0.814 (2.68) | 2.77 (10.844) |
| 5 | Many Lights (1024) | 3200x1800 | 16 | 63.774 (142.23) | 0.112 (0.194) | 113.79 (171.081) | 63.453 (142.08) |
| 6 | Cornell Box (GI) | 3200x1800 | 327 | 3.054 (12.005) | 0.102 (0.234) | 1.047 (3.351) | 2.952 (11.893) |
| 7 | Culling Visualization | 3200x1800 | 307 | 3.26 (12.548) | 0.554 (1.042) | 1.842 (4.461) | 2.705 (12.081) |

`phase/f3`:

| # | Bench | Resolution | FPS | Frame ms (p99) | CPU ms (p99) | GPU ms (p99) | Wait ms (p99) |
|---|---|---|---|---|---|---|---|
| 1 | Torus Demo | 3200x1800 | 298 | 3.358 (12.291) | 0.112 (0.219) | 2.165 (5.879) | 3.237 (12.075) |
| 2 | PBR Material Grid | 3200x1800 | 314 | 3.184 (10.788) | 0.137 (0.234) | 1.702 (4.407) | 3.035 (10.568) |
| 3 | Stress Test (100K) | 3200x1800 | 218 | 4.583 (12.942) | 2.125 (3.492) | 3.59 (6.504) | 2.458 (10.718) |
| 4 | Scene Viewer (glTF) | 3200x1800 | 329 | 3.042 (11.838) | 0.109 (0.238) | 1.417 (4.255) | 2.911 (11.566) |
| 5 | Many Lights (1024) | 3200x1800 | 17 | 59.021 (133.326) | 0.126 (0.365) | 106.435 (158.967) | 58.894 (133.162) |
| 6 | Cornell Box (GI) | 3200x1800 | 240 | 4.166 (14.962) | 0.119 (0.221) | 1.248 (3.525) | 4.047 (14.836) |
| 7 | Culling Visualization | 3200x1800 | 226 | 4.416 (15.727) | 0.781 (1.111) | 2.915 (5.379) | 3.635 (14.776) |

Il pomeriggio il sistema era più rumoroso della mattina (`main` Torus GPU
0,90 ms contro 0,72 nella tabella F2) e le differenze GPU della tabella
(Torus 0,90 → 2,17 ms, Culling 1,84 → 2,92 ms) non si riproducono: GPU ms
senza vsync include la sovrapposizione dei frame in coda (`main` stesso
oscilla 1,38–2,03 ms su Torus in run consecutivi). Verifiche alternate:

- **GPU con vsync** (un frame per volta, 480 frame, 3 run per build,
  gpu ms media): Torus `main` 1,72–1,95 / F3 1,70–1,78; PBR 0,95–1,00 /
  0,65–0,94; Stress 4,53–4,55 / 4,09–4,43; Culling 4,09–4,34 / 4,13–4,18;
  Scene Viewer (0,20–1,11 / 0,82–2,92) e Cornell (1,53–2,61 / 1,10–2,00)
  rumorosi in entrambi i sensi. Nessuna regressione; le varianti
  specializzate non costano GPU in più.
- **CPU senza vsync** (4 coppie alternate): Culling `main` 0,677–0,719 /
  F3 0,682–0,704; Torus 0,116–0,128 / 0,101–0,134; Cornell 0,121–0,131 /
  0,114–0,128. Lo 0,554 → 0,781 della tabella era rumore.
- Stress Test CPU 2,48 → 2,13 ms nella tabella; con vsync 4,49–4,59 /
  4,55–4,64 (a clock bassi): invariato.
- Allocazioni GPU nei frame misurati: 0 in tutti i 42 report.

### F3 — residui chiusi dopo il merge (2026-09-29, branch `phase/f3-residues`)

- **Tutte le varianti controllate sui pixel** (`tools/variant_check.sh
  build/release`): 7 bench × 42 varianti forzate (`--force-variant`) contro
  la pipeline generica nella stessa modalità debug (`--debug-mode`): 252
  varianti compatibili entro 1 livello (al massimo 34 pixel diversi), 42
  incompatibili (modalità illuminata senza un tipo di luce che la scena usa)
  tutte diverse (controllo negativo). Cornell ha ora il pannello emissivo
  sotto il soffitto (il materiale 3 era "emissivo" solo nel commento): i
  bench usano 3 varianti (solo direzionale; solo puntiformi; puntiformi +
  emissivo); riferimento del bench 6 cambiato esattamente dei 12.590 pixel
  del pannello (anche nel percorso generico).
- **Heap CPU su run lunghi** (Release, bench 1): senza UI +11.791 / +9.647 /
  +9.996 blocchi a 6.000 / 30.000 / 60.000 frame; con UI +3.588 / +3.513;
  con `--debug-graph-transients --debug-split-encoding` +1.957 / +1.150;
  con `--debug-async-compute` +6.746 / +8.629 a 12.000 frame e +6.002 a
  24.000.
  Nessuna crescita con la durata: è il riempimento iniziale delle cache di
  sistema (continuazioni `libdispatch`, pool dei drawable), poi costante.
- Il test `pipelines script` fallisce se `shaders/pipelines.mtl4-json` non
  copre più tutte le varianti o le pipeline del motore (va rigenerato con
  `tools/harvest_pipelines.sh`); controllo negativo verificato.

## F4 — Osservabilità (chiusura, 2026-09-29)

M5 Max (Mac17,6), macOS 27.2, alimentazione di rete, Release, `--no-ui`.
Metodo e scoperte in [`opt-log.md`](opt-log.md) (voci F4).

### Baseline di fine fase (storico per commit)

`tools/perf_record.sh build/release 600 3` sul commit `606133f`; righe in
`docs/perf-history.csv` / `docs/perf-history-passes.csv`, tabelle da
`tools/perf_table.py latest`. "GPU pass-sum" = somma dei tempi esclusivi
delle unità temporizzate (F4.1); "GPU ms" = span del command buffer (limite
superiore: include la sovrapposizione dei frame, vedi Many Lights).

**2026-09-29T21:15:08Z** · commit `606133f` · Mac17,6 · Apple M5 Max · macOS 27.2 · AC · 600 frames x 3 runs, --no-ui

vsync on (mean ± sd across runs (CV%); p99 of the median run in parentheses)

| # | Bench | Resolution | Frame ms [p99] | CPU ms [p99] | GPU ms [p99] | GPU pass-sum ms | GPU allocs |
|---|---|---|---|---|---|---|---|
| 1 | Torus Demo | 3200x1800 | 8.347 ± 0.014 (0.2%) [10.306] | 0.36 ± 0.037 (10.2%) [0.588] | 2.18 ± 0.04 (1.8%) [2.692] | 2.167 ± 0.04 (1.9%) | 0 |
| 2 | PBR Material Grid | 3200x1800 | 8.371 ± 0.022 (0.3%) [11.316] | 0.368 ± 0.098 (26.6%) [0.687] | 1.189 ± 0.178 (15.0%) [2.309] | 1.177 ± 0.177 (15.0%) | 0 |
| 3 | Stress Test (100K) | 3200x1800 | 8.334 ± 0.002 (0.0%) [10.567] | 4.724 ± 0.012 (0.3%) [5.874] | 5.098 ± 0.054 (1.1%) [6.052] | 5.037 ± 0.071 (1.4%) | 0 |
| 4 | Scene Viewer (glTF) | 3200x1800 | 8.356 ± 0.041 (0.5%) [9.745] | 0.388 ± 0.076 (19.6%) [0.523] | 1.702 ± 0.081 (4.7%) [2.664] | 1.69 ± 0.078 (4.6%) | 0 |
| 5 | Many Lights (1024) | 3200x1800 | 57.324 ± 0.974 (1.7%) [120.744] | 0.15 ± 0.047 (31.0%) [0.186] | 104.954 ± 2.446 (2.3%) [165.982] | 63.353 ± 1.709 (2.7%) | 0 |
| 6 | Cornell Box (GI) | 3200x1800 | 8.333 ± 0 (0.0%) [9.72] | 0.236 ± 0.01 (4.3%) [0.495] | 0.824 ± 0.014 (1.7%) [1.34] | 0.807 ± 0.011 (1.3%) | 0 |
| 7 | Culling Visualization | 3200x1800 | 8.333 ± 0 (0.0%) [9.71] | 0.926 ± 0.04 (4.3%) [1.415] | 2.964 ± 0.144 (4.9%) [3.979] | 2.953 ± 0.143 (4.9%) | 0 |

vsync off (mean ± sd across runs (CV%); p99 of the median run in parentheses)

| # | Bench | Resolution | Frame ms [p99] | CPU ms [p99] | GPU ms [p99] | GPU pass-sum ms | GPU allocs |
|---|---|---|---|---|---|---|---|
| 1 | Torus Demo | 3200x1800 | 3.89 ± 0.244 (6.3%) [11.502] | 0.25 ± 0.006 (2.4%) [0.487] | 2.402 ± 0.397 (16.5%) [3.626] | 1.483 ± 0.23 (15.5%) | 0 |
| 2 | PBR Material Grid | 3200x1800 | 4.122 ± 0.147 (3.6%) [12.033] | 0.304 ± 0.04 (13.3%) [0.544] | 1.495 ± 0.053 (3.6%) [2.674] | 1.014 ± 0.03 (2.9%) | 0 |
| 3 | Stress Test (100K) | 3200x1800 | 4.212 ± 0.067 (1.6%) [10.759] | 2.394 ± 0.04 (1.7%) [4.134] | 2.879 ± 0.461 (16.0%) [5.759] | 2.33 ± 0.235 (10.1%) | 0 |
| 4 | Scene Viewer (glTF) | 3200x1800 | 4.181 ± 0.024 (0.6%) [9.674] | 0.178 ± 0.028 (15.7%) [0.416] | 2.115 ± 0.087 (4.1%) [3.11] | 1.375 ± 0.04 (2.9%) | 0 |
| 5 | Many Lights (1024) | 3200x1800 | 56.45 ± 0.306 (0.5%) [120.176] | 0.116 ± 0.002 (1.3%) [0.173] | 103.677 ± 0.74 (0.7%) [166.619] | 67.51 ± 0.42 (0.6%) | 0 |
| 6 | Cornell Box (GI) | 3200x1800 | 2.582 ± 0.104 (4.0%) [10.725] | 0.106 ± 0.002 (2.3%) [0.21] | 0.572 ± 0.015 (2.7%) [1.962] | 0.399 ± 0.008 (2.0%) | 0 |
| 7 | Culling Visualization | 3200x1800 | 3.127 ± 0.232 (7.4%) [11.699] | 0.772 ± 0.075 (9.7%) [1.145] | 1.824 ± 0.416 (22.8%) [5.24] | 1.357 ± 0.251 (18.5%) | 0 |


### Profilazione spenta contro `main`

`main` (`791fb36`) in un worktree Release accanto a `phase/f4`; per ogni bench
3 ripetizioni alternate main / F4 (timing acceso, default) / F4
`--no-gpu-timing`; CPU senza vsync (600 frame), GPU con vsync (600 frame;
Many Lights 120). Intervallo min–max (mediana).

| Bench | Config | Metric | main | F4 timing on | F4 timing off |
|---|---|---|---|---|---|
| 1 | novsync | CPU ms | 0.047–0.231 (0.111) | 0.115–0.202 (0.124) | 0.095–0.195 (0.103) |
| 1 | vsync | GPU ms | 1.560–1.684 (1.613) | 1.506–1.727 (1.659) | 1.554–1.587 (1.566) |
| 2 | novsync | CPU ms | 0.145–0.303 (0.299) | 0.305–0.329 (0.326) | 0.292–0.308 (0.296) |
| 2 | vsync | GPU ms | 0.574–0.588 (0.575) | 0.623–0.630 (0.624) | 0.576–0.820 (0.590) |
| 3 | novsync | CPU ms | 4.867–4.907 (4.896) | 4.439–4.867 (4.864) | 4.770–4.903 (4.883) |
| 3 | vsync | GPU ms | 5.227–5.338 (5.321) | 5.315–5.662 (5.383) | 5.390–5.423 (5.393) |
| 4 | novsync | CPU ms | 0.141–0.198 (0.194) | 0.149–0.243 (0.231) | 0.136–0.283 (0.270) |
| 4 | vsync | GPU ms | 1.161–1.465 (1.397) | 1.140–1.333 (1.142) | 1.081–1.195 (1.084) |
| 5 | novsync | CPU ms | 0.114–0.140 (0.128) | 0.126–0.632 (0.132) | 0.096–0.124 (0.110) |
| 5 | vsync | GPU ms | 92.613–96.337 (94.897) | 94.155–102.437 (94.667) | 93.845–105.994 (93.929) |
| 6 | novsync | CPU ms | 0.127–0.164 (0.159) | 0.157–0.171 (0.168) | 0.119–0.163 (0.162) |
| 6 | vsync | GPU ms | 0.875–1.292 (1.077) | 1.207–1.322 (1.270) | 1.107–1.335 (1.194) |
| 7 | novsync | CPU ms | 0.495–0.751 (0.687) | 0.695–0.823 (0.794) | 0.712–0.775 (0.755) |
| 7 | vsync | GPU ms | 3.303–3.567 (3.464) | 3.431–3.458 (3.455) | 3.380–3.441 (3.395) |

- **Timing spento** = `main` entro il rumore. Righe sospette ricontrollate
  con 6 coppie alternate `main` / F4 spento (CPU senza vsync): Culling
  0,659–1,03 / 0,602–0,964 (F4 più basso in 5 coppie su 6), Scene Viewer
  0,165–0,216 / 0,151–0,229.
- **Timing acceso** (default): +0,01–0,03 ms di CPU e fino a +0,05 ms di
  GPU sulle scene leggere (PBR 0,624 contro 0,575–0,590): encoder anchor con
  barriera, un timestamp per unità, risoluzione CPU. Non misurabile su
  Stress Test e Many Lights.
- Allocazioni GPU nei frame misurati: **0** in tutti i 126 run.
- Pixel: `tools/visual_check.sh` 0 pixel diversi e 0 messaggi con timing
  acceso, spento, unfused, seriale, tutti i flag F2, costo noto.

### Costi dichiarati con la profilazione accesa

| Strumento | Costo misurato |
|---|---|
| Timestamp per pass (default) | CPU +0,01–0,03 ms, GPU ≤ +0,05 ms (scene leggere) |
| Tracy (`PHOSPHOR_TRACY=ON`, on demand) | Stress Test CPU 2,21–2,30 ms senza client, 2,21–2,26 collegato, contro 2,26–2,37: non misurabile |
| Layer di cattura (`--gpu-capture`, archivio disattivato) | CPU invariata (2,21–2,29 contro 2,25–2,31), GPU ≤ +0,1 ms |
| Cattura di un frame | 58–80 ms; Stress Test 559 MB di documento |
| Overlay (per pass, `--no-vsync --gpu-timing-serial`, p50) | Stress Test: overdraw 0,70 + composizione 0,08; luci 0,74 + 0,08; costo per tile 0,72 + 1,20 + 0,05 + 0,09 ms. Many Lights: overdraw 0,13 + 0,09; luci 21,9 + 0,11 (ripete il ciclo sulle 1024 luci); costo per tile 21,6 + 0,07 + 0,05 + 0,09 ms |

### Controllo negativo e coerenza

- Pass di costo noto (`--debug-gpu-cost N --no-vsync --gpu-timing-serial`,
  p50, 2 run): 2,92 / 6,11 / 11,81 ms per 4000 / 8000 / 16000 iterazioni
  (lineare, ~0,74 ms per 1000), forward 0,216–0,218 ms. Meccanismo rotto
  apposta: il forward ingloba il pass noto (9,5 / 7,5 / 14,7 ms).
- Somma delle unità contro GPU ms del command buffer (vsync): Torus 2,513 /
  2,522, Stress Test 4,463 / 4,510; Many Lights seriale 54,316 / 54,324.
- Tracy: media delle zone GPU = report (4,9541 ms, 300 frame).

### O7 e leak

- Heap CPU (bench 1, timing acceso): +2635 / −286 / +1455 blocchi e
  +178 / +71 / +523 KB a 600 / 6000 / 30000 frame (i buffer di misura, 12 B
  per frame; `main` +2495 blocchi, +138 KB a 30000). Prima della correzione
  del timestamp di commit: +1,72 MB a 30000 (driver, vedi opt-log).
- Tracy on demand senza client: footprint 955 → 957 MB in 50 s (build
  normale 949 → 951).
- `leaks --atExit` con tutti i flag, cambio bench, resize e overlay: **0
  leak**. Con `--gpu-capture`: 10 leak (784 B) nel framework di cattura di
  Apple anche senza catture, +2 per cattura.

## OPT-0 — Caratterizzazione del SoC (chiusura, 2026-09-30)

OPT-0 aggiunge la suite `bench/soc`, il modello di costo e il roofline; l'unica
modifica al motore è il campo `work` per pass nel report (schema v3, dati CPU
calcolati a fine misura). Verifica "motore invariato":

- `ctest` verde (macOS e Linux in container: build, test, `soc_model`);
  `metal_syntax_check` verde in un container x86_64 (su Linux arm64 fallisce
  il controllo d'architettura di metal-cpp, preesistente); `visual_check`
  0 pixel diversi e 0 messaggi sui 7 bench.
- `bench_all --stats` A/B/A (Release, `main` = 8d0855f in un worktree,
  600 frame × 3 run, `--no-vsync --no-ui`, a batteria):

| # | Bench | Frame ms main / branch / main | CPU ms main / branch / main | GPU ms main / branch / main |
|---|---|---|---|---|
| 1 | Torus Demo | 10.09 / 11.56 / 11.31 | 0.209 / 0.285 / 0.296 | 0.976 / 0.972 / 0.950 |
| 2 | PBR Material Grid | 11.03 / 11.25 / 11.00 | 0.247 / 0.283 / 0.316 | 0.484 / 0.506 / 0.498 |
| 3 | Stress Test (100K) | 11.46 / 11.39 / 11.47 | 4.928 / 4.426 / 5.041 | 5.252 / 5.416 / 5.177 |
| 4 | Scene Viewer (glTF) | 11.46 / 11.44 / 11.33 | 0.228 / 0.282 / 0.291 | 0.756 / 0.777 / 0.772 |
| 5 | Many Lights (1024) | 54.45 / 54.28 / 53.81 | 0.127 / 0.197 / 0.119 | 94.439 / 93.996 / 92.834 |
| 6 | Cornell Box (GI) | 11.33 / 11.36 / 11.37 | 0.289 / 0.285 / 0.295 | 0.587 / 0.584 / 0.600 |
| 7 | Culling Visualization | 11.68 / 11.63 / 11.59 | 0.930 / 0.883 / 0.914 | 2.285 / 2.120 / 2.181 |

  L'unica riga sospetta (CPU di Many Lights 0,197 ms sul branch contro
  0,127/0,119) non si riproduce in 4 run singoli alternati da 600 frame:
  main 0,134–0,152 ms, branch 0,135–0,164 ms. Frame e GPU entro il rumore su
  tutti i bench. Il frame a ~11 ms anche senza vsync è lo stesso su `main`
  (attesa del drawable).

Numeri del SoC, modello e roofline: [`soc-model.md`](soc-model.md),
[`img/roofline-m5max.md`](img/roofline-m5max.md); scoperte e soglie in
[`opt-log.md`](opt-log.md) (sezioni OPT-0).

## OPT-1 — Memoria, grafo e banda (chiusura, 2026-10-01)

OPT-1 si misura su **scenari di grafo** (`--graph-scenario N`: deferred,
forward+, catena di post, compute asincrono; pass sintetici di lavoro e byte
noti, immagini deterministiche) perché il grafo del motore ha 1–2 pass.
Piani offline in `shaders/graph-plans.json` scelti **per misura**
(`tools/graph_opt --top` + `tools/graph_select.py`); uscita con
`tools/graph_scenarios.sh` (M5 Max, Release, alimentazione, macchina quieta,
`--no-vsync --no-ui`, 3 giri a ordine ruotato × 600 frame; `off` = compilatore
di fine F4, `greedy` = politiche OPT-1 senza piano, `plan` = piano adottato):

| Scenario | Modo | Frame GPU p50 ms (CV) | Δ frame | DRAM MiB (Δ) | Heap MiB (Δ) | Render pass | Memoryless | Barriere | Immagine | Validazione |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 deferred | off | 2,700 (0,3%) | — | 609,8 | 167,0 | 8 | 0 | 36 | rif. | 0 |
| | greedy | 2,699 (0,0%) | −0,0% | 609,8 (0) | 167,0 (0) | 8 | 0 | 36 | 0 px | 0 |
| | **plan** | **2,473** (0,1%) | **−8,4%** | 609,8 (0) | 167,0 (0) | 8 | 0 | 41 | 0 px | 0 |
| 1 forward+ | off | 4,005 (0,0%) | — | 502,3 | 106,1 | 7 | 0 | 23 | rif. | 0 |
| | greedy | 4,006 (0,1%) | +0,0% | 502,3 (0) | 106,1 (0) | 7 | 0 | 23 | 0 px | 0 |
| | **plan** | **3,865** (0,4%) | **−3,5%** | 502,3 (0) | 106,1 (0) | 7 | 0 | 26 | 0 px | 0 |
| 2 post | off | 3,048 (0,1%) | — | 568,3 | 93,3 | 4 | 0 | 70 | rif. | 0 |
| | greedy | 3,049 (0,0%) | +0,0% | 568,3 (0) | 93,3 (0) | 4 | 0 | 70 | 0 px | 0 |
| | **plan** | 3,033 (0,1%) | −0,5% | **547,2 (−3,7%)** | **85,9 (−8,0%)** | 4 | 0 | 67 | 0 px | 0 |
| 3 async | off | 3,456 (0,0%) | — | 538,8 | 161,4 | 8 | 0 | 12 | rif. | 0 |
| | greedy | 3,453 (0,1%) | −0,1% | 538,8 (0) | 161,4 (0) | 8 | 0 | 12 | 0 px | 0 |
| | **plan** | **3,377** (0,2%) | **−2,3%** | **454,4 (−15,7%)** | **117,5 (−27,2%)** | 7 | 3 | 11 | 0 px | 0 |

(DRAM stimata dal grafo con la cattura del drawable inclusa; heap = memoria
di picco dei transitori.) Attribuzione (scenario 0/1, stessi ordini dei
piani): solo l'ordine con le barriere di fine F4 −3,5% / −2,1%; con le
barriere minime OPT-1.4 −8,4% / −3,6%; le barriere minime con l'ordine
greedy 0%. Obiettivo ROADMAP (−25% byte, −20% picco) raggiunto solo per il
picco dello scenario 3; motivi in [`opt-log.md`](opt-log.md) ("OPT-1 —
Risultati"). Criterio di adozione (≥ −3% frame) soddisfatto sugli scenari 0
e 1 su M5 Max; **T0 non disponibile** (O12).

**Motore invariato** (default `--graph-opt off`):
- `ctest` verde; `visual_check` 0 pixel e 0 messaggi sui 7 bench con i flag
  F2 (nessuno, `--debug-graph-transients`, `--debug-split-encoding`,
  `--debug-async-compute`, `--gpu-timing-unfused`, i tre debug insieme) e con
  `--graph-opt greedy`/`plan` (anche insieme ai tre debug);
  `--switch-every 20 --resize-every 45` con UI sotto validazione in `off` e
  `greedy`: 0 messaggi, 7 compilazioni; scenari con piano + UI + resize ogni
  30 frame: 0 messaggi, piano applicato a ogni compilazione.
- `bench_all --stats` A/B/A (Release, `main` = 98bace4 in un worktree,
  600 frame × 3 run, `--no-vsync --no-ui`, alimentazione):

| # | Bench | Frame ms main / branch / main | CPU ms main / branch / main | GPU ms main / branch / main |
|---|---|---|---|---|
| 1 | Torus Demo | 2,37 / 2,48 / 2,33 | 0,104 / 0,140 / 0,116 | 0,776 / 0,968 / 0,964 |
| 2 | PBR Material Grid | 2,37 / 2,40 / 2,42 | 0,141 / 0,134 / 0,142 | 0,549 / 0,554 / 0,558 |
| 3 | Stress Test (100K) | 3,23 / 3,14 / 3,35 | 1,966 / 1,960 / 1,994 | 1,794 / 1,793 / 1,800 |
| 4 | Scene Viewer (glTF) | 2,36 / 2,42 / 2,31 | 0,115 / 0,112 / 0,112 | 0,743 / 0,830 / 0,757 |
| 5 | Many Lights (1024) | 54,92 / 50,79 / 50,64 | 0,117 / 0,117 / 0,114 | 100,13 / 93,13 / 92,05 |
| 6 | Cornell Box (GI) | 2,37 / 2,50 / 2,38 | 0,115 / 0,114 / 0,113 | 0,635 / 0,644 / 0,626 |
| 7 | Culling Visualization | 2,80 / 2,85 / 2,67 | 0,819 / 0,842 / 0,837 | 1,162 / 1,315 / 1,212 |

  Righe sospette (Torus CPU, Culling GPU) ripetute con 5 coppie di run
  singoli alternati: Culling GPU mediana 1,218 main / 1,195 branch, Torus
  0,999 / 1,019, span 1,151/1,159 e 1,014/1,015, CPU entro ±2%: rumore (le
  medie tra run hanno CV 4–14%; pass < 1 ms senza clock saturi, OPT-0).
- O7: `GPU allocations 0` nei frame misurati (testbench e scenari);
  heap CPU a 600/6000 frame identico a `main` (bench 1: main +2701/+3619
  blocchi, branch +2686/+3615); negli scenari i byte crescono con unità ×
  frame (buffer dei campioni della misura). `leaks --atExit` 0 con i tre
  flag di debug + `greedy`, con gli scenari 0 (3 viste), 2 e 3 con piano.

## F5 — GPU scene persistente e submission guidata dalla GPU (chiusura, 2026-10-01)

M5 Max, macOS 27.2, Release, 3200×1800, alimentazione, `caffeinate -d`.
**Condizioni**: durante le misure finali la macchina non era quieta (altri
processi dell'utente: Codex Computer Use, un emulatore Android, WindowServer
al 50–60% di CPU): i tempi sono più rumorosi delle fasi precedenti (frame
dei bench piccoli ~3,2–4,2 ms contro ~2,4 ms in OPT-1) e i p99 sono un limite
superiore. **T0 non disponibile** (O12).

### Bench 8 "1M Instances (dynamic)", `--gpu-driven on` (default)

1M istanze in moto (moto procedurale GPU, 1% aggiornato dalla CPU ogni frame
= 10.000 record, 100K satelliti a profondità ≤ 3), 693.677 visibili dopo il
frustum culling, 24 bucket. 600 frame + 120 di riscaldamento, 3 run:

| Misura | run 1 / 2 / 3 | CV |
|---|---|---|
| Frame p50 (p99), `--no-vsync` | 5,94 (15,10) / 5,85 (14,14) / 5,99 (15,01) ms | 1,2% (3,6%) |
| CPU p50 (p99) | 2,03 (3,65) / 2,06 (3,72) / 2,01 (3,77) ms | 1,4% (1,6%) |
| GPU p50 (p99), span del command buffer | 7,55 (11,23) / 7,62 (11,47) / 7,36 (11,07) ms | 1,8% (1,8%) |
| Somma dei pass GPU p50 (p99) | 5,53 (7,95) / 5,54 (7,83) / 5,56 (7,26) ms | 0,3% (4,8%) |
| Con vsync (120 Hz) | 120,0 fps, frame p99 9,48 ms, max < 10,7 ms | — |

Comandi CPU della scena 66 per frame (min = max); upload 0,96 MB/frame
(10.000 record × 96 B + costanti e luci); 0 allocazioni GPU; fasi CPU p50:
simulazione 0,35 ms (il bench aggiorna il suo 1%), sync dello store 1,44 ms,
prepare 0,02, encoding del grafo 0,07, submit 0,04. Pass GPU (frame
serializzati, p50 / p99): Scene update 0,005 / 0,034 ms, Scene transforms
0,40 / 0,76, Instance cull 0,24 / 0,58, Draw build 0,009 / 0,079, Forward
4,66 / 5,86.

Percorso CPU di prima (spike S1, `main`, 1M cubi): CPU 17,7 ms a scena ferma,
30,2 ms con tutte le istanze in moto, 152,6 MiB caricati per frame.

### O8: comandi CPU costanti

Bench 8, comandi CPU della scena per frame (min = max in ogni run):

| N istanze | K = 8 (24 bucket) | K = 64 (192) | K = 1024 (1.858–3.072) |
|---|---|---|---|
| on, 10K / 100K / 1M | 90 / 90 / 90 | 90 / 90 / 90 | 90 / 90 / 90 |
| off, 10K / 100K / 1M | 97 / 97 / 97 | 265 / 265 / 265 | 1.931 / 3.139 / 3.145 |

(Misurato prima di codificare solo i livelli della gerarchia presenti: oggi
on = 66 nel bench 8, 38 sui bench senza gerarchia, sempre indipendente da N.)
Controllo negativo: `off` cresce con i bucket.

### Byte di delta proporzionali ai cambi

Bench 8, `--dynamic-cpu P` (on): 0% → 1,4 KiB/frame (costanti e luci; sync
0,003 ms, CPU del frame 0,10 ms), 0,1% → 1.000 record, +94 KiB; 1% → 10.000,
+937 KiB; 10% → 100.000, +9,2 MiB (96 B per record); 100% → copie intere
(1M istanze + nodi + moto, 113 MiB). Bench 3, 4, 7 (statici): 1,1 KiB/frame,
0 record. `--churn 1000` (1.000 spawn + 1.000 despawn per frame): 14.010
record, 1,3 MiB/frame, 0 cambi di struttura, comandi CPU costanti.

### Motore invariato (bench 1–7)

`bench_all --stats` A/B/A (600 frame × 3 run, `--no-vsync --no-ui`; frame ms
p50; CPU e GPU ms p50; macchina non quieta):

| # | Bench | Frame main / off / on / main | CPU main / off / on / main | GPU main / off / on / main |
|---|---|---|---|---|
| 1 | Torus Demo | 4,19 / 3,85 / 3,69 / 5,84 | 0,158 / 0,184 / 0,169 / 0,155 | 1,59 / 1,49 / 1,52 / 1,42 |
| 2 | PBR Material Grid | 3,24 / 3,23 / 3,56 / 2,81 | 0,146 / 0,172 / 0,252 / 0,132 | 0,87 / 0,95 / 1,03 / 0,50 |
| 3 | Stress Test (100K) | 4,22 / 4,25 / 4,35 / 4,24 | **1,955 / 0,178 / 0,263 / 1,963** | 2,96 / 4,32 / 3,30 / 3,98 |
| 4 | Scene Viewer (glTF) | 3,36 / 3,92 / 4,03 / 3,26 | 0,125 / 0,195 / 0,210 / 0,064 | 1,10 / 1,39 / 1,39 / 0,78 |
| 5 | Many Lights (1024) | 56,3 / 54,9 / 59,4 / 54,8 | 0,128 / 0,180 / 0,332 / 0,131 | 103,1 / 104,6 / 109,1 / 103,7 |
| 6 | Cornell Box (GI) | 3,51 / 3,63 / 5,12 / 4,15 | 0,152 / 0,195 / 0,169 / 0,143 | 1,11 / 1,22 / 1,91 / 1,18 |
| 7 | Culling Visualization | 4,49 / 4,26 / 4,24 / 4,18 | **0,829 / 0,194 / 0,260 / 0,727** | 2,09 / 2,15 / 3,63 / 2,63 |

- CPU: Stress Test −87/−91%, Culling Viz −73/−65%; i bench piccoli +0,02–0,12
  ms (passi della scena e store). GPU senza vsync: span sovrapposti, rumore
  ±50% tra le due run di `main`.
- GPU per pass (frame serializzati, 2 run alternate, prima delle ultime
  ottimizzazioni): costo fisso dei pass della scena ~0,07 ms (off) / 0,15 ms
  (on) per frame, poi ridotto a ~0,02 / 0,08 ms (passi della gerarchia
  solo se presenti, nessun reset dell'ICB); il Forward dello Stress Test
  sembrava +0,9 ms (2,8 contro 1,83 ms) ma è un artefatto DVFS: con 2 ms di
  lavoro CPU per frame, come `main`, scende a 1,77 ms; con vsync main e F5
  danno 4,9–5,3 ms entrambe (`opt-log.md`, "F5 — Scoperte dell'integrazione").
- O7: 0 allocazioni GPU nei frame misurati su tutti i bench, anche con
  `--churn 1000`/`10000`; heap CPU del bench 8 con churn piatto con
  `--no-gpu-timing` (+13,5 KB a 600 frame, +11,2 KB a 6000); con i timestamp
  lo storage delle misure per pass cresce ~30 B/frame (anche su `main`,
  ~9 B/frame). `leaks --atExit` 0 (switch di tutti gli 8 bench, on con
  `--debug-graph-transients --debug-async-compute`, off con
  `--debug-split-encoding`).
- Correttezza: `visual_check` (API + shader validation) off e on, senza flag
  e con `--debug-graph-transients`, `--debug-split-encoding`,
  `--debug-async-compute` e tutti e tre: 8/8 bench, 0 pixel, 0 messaggi
  (riferimenti F5 dal modo off; bench 2–7 = `main`, bench 1 differisce di 9
  pixel ±1 per il flag ICB della pipeline, provato); 10 run identiche per
  bench; `--debug-gpu-scene` PASS su 8 bench off/on e con soglie di culling,
  ogni controllo negativo FAIL; `--switch-every 20 --resize-every 45` con UI
  sotto validazione: 0 messaggi; `archive_check` (riferimenti Release),
  `variant_check` (284 varianti compatibili, 52 incompatibili), 
  `hot_reload_check` verdi; `hitch_check` intermittente anche su `main` per
  i picchi del pompaggio eventi SDL/Cocoa (macchina non quieta, vedi
  opt-log).

## F6 — Mesh shader e culling a due fasi (2026-10-02, branch `phase/f6`)

### Preset congelato del gate (dichiarato prima della misura)

Preset `culling-viz-f6-1920x1080`, fissato prima delle misure del gate e non
modificato dopo:

- scena: bench 7 `--culling-script` (edifici suddivisi 12×12 per faccia,
  1728 triangoli, 10 000 edifici + piano + muro + sfera; loop di 20 s con
  muro che scompare/ricompare, 3 tagli di camera, salita, pan 360°, sfera a
  150 unità/s, churn 20 edifici ogni 0,25 s nella stessa cella); seed fissi
  nel codice (42 per le altezze, xorshift `0x9E3779B97F4A7C15` per il churn);
- risoluzione interna = output 1920×1080 (`--resolution 1920x1080`, drawable
  verificato all'avvio), scala 1, niente DRS né interpolazione;
- `--geometry-path mesh --meshlet-cull two-phase --hiz-path auto` (compute
  SIMD-group, scelta S3), cook `standard-64v124t`, `--fixed-timestep`,
  `--no-ui`, `--warmup 120 --frames 1200` (un loop intero), vsync on (60 fps
  reali: il display è a 120 Hz, frame presentati realmente renderizzati);
- 3 repliche, macchina quieta (un solo processo GPU), alimentazione AC.
  Riportati anche: vsync off (costi CPU/GPU), fallback `--force-family
  apple9` (stesso preset), backend `--hiz-path sampler` (Apple10) e il
  percorso indexed F5 sullo stesso preset come riferimento.

### Gate: risultati (preset congelato, M5 Max, 3 repliche per configurazione)

Stato della macchina dichiarato: **non quieta** (emulatore Android dalle
12:17, sessione Codex Computer Use con registrazione dello schermo per
tutta la giornata, carico crescente nel pomeriggio). Tre serie, tutte con
il preset sopra; fps = frame realmente renderizzati e presentati.

| Serie (ora, codice) | Configurazione | fps | frame p95 ms | p99 | CPU ms | GPU pass sum ms |
|---|---|---|---|---|---|---|
| 1 (14:05, 0734cdc) | mesh two-phase, compute | 120,0 ×3 | 9,07 / 9,24 / 9,90 | 9,38–10,99 | 0,35–0,39 | 2,55–3,21 |
| 1 | `--force-family apple9` | 120,0 ×3 | 9,09 / 9,23 / 9,68 | 9,39–11,14 | 0,35–0,37 | 2,74–3,10 |
| 1 | `--hiz-path sampler` | 119,9–120,0 | 9,10 / 9,13 / 9,55 | 9,41–10,58 | 0,35–0,37 | 3,03–3,19 |
| 1 | indexed F5 (riferimento) | 119,9–120,0 | 9,01 / 9,08 / 10,03 | 9,26–11,19 | 0,28–0,32 | 3,84–4,68 |
| 1 | mesh, vsync off | 255–297 | 10,5–11,8 | 12,7–15,1 | 0,24–0,26 | 1,12–1,35 |
| 2 (`f6_check --perf`, 1d727ec) | nativo / apple9 / sampler | – | 10,48–12,46 (9 run) | – | – | – |
| 3 (14:50, HEAD f3505b3) | mesh two-phase, compute | 118,7 / 117,6 / 86,4 | 12,41 / 13,07 / 16,03 | 14,0–16,9 | 0,27–0,29 | 1,66–2,25 |
| 3 | `--force-family apple9` | 119,1 / 117,3 / 86,9 | 12,07 / 13,11 / 16,28 | 13,7–16,9 | 0,27–0,28 | 1,70–2,06 |
| 3 | `--hiz-path sampler` | 118,8 / 115,9 / 86,8 | 11,12 / 13,53 / 16,52 | 14,0–17,2 | 0,28 | 1,71–2,20 |
| 3 | indexed F5 (riferimento) | 119,1 / 112,4 / 88,1 | 12,08 / 13,62 / 16,18 | 13,8–16,9 | 0,23 | 3,29–3,78 |
| 3 | mesh, vsync off | 199–212 | 13,9–14,4 | 16,5–18,2 | 0,20 | 1,33–1,43 |

- **Gate locale superato** in tutte le esecuzioni mesh (27 su 27 con p95 ≤
  16,67 ms), nativo, fallback Apple9 e sampler Apple10; 0 allocazioni GPU nei
  frame misurati, blocchi dell'heap CPU piatti, 0 overflow. Target T0 fisico:
  `EXTERNAL_VALIDATION_PENDING`; il fallback Apple9 è stato eseguito sul M5
  (percorso software, non una misura M3).
- Nella serie 3 la terza replica di **tutte** le configurazioni, indexed
  compreso, scende a ~87 fps con p95 ~16,0–16,5 ms mentre CPU (0,28 ms) e GPU
  (1,7 ms) del motore restano bassi: il limite è la presentazione con il
  compositore carico (WindowServer al 76% per la registrazione dello schermo
  di un altro agente). Il margine pulito è stato rimisurato in serata
  (serie 4 sotto).

#### Serie 4 (21:18, HEAD 0c097c4, macchina più libera)

Emulatore Android chiuso; restavano l'app ChatGPT/Codex (renderer al
~125% + ~100% di CPU, non chiudibili) e la GPU a riposo con picchi
intermittenti al ~30% (campioni `ioreg` `Device Utilization %` prima della
misura); alimentazione AC, `powermode 2`, nessun avviso termico.  Stesso
preset, 3 repliche per configurazione in ordine ruotato:

| Configurazione | fps | frame p95 ms | p99 | CPU ms | GPU pass sum ms | alloc |
|---|---|---|---|---|---|---|
| mesh two-phase, compute | 120,0 ×3 | 8,51 / 8,52 / 8,52 | 8,62–8,64 | 0,25–0,29 | 2,44–2,52 | 0 |
| `--force-family apple9` | 120,0 ×3 | 8,51 / 8,52 / 8,53 | 8,62–8,64 | 0,25–0,28 | 2,36–2,53 | 0 |
| `--hiz-path sampler` | 120,0 / 120,0 / 119,8 | 8,49 / 8,50 / 8,52 | 8,61–8,63 | 0,25–0,27 | 2,46–2,68 | 0 |
| indexed F5 (riferimento) | 120,0 ×3 | 8,49 / 8,49 / 8,50 | 8,54–8,58 | 0,21–0,23 | 4,74–4,88 | 0 |
| mesh, vsync off | 80,0 ×3 | 16,49–16,53 | 16,63–16,69 | 0,27–0,28 | 2,48–2,56 | 0 |

- **Gate superato con margine pulito**: 120 fps reali (il display a 120 Hz
  presenta ogni frame), p95 8,49–8,53 ms in tutte le 12 esecuzioni con vsync,
  0 overflow, 0 allocazioni GPU.  Le serie 1–3 restano valide come esito del
  gate, la 4 è quella che misura il margine.
- **Vsync off limitato dalla presentazione**: 80,0 fps fissi con attesa del
  drawable 12,2 ms in media mentre CPU (0,27 ms) e GPU (2,5 ms) sono minimi;
  il controllo indexed senza vsync dà lo stesso 80,0 fps (attesa 12,3 ms), e
  il bench 3 senza vsync 88–90 fps: è il compositore in questa finestra
  (al mattino 255–297 fps), non il motore.  Con la presentazione limitata la
  GPU scala le frequenze (DVFS): i tempi GPU senza vsync di questa serata
  non sono confrontabili con quelli del mattino (vedi S2 in `opt-log.md`).
- Costo del motore sul preset (serie 1, vsync off): GPU pass sum 1,12–1,35 ms
  contro 2,07 ms dell'indexed sulla stessa scena senza vsync (S2: −39%), CPU
  0,24–0,26 ms per frame; comandi CPU costanti (109 per frame, O8).
- Spike S1–S4, scelte e misure di S2 per scena: `opt-log.md`, "F6 — Spike".


## F7/F8 — frame integrato e checkpoint M5 (2026-10-03)

Codice `3231364`, runner `0fc5fa3`, PR #14. M5 Max 128 GB, macOS 27.2
(26B5091g), Metal 32023.921, alimentazione AC al check iniziale. Release,
1920×1080, 120 warmup +600 frame, tre repliche con ordine ruotato, offscreen,
no UI/vsync/validation. Sponza pinned e camera deterministica; Cornell e
Many Lights procedurali. Mediana dei tempi medi; p95 della replica mediana.

| Caso | Frame medio ms | Intervallo repliche ms | p95 ms | Device allocato finale MiB |
|---|---:|---:|---:|---:|
| f7-forward | 0.3081 | 0.3077–0.3084 | 0.3482 | 897.50 |
| f7-generic | 0.6036 | 0.6036–0.6042 | 0.7142 | 1038.98 |
| f7-binned | 0.6298 | 0.6284–0.6301 | 0.7430 | 1038.98 |
| f8-native | 0.6431 | 0.6414–0.6436 | 0.7499 | 1038.98 |
| f8-temporal | 2.1612 | 2.1561–2.1692 | 2.3165 | 1204.64 |
| f8-binned | 2.1551 | 2.1538–2.2080 | 2.3298 | 1204.64 |
| f8-frustum | 2.1569 | 2.1522–2.1620 | 2.3319 | 1204.64 |
| f8-tile | 2.1535 | 2.1534–2.1575 | 2.3118 | 1196.55 |
| f8-cornell | 2.0829 | 2.0805–2.0835 | 2.3190 | 921.81 |
| f8-adaptive-cornell | 2.0890 | 2.0831–2.0955 | 2.1485 | 921.81 |
| f8-adaptive-sponza | 2.2097 | 2.1993–2.2100 | 2.4952 | 1204.64 |
| f8-lights | 11.4104 | 11.3947–11.5602 | 11.6591 | 921.81 |
| f8-binned-lights | 11.8327 | 11.3640–12.2034 | 12.2165 | 921.81 |

F7 generic include guide e intermedi che il forward semplice non produce:
non è un confronto a costo funzionale identico e il V-buffer non è più veloce
su questo carico. F8 temporal usa input 75%; native usa input 100%.
I tempi offscreen non sono FPS presentati; il GPU span include l'overlap.
Tutte le 39 prove hanno zero allocazioni GpuMemory, zero rebuild di command
buffer nel periodo misurato, zero failure e zero compilazioni sul render thread.
I contatori non includono le allocazioni/compilazioni interne al framework.

F6: batteria completa con immagini esatte e gate presentato 1080p su native,
Apple9 forzata e sampler, tre repliche: p95 9,1945–9,2582 ms, 0 allocazioni
tracciate. Ripetizione di regressione dopo il return FP32: pass.
435 test/1.773.613 assert; 336 varianti (284 compatibili, 52 negativi),
archivio full/partial/stale/foreign-arch/missing e hot reload passano.

Qualità: 480 frame, riferimento HDR 4×, Torus 34,85 dB e Sponza 30,16 dB;
clip esposizione/DRS/due viste e negativi temporali registrati. 576 campioni
GPU delle curve colore: errore massimo 0,00000213 contro riferimento double.
Sponza: bias neutro 29,80 dB, bias da scala 30,16 dB, sharpening 0,5 30,09 dB.

Dati/condizioni: [JSON](results/F7-F8-M5Max-2026-10-03.json),
[consegna e limiti](F7_F8_HANDOFF.md), `build/acceptance-f7-f8-*`.
Nessun contatore DRAM/energia o risultato T0 inventato. Il vecchio exit F6
non attribuito rimane distinto dai difetti locali riprodotti e corretti.

**Residuo finale:** il controllo di lifetime MetalFX è riprodotto con un
programma di sole API pubbliche (640×360, senza renderer o submission).
Rimane una zeroing-weak reference viva dopo il rilascio. Native: 0 leak.
F8.4 resta aperta; questi risultati prestazionali non dichiarano chiuso quel
gate. [Riproduttore](../bench/f8_spike/README.md).

## 2026-10-03 — F8.4 isolated lifetime (M5 Max, PR #15)

Standard MetalFX algorithm preserved in a worker process per view/extent.
Three rotated 1080p Release replicas, 120 warmup +600 measured, input 75%,
offscreen/no UI/no validation: median mean direct → isolated Sponza
2.1503 → 2.1851 ms (+1.62%); 1024 lights 12.0212 → 13.1646 ms (+9.51%);
two views 1.2743 → 1.9189 ms (+50.58%). Isolated p95 respectively
2.4530/14.3532/2.2582 ms. Zero steady GpuMemory allocations (parent+workers).
20,000 measured frames +240 warmup: mean 2.1725, p95 2.4572, p99 2.7239 ms;
one worker reaped and no residual mapping. This is a correctness/lifetime
remediation with measured cost, not an OPT performance claim. Parent CPU
timings omit worker CPU; footprint/driver/shared-memory domains are separate.
[Full evidence and previous comparison](F8_METALFX_LIFETIME.md).

## 2026-10-04 — F8.4 in-process MetalFX lifetime (M5 Max)

Root cause: the MetalFX 40.9 temporal scaler's internal filter keeps a strong
reference to the scaler; `metalfx_lifetime` releases it in process. Same
bench as PR #15 (`tools/metalfx_isolation_bench.py`, three rotated 1080p
Release replicas, 120 warmup +600, input 75%, offscreen/no validation;
ChatGPT/Codex and Claude apps open, no other GPU load). Median mean
in-process vs isolated: Sponza 2.1369 vs 2.1328 ms (noise); 1024 lights
11.2585 vs 12.0505 ms (−6.6%); two views 1.2297 vs 1.8625 ms (−34.0%).
In-process p95 2.1858/11.4514/1.2748 ms. Physical footprint in-process vs
isolated total: 1930/2213, 1347/1635, 2101/2696 MiB. No per-frame cost:
the release runs once per destroyed scaler, on a utility worker. Resize
lifetime (two views, 64 ms diagnostic pacing, not a timing): render-thread
frame max 232 → 85 ms and wait max 167 → 0.28 ms after moving the
deallocation off the render thread; 80-scaler soak flat at 2.70 GiB median.
[Root cause and evidence](research/2026-10-04-metalfx-cycle-root-cause.md).

## 2026-10-04 — Baseline post-F8 su `main` (revisione)

`tools/f7_f8_bench.py`, Release, 1920×1080, 120+600 frame, tre repliche
ruotate, offscreen, macchina quieta (app aperte, nessun altro carico GPU).
Mediane del frame medio contro PR #14: Sponza forward 0,3027 ms (−1,8%),
visibility 0,5928 (−1,8%), binned 0,6181 (−1,9%), HDR nativo 0,6310 (−1,9%),
HDR+MetalFX 2,1403 (−1,0%), Cornell 2,0659 (−0,8%), Many Lights 11,3541
(−0,5%); varianti F7.4/F7.5 2,1398–2,1740. Unità dominanti: MetalFX 1,60 ms
(69%) su Sponza temporale e 1,77 ms (83%) su Cornell; Material resolve
~10,46 ms su Many Lights. Tempi per pass della catena post non affidabili:
`Luminance histogram` include il resolve (somma unità 21,83 > span 11,35 ms).
[Rapporto](research/2026-10-04-post-f8-review.md).

Dopo `8cdb4a8` (tempi per pass: inizio dalla fine più tarda della catena)
la stessa misura dà somma delle unità = span in tutti i casi: Sponza
HDR+MetalFX 2,1417 ms (MetalFX 1,605), Many Lights 11,3247 (resolve 10,430),
Sponza nativo 0,6318 (resolve 0,251). Baseline OPT-4.16 M5:
[dati](results/OPT-4.16-baseline-M5Max-2026-10-04.json); `perf_record`
commit `91c9929` nelle storie CSV.

## 2026-10-07 — F9 RT nel motore (M5 Max)

Release, M5 Max 128 GB, macOS 27.2 `26B5091g`, AC, nessun warning termico
riportato dal sistema. Un processo GPU di prova alla volta, compilatori
fermi; applicazioni desktop aperte. `tools/f9_bench.py`, tre repliche
ruotate, 1920×1080, timestep fisso. [Dati](results/F9-M5Max-2026-10-07.json).

- **TLAS:** bench8, 100K istanze vive con moto GPU, capacità 125.010 slot,
  120 warmup +600 frame, GPU timing seriale. Mediana delle medie di
  `RT instances + RT TLAS`: **0,2213 ms native**, **0,2189 ms Apple9 forzato**
  (CV 3,02% / 0,35%). Native p95 0,257–0,340 ms, p99 0,451–0,784 ms,
  massimo 2,153 ms: gate medio 0,5 ms raggiunto, nessun bound worst-case.
- **Politica rebuild:** frame medio 7,9920 ms con solo rebuild strutturali,
  8,2287 ms ogni 64 frame, 7,9829 ms ogni 256; p99 11,714 / 16,814 / 16,798 ms.
  Default **0**, perché il rebuild periodico non migliora il frame oltre
  il rumore e aumenta le code. Il rebuild ogni frame è il controllo di
  lavoro: aggiornamento 1,585 ms contro circa 0,22 ms in refit.
- **Sponza probe finale, ns/raggio** native: primary 0,2923, shadow 0,3268,
  AO 0,2220, diffuse 0,5868; Apple9 forzato sullo stesso M5: 0,2930 / 0,3254
  / 0,2272 / 0,5876. 1.244.160.000 raggi reali per run, CV 0,5–2,4%. Il costo
  dei secondari esclude il setup primario, riportato separatamente.
- **RT off A/B/A contro `main` `2ccdf6b`:** la serie breve da 600 frame aveva
  forte variabilità sul temporal (+18,99%, −0,55%, +4,25%). Estesa per tutti
  i casi a 600 warmup +3000 frame, senza scartare repliche: delta mediano
  forward −0,16%, temporal +1,22%, instances −0,05%; delta p99 mediano −1,12%,
  +2,54%, +0,41%. Tutti sotto la soglia materiale 3%; singole repliche
  hanno interferenze maggiori, conservate nei dati. Nessun claim energetico.

La prima serie `build/f9-perf-tlas/` **non è valida per l'attribuzione AS**:
il timestamp diretto seguiva il dispatch ma anticipava il completamento AS
(TLAS 0,3 µs, costo attribuito al pass successivo). Il piano di timing ora
riconosce gli stadi dichiarati e inserisce un join AS→Dispatch +anchor prima
del timestamp. La serie adottata è `build/f9-perf-tlas-v2/`; questa
strumentazione è assente con timing disabilitato ed esclude External/MetalFX.
I tempi sono contributi esclusivi alla timeline della coda, non hardware
busy counters. GPU allocations misurate 0 nei preset stabili e nessuna
compilazione sul render thread.


## 2026-10-08 — F10–F14 experimental integration checkpoint

M5 Max128GB, macOS27.2 (26B5091g), Release,1920×1080, native post,
fixed timestep, serial GPU timing; no validation/capture/checkers. Exact
commands, source/binary hashes, per-pass sample counts and memory scopes:
[handoff](F10_F14_HANDOFF.md) and [ledger](results/F10-F14-integration-M5Max-2026-10-07.json).

Three paired ABA replicates per scene (128warmup+512measured): dense
DDGI/custom16×8×16 adds median GPU p50 **3.0087ms Cornell** and **6.2240ms
Sponza**. All18processes, six frozen pair-drift gates and O7=0 GPU allocations
pass. The initial analyzer used an incorrect effective-mode enum; schema-correct
reanalysis preserves all raw timings and requires640native/0temporal frames.

Separate three-replicate full profiles (128warmup+256measured), p50 GPU ranges:
Sponza full **39.915–42.879ms**, Many Lights1024 **24.963–25.470ms**, forced
Apple9/reduced full **34.341–36.477ms**. All nine O7/process checks pass.
Logical engine resources are respectively11.197/5.893/10.921GiB, not process
footprint. CPU spans include serial synchronization; no CPU compute bottleneck
is inferred. Forced Apple9 is not a physical M3 measurement.

The60fps budget remains unmet. Dense DDGI is an explicit quality candidate,
not an adopted default; existing coarse presets do not inherit its quality.
Aerial perspective and specular atrous passes are major measured units. No OPT
is activated. F13 specular quality and native denoised qualification remain
open independently of these cost results. Development stops at F14.


## 2026-10-08 — F13/F14 native lifetime and measured cost follow-up

M5 Max128GB, macOS27.2 (26B5091g), Release/AOT. Full Sponza native1920x1080,
all F10–F14 features, DDGI16x8x16/64rays,128warmup+256measured frames and
serial GPU timing. Resolution, filter taps/history and GI/reflection rays are
unchanged. New shared-memory strides1/2, bounded short aerial quadrature and
DDGI-only allocation/work removal pass independent/runtime and image checks.

Two A/B/A series preserve all raw reports. Selected p50 runs are
29.4446/35.3032/35.7503ms; after device conditioning31.0503/33.3222/33.4688ms.
Three of six pairs satisfy the predeclared5% baseline-drift gate, giving
26.90%,31.40%,25.73% lower p50. Rejected pairs are not silently averaged into
that claim. **16.67ms remains unmet.** The matching baseline also drifts above
the earlier40–42ms observation; no cause of that drift is claimed without
hardware-counter evidence. Every selected run has0steady GPU allocations;
DDGI logical resources decrease by3,450,468,736bytes at1080p.

The native SDK leak is separately localized to its POD HUD timing record.
Version/image/layout-guarded retirement passes300SDK frames,4views,3sizes,
2generations and20scalers with0leaks. Its disabled-control returns20leaks /
12800B. This is an engine workaround for one verified private ABI, not an
Apple fix. Native HDR still fails its unchanged1% gate, so custom remains
selected and no later phase is entered.

Evidence and limits: [follow-up](implementation/F13-F14-BUDGET-CLOSURE-2026-10-08.md),
[ledger](results/F13-F14-budget-followup-M5Max-2026-10-08.json).

## 2026-11-05 — F13/F14 dynamic Sponza follow-up (M5 Max; phase gates open)

Full native1080p Sponza, dynamic camera/64s solar cycle, mesh visibility,
ReSTIR DI, solar RT, dense DDGI16×8×16/64rays, RT reflections/RTAO,
custom denoising and atmosphere/fog/clouds. 128warmup+256measured frames,
serial GPU timing, no UI/vsync/validation/capture, AC power, DwarfStar inactive.
Same-binary generic/unbatched/reference-stride4 controls retain all sample,
filter and rejection thresholds. Compatible compiler/AOT32023.921 results:

| A/B/A replica | Baseline p50 drift | GPU p50 reduction | Candidate GPU p50 / p95 / p99 ms |
|---|---:|---:|---|
| 1 | 4.40% | 10.59% | 28.5974 / 29.3456 / 29.6170 |
| 2 | 1.48% | 13.05% | 29.3388 / 30.8008 / 30.9929 |
| 3 | 0.34% | 10.53% | 29.8226 / 30.9616 / 31.1401 |

All nine runs have zero steady GPU allocations and zero archive misses or
unavailable requests. An additional runtime-compiler series has three valid
11.95–13.47% reductions; it is kept distinct from the accepted archive series.
**Every candidate still fails 1000/60ms.** These are measured cost reductions,
not a 60fps or full phase acceptance claim. The later native-lifetime guard
extension is not called by this custom workload (zero native requests/encodes).

Six384-frame API/shader clips pass the unchanged5e-5 equivalence cap (worst
1.36190e-6); all three camera cuts have actual completed GPU reset witnesses.
The dynamic-sun sequence conservatively resets lighting history every frame.
Independent broad GGX/GI references and the native HDR1% gate remain open;
current-runtime F9 failures reproduce on the unmodified baseline. Full methods,
rejected trials, raw locations and per-run hashes: [follow-up](implementation/F13-F14-DYNAMIC-SPONZA-2026-11-05.md)
and [ledger](results/F13-F14-dynamic-Sponza-M5Max-2026-11-05.json). No F15.

## 2026-11-10 — Empty local estimator on dynamic Sponza (F13/F14)

M5 Max, macOS 27.3 (26C5035r), active AOT archive. Full 1080p workload with
128 warmup and 256 measured frames. The scene has zero sampled local emitters,
so the optimized graph reuses its zero texture and drops the local estimator
passes. Three valid A/B/A replicas reduce GPU p50 by 15.30%, 11.85% and 15.86%.
Candidate GPU p95 is 24.8613, 27.3878 and 25.6337 ms. All nine runs have zero
steady GPU allocations. The 16.67 ms gate remains open. The separate temporal
arithmetic experiment was removed after inconclusive performance results.
See the [dynamic Sponza follow-up](implementation/F13-F14-DYNAMIC-SPONZA-2026-11-10.md)
for the unchanged image checks, reference receiver validation and raw paths.

### Empty DI denoiser follow-up

Bypassing the filter when local radiance is identically zero reduces GPU p50
by a further 3.98–5.88% in three valid A/B/A replicas. GPU p95 is 23.4450,
23.6283 and 23.4732 ms at 1080p. Every run retains the full scene and the same
ray budgets, with zero steady GPU allocations. Six validation runs stay within
the original image gate. A separate 40-frame scene-switch sequence verifies
DI history invalidation and recovery. The 16.67 ms gate remains open.

### Share the final GI and AO filter pass

Against the preceding zero-DI-denoising binary, two valid 1080p A/B/A
pairs reduce GPU p50 by 5.91% and 5.23%. The shared stride takes about
1.07 ms at p50, down from 2.14 ms summed across the separate GI and AO passes.
Full GPU p95 is 22.6877 and 23.1716 ms. A third pair is rejected at 6.82%
baseline drift. Every run has zero steady GPU allocations and AOT misses.
The 16.67 ms gate remains open.

## 2026-11-11 — F13/F14 closure budget, Sponza 1080p full path (phase/f13-f14-closure)

M5 Max, macOS 27.3, toolchain 32023.922, built with the factory flag on and
shader debug info off. The full path runs RT shadows, ReSTIR DI, DDGI 16x8x16,
RT reflections, RTAO, the custom denoiser, atmosphere, fog, clouds and post.
Each run uses `--gpu-timing-serial` with 128 warm-up and 256 measured frames.
Binaries run interleaved, separated by 20 s, under the same toolchain and
options. Raw runs are in `build/regress-20261111/budget-final{,2}/`.

| binary | GPU p50 | GPU p95 | frame p95 | runs |
|---|---:|---:|---:|---|
| base 2b285df | 21.46 | 22.43 / 23.09 | 23.17 / 24.18 | 2 clean (1 disturbed) |
| 954034b | 17.33–17.84 | 18.58–19.30 | 19.37–20.15 | 5 clean |
| 42adefd (HEAD) | 13.63–14.27 | 14.91–15.39 | 15.74–16.36 | 5 clean |

Every run has zero steady GPU allocations. In one disturbed window all
binaries were 2–4 ms slower: rep 2 of the first battery moved 954034b
18.61 → 21.74 ms and HEAD to 17.36 ms. That window is excluded and reported
here. Three more interleaved repetitions with the load logged reproduce the
clean numbers.

The 16.67 ms gate is met at native 1080p on this M5 Max. GPU p95 has about
1.3 ms of margin; frame p95 has 0.3–0.9 ms. The gain comes from removing
check passes and the reflection reduction, two specular and two AO strides,
the shorter rough SSR march, two RTAO rays, the compact denoise history and
unfiltered DDGI. `docs/opt-log.md` lists each change and its fixture checks.
This is development evidence on one device, not certification for other
devices.

### Correction after owner decision D2 (same ray budgets), HEAD c152b99

The table above was measured at 42adefd, whose default had cut RTAO from
4 rays to 2. D2 keeps ray budgets, so c152b99 restores the preset's 4 rays
(RTAO 1.18 ms at p50). HEAD also has the F13.6 quality changes: stationary
history, the near-specular boost and k = 8. The measurement is interleaved
with 954034b, three repetitions, with the load logged; the machine carried
light Xcode, Rust and ANE activity (`build/regress-20261111/budget-d2/`).

| binary | GPU p50 | GPU p95 | GPU p99 | frame p95 |
|---|---:|---:|---:|---:|
| 954034b | 17.31–18.26 | 18.57–18.72 | 18.64–18.99 | 19.32–19.67 |
| c152b99 | 14.82–14.90 | 16.01–16.06 | 16.83–16.87 | 16.73–16.89 |

GPU p95, the metric this budget has used throughout, meets 16.67 ms with
about 0.6 ms of margin. Frame p95 (serial GPU timing) and GPU p99 are
0.1–0.2 ms over. The p99 includes the frames after camera cuts that use
the near-specular boost. There are zero steady GPU allocations.

## F14.2 froxel fog cost per volume (2026-11-12, M5 Max, HEAD 79777cb)

Measurement only, not a quality gate. Binary sha256 9ec0d6a8…, native
1080p, `--gpu-timing-serial --no-vsync`, 128 warm-up and 256 measured
frames. Order per repetition is A/B/A (the default first and last), three
repetitions, 20 s gaps, load logged (1-minute load 1.3–4.6). The reference
clip render was paused, so the machine was quiet. Every run had 0 GPU
allocations. Values are medians over runs, in ms
(`build/f14-fog-cost-20261112/`, script and table in the session
scratchpad).

Sponza: full preset with ReSTIR, DDGI, RT reflections, RTAO, clouds, the
temporal camera script and a 64 s day; 0 local lights. Fixture: the F13
`moving-light` scene in dense fog (0.05/m), 12 local lights.

| configuration | source min | source p50 | source mean | source p95 | composition p50 | frame GPU p50 | frame GPU p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sponza default (64×36×32, 500 m) | 0.099 | 0.105 | 0.730 | 1.572 | 0.093 | 15.13 | 16.23 |
| Sponza grid 32×18×16 | 0.050 | 0.054 | 0.526 | 2.164 | 0.083 | 14.47 | 16.74 |
| Sponza grid 128×72×64 | 1.512 | 2.011 | 1.991 | 2.148 | 0.184 | 16.50 | 17.37 |
| Sponza range 120 m | 0.111 | 0.118 | 0.118 | 0.125 | 0.093 | 14.39 | 15.21 |
| Sponza range 2000 m | 0.980 | 1.421 | 1.426 | 1.583 | 0.093 | 15.78 | 16.74 |
| fixture, 1 local sample | 0.085 | 0.092 | 0.095 | 0.115 | 0.090 | 12.50 | 13.15 |
| fixture, 4 local samples | 0.135 | 0.143 | 0.144 | 0.157 | 0.090 | 12.54 | 13.19 |
| fixture, 16 local samples | 0.336 | 0.342 | 0.343 | 0.355 | 0.090 | 12.74 | 13.35 |

"Source" is the `Froxel source with independent RT visibility` pass.
- Temporal reuse, integration and snapshot stay at or below 0.06 ms at the
  p50 for 64×36×32 and below. With 128×72×64 the temporal pass costs 0.094
  and integration 0.056.
- Composition scales with the grid only: 0.093 → 0.184 ms at 8× the cells.

Findings:
- **The froxel source dominates and is bimodal on Sponza.** Cheap frames
  cost about 0.1 ms. Expensive frames cost 1.5–2.2 ms. The share of
  expensive frames depends on the configuration:
  - none at a 120 m range;
  - about 40% at the default and about 20% at 32×18×16;
  - all frames at a 2000 m range and at 128×72×64.

  The cost is the per-froxel RT visibility ray (sun, moon, local lights).
  The report has no per-frame pass times, so which camera pose or froxel
  population triggers the expensive state has not been isolated. Cell count
  alone does not explain it: 32×18×16 has a higher p95 than the default.
- At the default, the expensive frames move Sponza's frame GPU p95 by about
  1 ms (16.23 at 500 m against 15.21 at 120 m).
- Local light samples cost about 0.017 ms per extra sample per froxel at
  64×36×32: +0.05 ms for 4, +0.25 ms for 16.

A per-frame pass timeline and an investigation of the RT visibility cost
are candidates, not activated work.

## F13/F14 closure budget check, c152b99 vs 75c0b6e (2026-11-12, M5 Max)

Same Sponza 1080p protocol as the D2 entry above: every feature, preset
rays, `--gpu-timing-serial --no-vsync`, 128 warm-up and 256 measured frames.
The binaries alternate base/new for 4 repetitions with 20 s gaps (sha256
95777d0b… and 6a84dfb8…; `build/budget-final-20261112/`). The machine was
not quiet: a virtual machine that is not part of this work used about two
cores throughout (1-minute load 5.4–7.7), and the battery was charging on
the 80 W adapter. Every run had 0 GPU allocations.

| rep | c152b99 GPU p50 / p95 | 75c0b6e GPU p50 / p95 | frame p95 base / new |
|---|---|---|---|
| 1 | 15.30 / 16.54 | 15.30 / 16.51 | 17.60 / 17.46 |
| 2 | 15.21 / 16.30 | 15.14 / 16.34 | 17.22 / 17.25 |
| 3 | 15.57 / 16.67 | 20.91 / 23.37 | 17.60 / 24.40 |
| 4 | 15.94 / 17.66 | 18.11 / 19.80 | 18.64 / 20.94 |

In repetitions 3 and 4 every pass of the new binary scales together, by
about 1.5× in repetition 3, including passes whose code did not change: the
physical sky 0.67 → 1.09 ms and solar RT visibility 0.39 → 0.60 ms. The base
also drifts up in repetition 4. This is a clock-state change, not a code
cost, so those pairs are rejected. In the two undisturbed pairs the binaries
match within 0.04 ms at the p95: the F13.1 emitter ownership, the overflow
emission attachment, the F13.5 probe box and the DFG table add no
measurable frame cost.

Both binaries read about 0.3–0.5 ms higher than the quiet-machine D2
measurement (16.01–16.06 ms). Under this load, GPU p95 is 16.30–16.54 ms in
the accepted pairs, against the 16.67 ms gate. The absolute gate needs a
repeat on a quiet machine with the battery not charging.

### Absolute repeats of 75c0b6e (same day)

Three runs of the final binary alone, same protocol, 20 s gaps, load logged.

| window | GPU p50 | GPU p95 | other load | verdict |
|---|---|---|---|---|
| A (`build/budget-abs-20261112/`) | 15.24–15.32 | 16.69 / 16.42 / 16.48 | the corpus runner's metric pass (one CPU core, large arrays); battery charging | 2 of 3 under 16.67 ms, run 1 over by 0.02 ms |
| B (`build/budget-abs2-20261112/`) | 16.16–16.33 | 19.03 / 19.07 / 17.87 | another project's sustained native GPU test, `mediaanalysisd`, Neural Engine service at about 99% CPU; battery charging | rejected: shared GPU |

The physical sky pass reads 0.666–0.672 ms in both windows, as on the quiet
D2 day (0.667–0.670 ms), so the clock state did not change. The extra time
sits in the memory-bound passes: `F13 reflection sample 0` is 2.62 ms quiet,
2.75–2.78 ms in window A and 2.86–2.93 ms in window B. The interleaved pairs
above show the same environment cost on c152b99. The absolute gate for
75c0b6e is therefore not yet measured on a quiet machine: what is measured is
parity with c152b99 (within 0.04 ms) and c152b99 at 16.01–16.06 ms quiet.

### Quiet-machine pairs (same day, 18:50–19:00)

The run started only after two minutes with no other project's GPU or cargo
job, the battery past charging and a 1-minute load under 3
(`build/budget-quiet-20261112/`, order base/new). The physical sky pass does
the same work every frame, so its p95 is a contention sentinel: it reads
0.674–0.677 ms in every clean run.

| rep | c152b99 GPU p50 / p95 | 75c0b6e GPU p50 / p95 | sky p95 base / new |
|---|---|---|---|
| 1 | 14.84 / 15.98 | 14.88 / 15.98 | 0.677 / 0.676 |
| 2 | 14.82 / 15.96 | 14.86 / 16.03 | 0.676 / 0.676 |
| 3 | 14.86 / 15.96 | 14.86 / 15.99 | 0.676 / 0.674 |
| 4 | 14.87 / 15.99 | 15.03 / **16.86** | 0.677 / **0.770** (max 1.11) |

Run 4 of 75c0b6e has the p50 of the others but the p95 of many unrelated
passes rises together (denoise 2 temporal 1.28 → 1.67 ms, DDGI max 0.79 ms
against 0.33), and so does the constant-work sky pass: a few frames were
slowed from outside. A reversed-order repeat (new/base, under `caffeinate`,
`build/budget-quiet2-20261112/`) reproduces the signature on both binaries:
WindowServer held about 42% CPU, the sky p95 read 0.76–1.08 ms, and GPU p95
was 16.55–17.30 ms for c152b99 and 16.99–17.41 ms for 75c0b6e. The source of
the run-4 burst itself was not identified (top process corebrightnessd at 6%).

Verdict: in the three uncontended pairs 75c0b6e reads 15.98–16.03 ms GPU p95,
0.64–0.69 ms under the 16.67 ms gate, within 0.07 ms of c152b99. The only
consistent per-pass difference is `F13 reflection sample 0`, +0.03 ms at the
p50 (2.62 → 2.65 ms), from the changes after c152b99 (not isolated further). Frame p95 (serial
timing) is 16.71–16.79 ms, 0.04–0.12 ms over, as for c152b99 in the D2 entry.

## F14.2 fog source bimodality: dead TLAS slots (2026-11-13, M5 Max)

Follow-up to the fog cost entry above, which left the bimodal froxel source
unexplained. `--report-frames FILE` (407d9a9) writes the per-frame pass
timeline. Runs used Sponza 1080p with every feature, `--gpu-timing-serial
--no-vsync`, and 64 + 128 frames unless noted. Evidence is in
`build/f14-2-fog-*` and `build/budget-deadslot-*`.

**When.** The source costs about 0.12 ms in frames 64–118 and 1.57 ms from
frame 119. This holds with the clock frozen at hours 0, 3, 6, 8, 12, 17, 18,
19 and 21, and with it running. Frame 119 starts phase 1 of the temporal
script's camera, so in the budget window (128–384) about 43% of frames are
expensive. At hours 6 and 18 the expensive frames reach 2.1–2.3 ms. The full
moon sits where the noon sun is, so midnight behaves like noon.

**What.** Diagnostic builds, each reverted:

| change | phase 0 | phase 1 |
|---|---|---|
| no visibility rays | 0.086 ms | 0.086 ms |
| ray length 1000 / 100 / 20 m | 0.117 ms | 1.570 / 1.573 / 1.564 ms |
| geometry forced opaque | 0.098 ms | 1.543 ms |
| TLAS rebuilt every frame | 0.117 ms | 1.570 ms |
| rays only for slices z ≥ 28 in the upper half | 0.085 ms | 1.537 ms |
| dead TLAS slots shrunk | 0.115 ms | 0.113 ms |

The cost belongs to the far sky froxels: beyond about 171 m and above the
horizon.

**Why.** 6489 of Sponza's 6592 TLAS slots are dead. `rt_write_instances` wrote
each as a masked instance of mesh 0's BLAS with an identity transform. That
BLAS is in glTF-local units with bounds (450–541, 85–211, 152–245), so 6489
coincident boxes sat 450–540 m from the camera. That is where phase 1's far
sky froxels send their sun and moon rays, and every such ray culled the
masked instances one by one.

**Fix (4505ee7).** Dead slots are scaled by 1e-4 and parked 100 m below the
origin. The rejected placements:

- **Zero transform:** F9 dynamic-churn fails 58/60, because an instance built
  degenerate is not revived by a refit.
- **Shrunk at the origin:** that point is on Sponza's floor, so RTAO and
  reflection rays culled the cluster. RTAO +1.43 ms p50, frame GPU p50
  +0.56 ms.
- **10 km below:** the larger TLAS root coarsens its quantized child boxes.
  Reflections +0.12 ms p50, frame 0.07 ms worse than at 100 m.

Quiet-machine A/B against the identity-slot build, four interleaved pairs,
128 + 256 frames, 0 GPU allocations:

| build | GPU p50 | GPU p95 | GPU p99 | frame p95 | fog source p95 | RTAO p50 |
|---|---:|---:|---:|---:|---:|---:|
| identity dead slots | 15.33–15.37 | 16.46–16.58 | 17.33–17.57 | 17.24–17.39 | 1.57–1.64 | 1.20 |
| parked dead slots | 14.44–14.47 | 15.37–15.48 | 17.47–17.59 | 16.15–16.21 | 0.12 | 1.05 |

Both builds run about 0.45 ms slower in this window than in the 18:50 quiet
window, so only same-window comparisons are reported.

- GPU p95 improves by about 1.1 ms, and frame p95 under serial timing is now
  below 16.67 ms (it was 0.04–0.12 ms over).
- GPU p99 is unchanged.
- Reflections cost about 0.04 ms more at the p50, the price of the larger root.

Images are bit-identical to the identity-slot build on Sponza, mirror,
rough-emitter, probe RT capture, RTAO, fog moving light and day/night. The F9
matrix passes 60/60.

## F15 ticket 24: quiet-machine cost of the F15 features (2026-11-15, M5 Max, binary cfb9e11)

**Setup.** Orchestrator Release binary of cfb9e11 (archive up to date, read only), `tools/f15_costs.py run` (129 runs, one phosphor process at a time under the
shared GPU lock, nothing else running: no build, no agent, no solver). A/B/A per replica, 3 replicas, 256 measured frames after 64 warm-up,
`--fixed-timestep --offscreen --no-ui --no-vsync --gpu-timing-serial`, effect = B minus the mean of the two A runs per replica, shown as median (min..max).
Load average (1 min) at run start 1.3-2.9 over the session (the 3 minute figure at the start: 2.91 / 2.48 / 2.79; this process alone is about 1).
Contention sentinel = p95 of `Display tone map` (constant work per resolution): per scenario it stayed within 3 % between the replicas of an item (0.0174-0.0188 ms at
1280x720 back-light, 0.0299-0.0320 ms at 1080p chess side-light, 0.0160-0.0171 ms panes); the absolute value depends on the scenario (iridescence grids 0.041 /
0.130 ms, clustered and ReSTIR variants read 0.13 on every replica: post chain after heavy RT work, not contention). 0 GPU allocations and 0 fallback draws in all 129 runs.
Raw data: `build/f15-costs/run/{results.json,summary.md}` (not versioned). These are costs to record, not gates.

**1. Transmission RT** (chess back-light rig, 1280x720, `--rt on --reflections rt`, 574k-triangle scene; A = pawn tops `transmission=0`, B = `transmission=1`;
there is no opaque-glass switch on the procedural fixtures):

| metric | A | B | B - A |
|---|---:|---:|---:|
| frame GPU p50 | 37.71 | 48.40 | +10.67 (+9.38..+10.85) |
| frame GPU p95 | 38.37 | 49.30 | +10.85 (+9.50..+11.11) |
| `Local clustered RT shading` p50 | 26.06 | 35.17 | +9.18 (+8.15..+9.29) |
| `F13 reflection sample 0..7` p50 (each) | 1.05-1.10 | 1.22-1.29 | +0.17..+0.18 each (about +1.4 ms for the 8) |
| `Solar temporal moments` p50 | 0.219 | 0.258 | +0.038 |
| `Material resolve` p50 | 0.075 | 0.085 | +0.010 |

Absolute (procedural glass fixtures at 1280x720, median of 3): `transmission-glass-behind-glass` frame p50 14.84 ms (`Local clustered RT shading` 8.40),
`transmission-roughness-ior` 17.36 ms (8.90), declared `--rt off` model `transmission-rtoff` 4.18 ms. The A-A spread of the back-light frame p50 reached 3.1 ms in one
replica (the first set; the effect range reflects it).

**2. Transmissive shadows.**

| item | A | B | frame p50 B - A | passes (p50, B - A) |
|---|---|---|---|---|
| 2a RT sun, chess shadow rig 1080p: pawn tops opaque vs glass | 4.50 | 4.66 | +0.148 (+0.071..+0.177; A-A spread 0.167: within noise) | `Solar temporal moments` +0.099 (+0.096..+0.102, RGB history), `Solar RT visibility` +0.027, `Material resolve` +0.023 |
| 2b CSM 8192 map, same rig: opaque vs glass | 5.33 | 6.36 | +1.033 (+0.908..+1.033) | `CSM transmittance 0..3` +0.198 / +0.194 / +0.193 / +0.193 (0.78 ms), `CSM PCSS visibility` +0.128, `Solar temporal moments` +0.097, `Material resolve` +0.023 |
| 2d CSM 2048 map, pane-sun@csm 720p: receiver ignores the map (`--debug-transmittance-map off`) vs on | 2.42 | 2.49 | +0.070 (+0.048..+0.083) | `CSM PCSS visibility` +0.075 (the receiver-side cost); the transmittance passes run in both arms |
| 2e same on volume-pane@csm | 2.42 | 2.50 | +0.082 (+0.036..+0.103) | `CSM PCSS visibility` +0.075 |

Absolute RT sun through glass at 1280x720 (`--shadows rt`, median of 3): pane-sun frame p50 2.20 ms (`Solar RT visibility` 0.108), volume-pane 2.21 (0.110), water-sun 2.21 (0.108).
The "lite" sun kernel serves scenes without transmission; the A arm of 2a (factor 0 tops) runs it, and the delta above is the whole price of the glass kernel.
Absolute map cost at the default 2048 (pane-sun@csm): `CSM transmittance 0..3` 0.025 / 0.021 / 0.021 / 0.021 ms (about 0.09 ms for four cascades).
Memory (graph report `heap_bytes`, aliased): chess shadow rig with `--shadow-map-size 8192` 1 144.6 MiB (tops opaque) -> 2 172.6 MiB (glass), +1 028 MiB = four cascades of a
256 MiB (8192^2 x 4 B) transmittance map; the default 2048 map is 1/16 of that (64 MiB for four cascades, derived, not measured here). In 2d the off arm still creates
the maps (heap_bytes 179.88 MiB in both arms), so the map memory is isolated only by the chess A/B.

**3. Subsurface diffusion** (chess side-light rig 1080p, A = `sss=off` no subsurface block, B = overrides applied: kings and queens volumetric screen-space diffusion):

| metric | A | B | B - A |
|---|---:|---:|---:|
| frame GPU p50 | 4.302 | 4.713 | +0.411 (+0.352..+0.620) |
| frame GPU p95 | 4.527 | 4.979 | +0.452 (+0.423..+0.554) |
| `Subsurface diffusion` p50 | 0 | 0.431 | +0.431 (+0.429..+0.435) |
| `Subsurface clear` p50 | 0 | 0.025 | +0.025 |
| `Material resolve` p50 | 0.208 | 0.226 | +0.018 |

Per pixel: the mask capture (`chess-sidelight/mask=1`, luminance > 0.2) has 71 152 subsurface pixels (3.4 % of 1920x1080), so the diffusion pass is 6.1 ns per subsurface pixel
(6.4 ns with the clear), as a whole-frame figure: the pass is dispatched over the screen and the diffusion scales with the pixels it gathers for, which this A/B does not
separate (one pixel count only). Memory: unaliased heap +64.3 MiB (537.8 -> 605.2 MB), aliased heap unchanged. Procedural side-lit spheres (`subsurface-volumetric-sun`, 1080p, absolute):
frame p50 3.94 ms, `Subsurface diffusion` 0.515 ms (no matched no-block twin; `subsurface-volumetric-subpixel-off` is a different scene: 2.87 ms).

**4. Iridescence per light** (ticket 12 static estimate: 187 flops per `bsdfThinFilm`): NO clean A/B exists. The iridescence grid has no film-off arm (its rows are factor 0.5 / 1)
and material scenarios have no light-count option, so only absolute values are recorded (1080p, median of 3, sentinels 0.041-0.043 sun/legacy, 0.13 restir/clustered): `iridescence-grid-sun`
frame p50 18.00 ms, `Pre-resolve material lighting guides` 0.772, `Material resolve` 0.250; `-point` (legacy) 18.58 ms, 0.773, 0.229; `-point@restir` 19.92 ms, 0.794, 0.208
(DI candidates 1.043, temporal 0.948, spatial 0.857); `-point@clustered` 15.98 ms, 0.791, 0.203 (`Local clustered RT shading` 0.570). The frames are dominated by the 8 RT
reflection samples (about 1 ms each) and the denoiser, so the per-light film cost is below what these absolute values can show. Not measured: GPU per-light cost (needs a
film-off twin of the grid or a light-count option; neither exists in the current options, and none was invented).

**5. GI-back lookup** (`subsurface-thin-gi-back`, DDGI + ReSTIR + RT, 1280x720, A = `--thin-gi-back off`, B = on):

| metric | A | B | B - A |
|---|---:|---:|---:|
| `DDGI back irradiance (thin subsurface)` p50 | 0 | 0.175 | +0.175 (+0.174..+0.175) |
| frame GPU p50 | 8.427 | 8.728 | +0.344 (-0.094..+0.429; A-A spread 0.376: not significant) |
| frame GPU p95 | 9.378 | 9.599 | +0.200 (+0.052..+0.263) |

The dedicated pass is the robust cost; the frame delta is dominated by run-to-run drift of `F13 denoise 2 atrous 0` (+0.127, range -0.074..+0.169) and cannot be attributed to the lookup.
Memory +7.25 MiB (aliased heap 128.8 -> 136.4 MB).

**6. Binning vs union on the chess fixture** (A = union, `--material-binning off`; B = binning on; resolve = `Material resolve` + `Material classification`, mean ms):

| rig | union ms | binning ms | relative (median, min..max) | A-A noise | `Material resolve` p50 | `Material classification` p50 |
|---|---:|---:|---|---:|---:|---:|
| side-light 1080p | 0.230 | 0.226 | -1.8 % (-4.9..-0.4) | 2.6 % | -0.031 | +0.026 |
| shadow rig (RT sun) 1080p | 0.266 | 0.283 | +6.7 % (+5.2..+7.6) | 0.9 % | -0.011 | +0.028 |
| back-light (RT glass) 720p | 0.089 | 0.098 | +9.8 % (+8.2..+11.7) | 4.3 % | -0.006 | +0.014 |

Decision rule (decision 05/08): binning adopted only if it lowers the resolve by at least 5 % beyond noise. It does not on any rig (the per-class resolve is cheaper by 0.006-0.031 ms but the
classification costs 0.014-0.028 ms, net -1.8 % to +9.8 %); frame GPU p50 deltas -0.047 / +0.076 / +0.080 ms are inside the A-A spread. With the terrain result (union never worse than +4 %,
binning never wins) the union pipeline stays the default and binning stays opt-in (`docs/opt-log.md`).

### Terrain layer stack resolve (ticket 23; orchestrator, same day, binaries cfb9e11 / b7beed9 script)

`python3 -I tools/f15_layers_timing.py run --binning [--terrain-textures build/terrain-materials]`: the terrain patch at 1920x1080, visibility
resolve, `--rt off`, saturated clocks, 64 warm-up + 256 measured frames, A/B/A x 3 replicas per arm (90 runs per texture set), 1-minute load
2.0 at the start, 0 GPU allocations.  Resolve mean GPU ms per frame ("Material resolve", plus "Material classification" with binning):

| arm | procedural union | procedural binning | CC0 union | CC0 binning |
|---|---|---|---|---|
| single material | 0.089 | 0.106 | 0.087 | 0.104 |
| layers-1 / 2 / 3 / 4 | 0.136 / 0.162 / 0.183 / 0.208 | 0.143 / 0.160 / 0.182 / 0.216 | 0.136 / 0.159 / 0.183 / 0.217 | 0.144 / 0.161 / 0.184 / 0.218 |
| full (generated mask, height contrast, coat) | 0.204 | 0.206 | 0.201 | 0.208 |

Per-replica effects (B / mean(A) - 1, median and range) are in `build/f15-layers-timing{,-cc0}/summary.md`.  The CC0 sets are the decision-12
measurement; the procedural run is kept as the earlier stand-in.  Binning never lowers the resolve by >= 5 %: union stays the default.

## F15 ticket 24: Sponza D2 band under the owner's option A (2026-11-15, M5 Max)

**Owner decision (option A, relayed 2026-11-15).** The p95 cost of the F13 back-face continuation fix 26fe229 is attributed to F13, not to F15: it is
measured on its own (with and without the continuation, same executable, interleaved) and logged here as an F13 correctness cost; the F15 band is
measured against the ticket-03 baseline plus 26fe229 and stays at 0.10 ms (decision 11: median of three A/B/A GPU p95 deltas).  An attribution, not a
wider threshold; no image changes.

**Binaries** (`build/d2-skips/`, hashes in `binaries.sha256`; Sponza D2 command of `f15_d2_aba.sh`: 1080p, every feature, 128 + 256 frames,
`--gpu-timing-serial --no-vsync`, one phosphor process at a time under the shared GPU lock, nothing else running):
- `t03` = 2e1057a, the plan's cost baseline;
- `t03fe` = 2e1057a + a measurement backport of 26fe229 (local branch `cl/f15-d2-t03-plus-26fe229`, 91bba50, never merged: the reflection-estimator and
  probe-capture continuation; the refraction-walk part does not exist at 2e1057a).  Its D2 exactness capture differs from 2e1057a in 49 px (max 70), the
  same count 26fe229 recorded against its parent, and its `--debug-lighting 4` continuation counters equal the closure tree's (316 / 7 and 369 / 19);
- `s4` = the closure tree 29814ac, `s0` = the same tree with `kReflectionBackfaceSkips` 0 (executable byte-identical to `s4`, metallib differs only in
  that constant; `s4`'s metallib is byte-identical to the closure build's); `s0` vs `s4` D2 exactness 934 px (max 122), as recorded before;
- `s4lite` / `s0lite` = the same pair with the reflection_rt lite-payload fix (below), executable byte-identical between the two.
- `final` = the F15 branch with that fix, 720ee63 (`build/release`; metallib byte-identical to `s4lite`'s).

**1. Decision-11 A/B/A** (3 pairs each, `f15_d2_aba.sh`; GPU p95 per pair, ms):

| comparison | what it measures | pair deltas | median | absolute new |
|---|---|---|---|---|
| s0 -> s4 (closure tree 29814ac) | F13 continuation cost on the 124-byte payload | +0.11 / +0.09 / +0.09 | **+0.086** | 15.48-15.62 |
| t03fe -> s4 (closure tree 29814ac) | F15 band under option A, before the fix | +0.20 / +0.22 / +0.05 | **+0.198** (over 0.10) | 15.43-15.59 |
| t03 -> t03fe | F13 continuation cost at the baseline (16-byte payload) | -0.05 / +0.08 / +0.01 | **+0.009** | 15.38-15.40 |
| s0lite -> s4lite | F13 continuation cost on the shipped code | -0.05 / +0.09 / +0.07 | **+0.065** | 15.33-15.44 |
| t03fe -> final | F15 band under option A | -0.04 / +0.04 / -0.10 | **-0.038** (within 0.10) | 15.33-15.39 |
| t03 -> final | against the plain ticket-03 baseline | +0.02 / -0.02 / +0.08 | **+0.020** | 15.36-15.43 |

0 GPU allocations in every run; final: startup pipelines 12.7 ms, archive 137 hits / 0 misses, 12 compiler calls (the linked RT pipelines), 0
render-thread compiles.  Sky sentinel 0.76-0.93 ms on every binary (clean 0.674-0.677: the desktop compositor was active), so only the paired
comparisons are meaningful; pairs whose two sentinels differ are noisier (the tail of `F13 reflection sample 0` alone moves by up to 0.4 ms between
runs of one binary).

**2. Six-replica interleaved rotation** (`f15_d2_rotation.sh`, order reversed every replica, `build/d2-skips/rot6`, s4lite = the fix):

| binary | GPU p50 median | GPU p95 median (min-max) | refl. sample 0 p50 / p95 median | sky p95 median (min-max) | GPU allocations |
|---|---|---|---|---|---|
| s0 | 14.453 | 15.383 (15.35-15.46) | 2.709 / 3.584 | 0.790 (0.686-0.914) | [0] |
| s4 | 14.463 | 15.512 (15.48-15.59) | 2.713 / 3.718 | 0.795 (0.783-0.928) | [0] |
| s4lite | 14.444 | 15.419 (15.40-15.51) | 2.673 / 3.602 | 0.914 (0.788-0.917) | [0] |
| t03 | 14.403 | 15.351 (15.32-15.42) | 2.656 / 3.620 | 0.830 (0.785-0.919) | [0] |
| t03fe | 14.404 | 15.410 (15.36-15.50) | 2.658 / 3.600 | 0.796 (0.759-0.925) | [0] |

| A -> B | median delta GPU p95 | per-replica GPU p95 deltas | median delta GPU p50 | median delta refl. sample 0 p95 |
|---|---|---|---|---|
| t03 -> t03fe | +0.065 | +0.09 / +0.05 / +0.11 / -0.06 / +0.08 / +0.04 | +0.006 | +0.072 |
| s0 -> s4 | +0.139 | +0.18 / +0.14 / +0.20 / +0.11 / +0.14 / +0.02 | +0.015 | +0.123 |
| t03fe -> s4 | +0.104 | +0.14 / +0.07 / +0.09 / +0.17 / +0.10 / +0.11 | +0.070 | +0.124 |
| t03fe -> s4lite | +0.038 | +0.09 / +0.06 / -0.07 / +0.05 / +0.01 / +0.03 | +0.021 | -0.011 |
| s4 -> s4lite | -0.086 | -0.05 / -0.01 / -0.16 / -0.12 / -0.09 / -0.09 | -0.025 | -0.127 |
| t03 -> s4lite | +0.078 | +0.18 / +0.11 / +0.04 / -0.01 / +0.09 / +0.07 | +0.028 | +0.063 |

**Reading.**  The F13 fix 26fe229 (about 3 900 continued transport rays per frame on D2, ~200 exhausting the bound of 4) costs **+0.01 to +0.07 ms
of GPU p95** on Sponza D2 with the 16-byte payload: +0.009 (A/B/A) and +0.065 (rotation) at the baseline, +0.065 on the shipped code.  This is the
F13 correctness cost the owner attributes to F13.  The ~0.2 ms seen at the closure tree was mostly not the continuation alone: it was the
continuation multiplying the traversals of the 124-byte ticket-14 payload that `reflection_rt` still carried (an F15 cost), removed by the fix
(docs/opt-log.md, "follow-up 3", adopted).  With it the F15 band is met under option A (-0.038 ms) and against the plain ticket-03 baseline (+0.020 ms);
the absolute D2 gate holds (GPU p95 15.33-15.43 ms <= 16.67, 0 GPU allocations).  No image changes (F13 exactness 0 px, PFM bit-identical).

## 2026-11-16 — F15 closure round 2: quiet-machine costs on the final tree (M5 Max)

Binary `build/d2-final/final` (tree 9d418f5 + the targeted archive update, sha256 `c4d781e7…`), frozen by APFS clone; heavy CPU jobs
(Mitsuba reference renders) SIGSTOPped for the whole window (`scratchpad/quiet_r2_wrap.sh`), quietgate: load 1.6-4.7 at the start (the 5/15-min
averages carry the paused renders), disturbance only from the Claude app (56-90 %), MTLCompilerService at startup and ecosystemanalyticsd.
0 GPU allocations in every measured run; every measured window 0 fallback draws, 0 compiler calls.

### Sponza D2 band (decision 11: median of three A/B/A GPU p95 deltas <= 0.10 ms, absolute <= 16.67 ms): MET
Rotation t03 (2e1057a, `build/d2-skips/t03`) / finalMS (41be99b, MS + mirror chain) / final, 3 replicas, order reversed every replica
(`build/d2-final/rot-r2`):

| binary | GPU p50 | GPU p95 median (min-max) | refl. sample 0 p50 / p95 | sky p95 |
|---|---|---|---|---|
| final | 14.238 | 15.320 (15.27-15.36) | 2.479 / 3.544 | 0.860 |
| finalMS | 14.254 | 15.342 (15.32-15.42) | 2.489 / 3.560 | 0.796 |
| t03 | 14.397 | 15.389 (15.38-15.40) | 2.651 / 3.532 | 0.787 |

t03 -> final -0.059 ms (pairs -0.06 / -0.13 / -0.02); finalMS -> final -0.047; t03 -> finalMS -0.037 (the earlier window gave +0.043: run-to-run
spread of the band measurement is about 0.08 ms).

### Transmission, chess back-light rig (`tools/f15_costs.py --only t1-transmission-chess-backlight`)
B arm (transmission 1) frame GPU p50 per run; the A arm (factor 0) is bimodal by about 3 ms between identical runs on preMS/finalMS, so the
B-A medians mislead there; the B arm is stable:

| binary | B frame p50 (3 runs) | B - A median | cluster RT shading B p50 | reflection samples B |
|---|---|---|---|---|
| base 3ef8f41 | 47.3 / 46.9 / 46.9 | +10.02 | 33.86 | 9.80 (8 passes) |
| preMS 06dd3a7 | 47.3 / 47.2 / 49.3 | +11.83 | 32.91 | 11.34 |
| finalMS 41be99b | 47.7 / 50.6 / 47.7 | +9.38 | 33.16 | 11.58 |
| final | 51.6 / 52.2 / 51.4 | +14.19 | 36.85 | 11.74 |

finalMS -> final (+3.7 ms cluster on the glass arm) = transport round 2 (049f570 closed-volume interior + masked casters, aa3b19b Fresnel weights,
payload 144 B). Attribution spike: see opt-log.

### Iridescence per light (A = thickness 0, B = film; 1920x1080; resolve mean / DI pass p50)
legacy (resolve lights): 1 light +0.245 ms, 8 lights +0.477 ms -> (0.477-0.245)/7 = +0.033 ms per extra light; clustered DI: DI pass 1 light
+0.022, 8 lights +0.271 -> +0.036 ms per extra light; the resolve keeps +0.22-0.26 ms for the environment film term in both.

### RT walk subsurface tier (`subsurface-volumetric-sun`, 1280x720, 3 replicas interleaved)
"Subsurface diffusion" 0.328 ms; "Subsurface RT walk": 4 walks 3.93 ms, 16 walks (product default) 15.3 ms, 64 walks 60.4 ms (linear,
~0.95 ms per walk per pixel-set); frame GPU p50 0.64 / 4.5 / 15.9 / 61.0 ms. Optional tier (default diffusion).

### Layer stack resolve (terrain CC0, 1920x1080, union, "Material resolve" mean)
| arm | base 3ef8f41 | preMS 06dd3a7 | finalMS 41be99b | final |
|---|---|---|---|---|
| single | 0.086 | 0.089 | 0.094 | 0.094 |
| layers-1 | 0.129 | 0.270 | 0.286 | 0.285 |
| layers-4 | 0.203 | 0.369 | 0.383 | 0.375 |
| full | 0.199 | 0.467 | 0.544 | 0.543 |
Feature blocks (final, f15_layers_timing A/B/A): blocks-1..4 1.229 / 1.474 / 1.553 / 2.504 ms. Attribution spike: opt-log.

### Transmission after the 128-byte payload (f7d1f22; quiet A/B, opt-log "+3.7 ms payload SIZE")
Chess back-light rig, B - A effect of the glass transport: pre-fix tip +14.46 ms, fix +12.62 ms (-1.84 ms); cluster RT shading +11.36 -> +9.67 ms. Adopted.

### Layer stack after the attribution spike (owner-cited quiet numbers, opt-log 2026-11-16 F15.4 / F15.2 option (a))
`Material resolve` mean at 1080p, terrain CC0, the final module choice (exact maths for scenes with material features) against the same binary
forced to the fast module (`--debug-material-module fast`, debug only): layers-1 0.282 vs 0.158 ms (+78 %), layers-4 0.353 vs 0.239 ms (+48 %),
full 0.494 vs 0.277 ms (+78 %); a featureless scene pays 0 (single material 0.095 / 0.095 ms, base module).  These replace the earlier
+62 / +81 % estimate.  The in-stack texture-transform code is compiled out without transforms (c8e240f / b6e3a55: layers-4 -7 %, full -9 %).

## 2026-11-16 — F15 closure round 3: final window on the final binary (M5 Max)

Binary `build/d2-final/final3` = `build/release` at the final tip after the +2 corpus tile pipelines (740b6b7), frozen by APFS clone:
phosphor `c2514d6f…`, metallib `5adf457e…`, archive `49e5d00e…` (full hashes in the handoff). Window 18:20-19:13 after every
correctness job (no Mitsuba, no other GPU job of ours); quietgate passed the start (load 3.4) but flagged the window as **disturbed**:
a `java` process above 100 % CPU and the Virtualization VM (neither ours) were busy for part of it (the record keeps no timestamps).
The A/B measurements are interleaved and their numbers agree with the earlier quiet windows; a confirmation window follows below.
0 GPU allocations in every measured run.

- hitch_check: 15 bench switches, 0 hitches, 21 / 21 archive hits, 0 compiler calls, 0 render-thread compiles; post-switch worst 1.15 ms
  (steady p99 1.03 ms).
- Sponza D2 rotation t03 / finalMS / final3, 3 replicas, order reversed every replica (`build/d2-final/rot-r3`):

| binary | GPU p50 median | GPU p95 median (min-max) | refl. sample 0 p50 / p95 | sky p95 |
|---|---|---|---|---|
| final3 | 14.136 | 15.229 (15.21-15.31) | 2.486 / 3.551 | 0.686 |
| finalMS | 14.130 | 15.171 (15.17-15.33) | 2.494 / 3.530 | 0.688 |
| t03 | 14.275 | 15.296 (15.26-15.30) | 2.657 / 3.517 | 0.685 |

  t03 -> final3 -0.036 ms (pairs -0.04 / +0.01 / -0.09): band MET (decision 11, <= 0.10 ms; absolute 15.23 ms <= 16.67); finalMS -> final3
  +0.045 ms (round-3 changes inside the band).
- Transmission, chess back-light rig (`f15_costs t1`): frame GPU p50 A 35.614 / B 47.952 ms, B - A +12.058 ms (+10.956..+15.350; A-A
  spread 2.923); `Local clustered RT shading` +9.099, `F13 reflection samples` +2.934 ms.  The back-light rig with the RT-walk flag (no
  subsurface material there, the walk does not run) on the round-2 binary against final3: frame p50 53.19 / 51.63 / 57.53 against
  49.84 / 49.79 / 53.59 ms (the 128-byte payload).
- RT walk tier (`subsurface-volumetric-sun`, 1280x720, 3 replicas interleaved), pass p50 median: `Subsurface diffusion` 0.328 ms; `Subsurface
  RT walk` 4 / 16 / 64 walks 3.920 / 15.287 / 60.437 ms (frame p50 0.649 / 4.515 / 15.886 / 61.106 ms); unchanged from round 2.
- Layer stack, terrain CC0 1080p, `Material resolve` (+ classification for bins), exact module, union / bin arm ms (single 0.095-0.096 /
  0.112-0.115): layers-1 0.279 / 0.291, -2 0.311 / 0.325, -3 0.332 / 0.341, -4 0.352 / 0.363, full 0.492 / 0.503; feature blocks 1-4
  1.265 / 1.494 / 1.608 / 2.433 union, 1.286 / 1.580 / 1.683 / 2.412 bin.  Binning never lowers the resolve by 5 %.
- Material binning on the chess rigs (exact module; resolve + classification, mean): side-light +2.9 % (noise 0.8 %), shadow rig +10.3 %
  (1.9 %), back-light +4.4 % (4.6 %): NOT adopted (opt-log).
- Archive build (`tools/archive_build_time.py`, 2 interleaved rounds x 3 runs, build-time measure): final archive 2655 pipelines
  62.16 s median (57.7-69.3), 494.3 MB; without the 226 RESOLVE_BIN class pipelines (all `phx_exact::visibility_(lit_)resolve`)
  49.45 s (45.3-51.8), 418.2 MB: +25.7 % median (+27.4 % on the minima) against the F15.2 budget of +25 % (round 1: +9.4 % with 74 class
  pipelines).  The run-to-run spread is about +-10 %, so the budget is not demonstrably met.

## 2026-11-17 — F15 closure round 4: final window on the final binary (M5 Max)

Binary `build/d2-final/final4` = `build/release` at tip 817b080 (round-4 owner fixes integrated), frozen by APFS clone: phosphor
`e01bb209…`, metallib `0e5423c1…`, archive `c2776814…` (full hashes in the handoff), the binary of the round-4 correctness battery.
Window 04:35-05:24 after the battery (no Mitsuba, no other GPU job of ours, battery 100 % on AC). quietgate passed the start (load 2.2)
and flagged the window **disturbed**: macOS background services (Siri suggestions/inference, Spotlight, IntelligencePlatformComputeService,
PerfPowerServices, knowledgeconstructiond) and this Claude session were seen busy at some sample; the timed GPU steps ran at load 1.1-2.3,
the metal-tt rounds at load 18-52, which is metal-tt's own compiler processes (air-pack, applegpu-nt).  0 GPU allocations in every
measured run.

- hitch_check: 15 bench switches, 0 hitches, 21 / 21 archive hits, 0 compiler calls, 0 render-thread compiles; post-switch worst 1.22 ms
  (steady p99 1.53 ms).
- Sponza D2 rotation t03 / finalMS / final4, 3 replicas, order reversed every replica (`build/d2-final/rot-r4`):

| binary | GPU p50 median | GPU p95 median (min-max) | refl. sample 0 p50 / p95 | sky p95 |
|---|---|---|---|---|
| final4 | 14.236 | 15.322 (15.28-15.41) | 2.485 / 3.550 | 0.908 |
| finalMS | 14.229 | 15.351 (15.32-15.39) | 2.478 / 3.534 | 0.911 |
| t03 | 14.344 | 15.303 (15.28-15.38) | 2.648 / 3.533 | 0.826 |

  t03 -> final4 -0.005 ms (pairs -0.06 / +0.10 / -0.01): band MET (decision 11, <= 0.10 ms; absolute 15.32 ms <= 16.67); finalMS -> final4
  -0.029 ms (round-3 + round-4 changes inside the band).  The sky pass p95 (clock sentinel) is 0.83-0.91 ms in every arm against 0.69 ms in
  the round-3 window: the whole window ran at a different clock state, the comparison stays within the window.
- Transmission, chess back-light rig (`f15_costs t1`): frame GPU p50 A 36.461 / B 48.666 ms, B - A +12.505 ms (+10.006..+12.765; A-A
  spread 5.382); `Local clustered RT shading` +9.664, `F13 reflection samples` +2.939 ms (round 3: +12.058 / +9.099 / +2.934).
- RT walk with glass in the union (`transmissive-shadow-sss-pane` against `-open`, same binary, 1280x720, 64 walks, 512 steps, 3 replicas
  interleaved; `build/f15-costs-r4/walk-glass2`): `Subsurface RT walk` p50 95.31 / 95.49 / 96.00 against 54.01 / 54.07 / 54.17 ms, frame
  GPU p50 97.8-98.6 against 56.4-56.6 ms: the glass variant (`subsurface_walk_glass`, full 128-byte payload and a transmitted exit shadow
  ray, cf21330) costs +41.4 ms (+77 %) on this optional tier at 64 walks; glass-free scenes keep the Lite walk.  First valid measurement
  (the round-3 attempt used a rig without a subsurface material).
- RT walk tier (`subsurface-volumetric-sun`, 1280x720, 3 replicas interleaved), pass p50 median: `Subsurface diffusion` 0.320 ms; `Subsurface
  RT walk` 4 / 16 / 64 walks 3.913 / 15.174 / 60.184 ms; unchanged from round 3.
- Layer stack, terrain CC0 1080p, `Material resolve` (+ classification for bins), exact module, union / bin arm ms (single 0.094-0.096 /
  0.112-0.114): layers-1 0.280 / 0.294, -2 0.310 / 0.322, -3 0.331 / 0.343, -4 0.354 / 0.362, full 0.494 / 0.509; feature blocks 1-4
  1.211 / 1.442 / 1.568 / 2.459 union, 1.251 / 1.542 / 1.645 / 2.427 bin.  Binning never lowers the resolve by 5 %.
- Material binning on the chess rigs (exact module; resolve + classification, mean): side-light +2.6 % (noise 0.5 %), shadow rig +4.2 %
  (0.7 %), back-light -2.8 % (-17.1..+8.9 %, A-A noise 41.7 %): NOT adopted.
- Archive build (`tools/archive_build_time.py`, 2 interleaved rounds x 3 runs): final archive (2655 + 5 exact-all compute pipelines)
  runs 57.63 / 56.23 / 53.78 and 52.83 / 53.14 / 52.82 s (round medians 56.23 / 52.83 s), 495.6 MB; without the 226 RESOLVE_BIN class
  pipelines 44.53 / 43.89 / 44.19 and 43.97 / 44.25 / 43.72 s (44.19 / 43.97 s), 420.7 MB.  Per round +27.2 % and +20.2 %; pooled median
  of the six runs 53.46 against 44.08 s, +21.3 %; minima +20.8 %.  The two rounds of the same window straddle the +25 % budget (round 3:
  +25.7 % median, +27.4 % minima), so the owner decision stands: not demonstrably met.

## 2026-11-17 — F15 closure round 5: final window on the final binary (M5 Max)

Binary `build/d2-final/final5` = `build/release` built from af1a2b5 (round 5: owner reversal of the combo fix 588f711, non-lobe MS
kernel 47dcefe, targeted archive af1a2b5), frozen by APFS clone: phosphor `991b2f95…`, metallib `4518d6ea…`, archive `26742e85…` (full
hashes in the handoff), the binary of the round-5 correctness battery.  Window 10:38-11:31 after part A (no Mitsuba, no other GPU job of
ours, on AC, battery 77 -> 68 %).  quietgate passed the start (load 4.4) and flagged the window **disturbed**: the owner's Chrome and
Codex renderers, WindowServer, git, a local `llama-server` in two samples and this Claude session were seen busy at some sample; the timed
GPU steps ran at load 2.2-3.5, the metal-tt rounds at load 17-19 (metal-tt's own compilers, applegpu-nt / air-pack).  Not a quiet machine:
every comparison below holds only as an interleaved A/B inside this window; the absolute times are not quiet-machine values.  0 GPU allocations in
every measured run.

- hitch_check: 15 bench switches, 0 hitches, 21 / 21 archive hits, 0 compiler calls, 0 render-thread compiles; post-switch worst 1.28 ms
  (steady p99 1.30 ms).
- Sponza D2 rotation t03 / finalMS / final5, 3 replicas, order reversed every replica (`build/d2-final/rot-r5`):

| binary | GPU p50 median | GPU p95 median (min-max) | refl. sample 0 p50 / p95 | sky p95 median (min-max) |
|---|---|---|---|---|
| final5 | 14.278 | 15.354 (15.28-16.56) | 2.520 / 3.547 | 0.758 (0.714-0.808) |
| finalMS | 14.225 | 15.398 (15.28-15.48) | 2.490 / 3.533 | 0.712 (0.696-0.772) |
| t03 | 14.425 | 15.362 (15.30-15.86) | 2.701 / 3.529 | 0.713 (0.709-0.801) |

  t03 -> final5 +0.051 ms (pairs +0.70 / +0.05 / -0.08): band MET (decision 11, median <= 0.10 ms; absolute 15.35 ms <= 16.67);
  finalMS -> final5 -0.044 ms.  Replica 1 of final5 has a 16.56 ms p95 outlier (its pair +0.70); the median rule absorbs it, the outlier is
  kept in the table.
- Transmission, chess back-light rig (`f15_costs t1`): frame GPU p50 A 37.128 / B 51.862 ms, B - A +12.242 ms (+7.836..+15.559; A-A
  spread 2.266); `Local clustered RT shading` +9.242, `F13 reflection samples` +2.879 ms (round 4: +12.505 / +9.664 / +2.939).
- RT walk with glass in the union (`transmissive-shadow-sss-pane` against `-open`, same binary, 1280x720, 64 walks, 512 steps, 3 replicas
  interleaved; `build/f15-costs-r5/walk-glass2`): `Subsurface RT walk` p50 94.77 / 95.76 / 95.84 against 52.73 / 55.29 / 54.04 ms
  (medians 95.76 / 54.04), +41.7 ms (+77 %), equal to round 4.
- RT walk tier (`subsurface-volumetric-sun`, 1280x720, 3 replicas interleaved), pass p50 median: `Subsurface diffusion` 0.317 ms;
  `Subsurface RT walk` 4 / 16 / 64 walks 3.918 / 15.145 / 60.113 ms.
- Layer stack, terrain CC0 1080p, `Material resolve` (+ classification for bins), exact module, union / bin arm ms (single 0.095-0.099 /
  0.113-0.116): layers-1 0.279 / 0.295, -2 0.310 / 0.333, -3 0.329 / 0.355, -4 0.383 / 0.376, full 0.492 / 0.532; feature blocks 1-4
  1.260 / 1.501 / 1.689 / 2.530 union, 1.392 / 1.679 / 1.747 / 2.620 bin.  Binning never lowers the resolve by 5 %.
- Material binning on the chess rigs (exact module; resolve + classification, mean): side-light +3.9 % (noise 7.7 %), shadow rig +4.0 %
  (2.0 %), back-light +6.5 % (3.0 %): NOT adopted.
- Archive build (`tools/archive_build_time.py`, 2 interleaved rounds x 3 runs): final archive (round 4 + 1 compute pipeline
  `reflection_probe_only_ms`) runs 59.09 / 55.96 / 57.24 and 56.52 / 56.70 / 57.27 s (round medians 57.24 / 56.70 s), 495.9 MB; without
  the 226 RESOLVE_BIN class pipelines 46.41 / 47.51 / 46.55 and 47.44 / 47.83 / 47.63 s (46.55 / 47.63 s), 420.4 MB.  Per round +23.0 % and
  +19.0 %; pooled median of the six runs 56.97 against 47.48 s, +20.0 %; minima +20.6 %.  Below +25 % in this window (round 4 +27.2 /
  +20.2 %, round 3 +25.7 % median): the owner decision "not demonstrably met" stands.

## 2026-12-05 — F16 final battery attempt 6: quiet window on the final binary (M5 Max)

Final binary `build/f16-final-a6` (head a2eb6287, phosphor sha256 6861463b), base = frozen F15 binary `build/f16-base/phosphor` (06750122).
AC power, display on, timing steps in the foreground; Chrome quit and Ghostty hidden for the third row-24 window (the first two were VOID on
the Chrome renderer, WindowServer and tailspind).  Cost table: `build/f16-final-a6/costs/summary.md` (ticket 45, decision 13; 5 replicas,
arms interleaved, median of per-replica deltas, quiet gate 50 % per process).

- hitch_check (6.2): 15 bench switches, 0 hitches, 21 / 21 archive hits, 0 compiler calls, 0 render-thread compiles; post-switch worst
  1.25 ms (steady p99 1.31 ms).
- Archive build time (row 26, `tools/archive_build_time.py`, 3 runs each): final script 60.43 / 57.18 / 55.80 s (median 57.18 s, 529.7 MB)
  against the 06750122 script 53.45 / 53.72 / 53.33 s (median 53.45 s, 511.6 MB): +7.0 % (attempt 5: +6.1 %; 2830 descriptors, +6.27 %).
- Sponza D2 band (row 1, cost row 1), GPU p95 per replica: base median 14.951 ms (14.916-14.975), final 14.963 (14.938-14.981); final - base
  per replica -0.036 / +0.046 / +0.008 / +0.008 / +0.053, median +0.008 ms against 0.10 ms: MET; absolute 14.951 ms base / 14.963 ms final
  <= 16.67 ms; 0 allocations.  Known-cost control arm +0.298 ms (+0.239..+0.378): outside the band, detected.
- Decision-13 costs (frame GPU p50 deltas against the `/bg=1` twin of each rig, A/A within 0.011 ms everywhere):

| row | rig | measured | budget | verdict |
|---|---|---|---|---|
| 2 | one 64x64 px blended quad | +0.134 ms frame, +0.166 MiB | 0.4 ms, 20 MiB | met |
| 3 | lit blended pane per full-screen equivalent (RT sun, DDGI, fog) | 0.810 ms per pane (b3 - aa +0.943 ms, rule of ticket 45) | 1.2 ms | met |
| 4 | four lit panes, 50 % each | +1.869 ms (`--transparency off` twin +0.207) | 2.8 ms | met |
| 5 | opaque colour pyramid 1080p | 0.075 ms, 21.093 MiB | 0.5 ms, 24 MiB | met (2026-12-06 rerun with xcheck-5) |
| 6 | opaque depth copy 1080p (R32F) | 0.015 ms, 7.910 MiB | 0.05 ms, 8 MiB | met (2026-12-06, xcheck-6 equal) |
| 7 | raster glass pane, 50 % of the screen | +1.874 ms (spread 0.005) | 1.6 ms | MISSED |
| 8 | 65 536 particles | sim 0.452 ms, raster 0.298 ms, 9.098 MiB | 0.8 / 1.5 ms, 12 MiB | met (2026-12-06; VOID 3 / 3 in window 3) |
| 9 | 64 decals, 25 % of the screen | resolve +0.046 / mask 0.014 ms, 0.190 MiB | 0.6 / 0.05 ms, 1 MiB | met |

- Row 7 attribution (per-pass p50 medians, `costs/row7/attempt-1`): F16 passes +0.760 ms (`Transparency` 0.651, `Opaque colour pyramid`
  0.076, `Transparency composite` 0.033); opaque F15 passes +1.07 ms (`Pre-resolve material lighting guides` +0.360, `Material resolve`
  +0.332, the two F13 lighting composites +0.160 / +0.158, `Solar temporal moments` +0.064).  The `--transparency off` arm (F15 transport,
  no F16 pass) costs +1.865 ms.  Row 5 arm b holds RayTracing +474.8 MiB: "Lobe guide: 3 frame slots x 158.2 MiB ... feature union 0x20"
  (MATERIAL_FEATURE_TRANSMISSION): `SceneStore::featureUnion()` counts the raster-routed glass, so the F15.1 lobe guide and feature
  pipelines stay on for every opaque pixel.  Timing side of that cause not verified; fix candidate recorded in `docs/F16_HANDOFF.md`.
- Supplementary window 2026-12-06 01:50-03:32 and row-5 rerun 03:33-03:41, same binary, AC, lid open (`build/f16-final-a6/costs-supp`,
  `costs-row5.noindex`; window 3's 24.5 had hit its 7200 s step timeout): rows 5, 6, 8 met as above; reported windows: linearity one pane
  0.946 / two panes 1.956 ms (second pane 1.010); 1 048 576 particles frame 8.509 / sim 4.779 / raster 3.647 ms (+132.0 MiB scene); decal
  variants textured 0.080 / attached 0.244 / rows 0.004 ms; RT off quad 0.328 / pane 0.298 / four panes 0.898 ms; temporal -0.014 ms; forced
  overflow frame p50 6.434 / p95 6.517 ms.  Row 5's first try in the supplementary folder was VOID 3 / 3 on Spotlight (corespotlightd 143,
  mds_stores 79) and duetexpertd: the `.noindex` output folder of the rerun passed at the first attempt.

## 2026-12-23: radiance cache that answers from its eighth sample (ticket 56a, M5 Max)

Sponza, bench 7, 1920x1080, visibility path, RT on, ReSTIR DI, 100 warmup and 200 measured frames, `--gpu-timing-serial`, six
rounds with the three builds in turn, AC, macOS 27.3 (26C5047e). Lowest p50 of the six runs, in ms. The machine was not quiet (CPU work of other
builds), so the numbers show that no cost is visible; they are not acceptance evidence.

| pass | GI | before 56a (e144ca35) | with 56a (8f0f3872) | eighth sample (c59481da) |
|---|---|---|---|---|
| Bounded radiance cache update | restir | 0.629 | 0.446 | 0.411 |
| GI cosine candidates | restir | 2.847 | 2.772 | 2.803 |
| Bounded radiance cache update | cache | 0.527 | 0.375 | 0.339 |
| GI cosine candidates | cache | 2.316 | 2.256 | 2.200 |

A lookup that misses shades the hit instead, and in a large scene many cells never collect eight samples. The candidate pass pays for it; Sponza shows no
difference above the spread of the runs. Larger scenes are not measured.
