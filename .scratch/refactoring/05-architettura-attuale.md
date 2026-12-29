# Architettura attuale

Descrive la revisione `81d38a9ce6b9`, ricavata dal codice. I rilievi citati sono in [03-problemi](03-problemi.md).

## Che cosa è integrato

| Parte | Stato |
|---|---|
| F0–F16 | integrate in `main`; F16 senza accettazione dei tempi |
| F17, prima ondata (25 ticket) | scritta su `phase/f17`, non verificata sul dispositivo; la catena post non è ancora collegata al motore |
| Riferimento profondità di campo (`f17/20`) | in corso, escluso dalla review |
| Host C (`rea/host-embedding`) | esperimento su una base vecchia, valutato in L14-11 |
| Regole e CLI (`codex/engineering-rules`) | main più tre commit, usate come metodo |
| `legacy/vulkan` | storico |

## Moduli e dipendenze

```mermaid
flowchart TD
  main --> app
  app --> platform[platform/metal]
  app --> renderer
  app --> testbench
  app --> diagnostics
  app --> rendergraph
  platform --> renderer
  platform --> rendergraph
  platform --> pipeline
  testbench --> scene
  testbench --> renderer
  renderer --> scene
  renderer --> rendergraph
  renderer --> pipeline
  renderer --> core
  scene --> core
  rendergraph --> core
  pipeline --> core
  core -. "13 inclusioni" .-> testbench
  core -. "6" .-> renderer
  renderer -. "4" .-> testbench
  scene -. "6" .-> renderer
```

Le frecce tratteggiate vanno contro il verso dichiarato. Quasi tutte nascono dal parser delle opzioni, che valida i nomi degli scenari (L02-09, L12-06).

| Modulo | File | Righe | Verso cui dipende di più |
|---|---:|---:|---|
| renderer | 200 | 38.871 | core 67, scene 20, pipeline 16 |
| platform/metal | 123 | 25.785 | renderer 188, core 99, rendergraph 61 |
| testbench | 44 | 13.578 | scene 88, renderer 39 |
| rendergraph | 29 | 6.107 | core 4 |
| core | 28 | 5.072 | testbench 13, renderer 6 |
| app | 7 | 4.717 | platform 79, renderer 36 |
| scene | 21 | 3.471 | core 12 |
| diagnostics | 19 | 3.174 | core 15 |
| pipeline | 11 | 1.611 | core 6 |

Il confine portabile regge: nessun modulo a monte di `platform` raggiunge un header Metal. È la proprietà architetturale più preziosa e il piano la conserva.

## Un frame

```mermaid
sequenceDiagram
  participant E as Engine
  participant S as ECS e SceneStore
  participant M as MetalContext
  participant P as moduli di pass
  participant G as RenderGraph ed executor
  E->>S: aggiorna il banco, avanza il tempo
  E->>S: sync, delta verso la GPU
  E->>M: acquisisce slot e drawable
  Note over E,M: se manca il drawable si ripara ciò che è già avanzato (L01-04)
  E->>P: prepareFrame, un modulo alla volta
  E->>G: confronta GraphKey (37 campi)
  alt chiave cambiata
    G->>P: dichiara pass e accessi
    G->>G: ordina, fonde, assegna memoria, calcola barriere
  end
  E->>G: collega le risorse del frame ed esegue
  E->>P: pubblica le storie
  E->>E: misure, autotest, catture
```

Il grafo dichiarato resta in cache. Per questo un dato scritto durante la dichiarazione vive un solo frame: è la causa di L01-01.

## Proprietà e stato

| Dato | Proprietario | Osservazione |
|---|---|---|
| Componenti e liste di modifica | ECS | costo proporzionale ai cambiamenti; da conservare |
| Specchio dei buffer di scena | `SceneStore` | contiene anche la politica di trattenuta F16 (L03-06) |
| Grafo dichiarato e chiave | `Engine` | completezza affidata a chi scrive (L01-05) |
| Memoria transitoria | executor | alias corretto per posizione, non per gruppo fuso (L04-02) |
| Storie temporali | ogni modulo, con `HistoryRegistry` | tabella completa in [L09](review/L09.md); regole di invalidazione diverse |
| Pipeline | `PipelineCache` | richieste asincrone, visibili a inizio frame |
| Allocazioni GPU | `GpuMemory` | unico punto; heap dedicati inutilizzabili oltre la pagina (L05-01) |
| Misure, autotest, catture | `Engine` | 91 dei 190 campi contati a mano |

## Dove si concentra la difficoltà

1. **`Engine`** conosce ogni modulo, l'ordine tra moduli, le prove e le misure.
2. **La composizione dei materiali** è riscritta in ogni percorso di luce; le versioni sono già divergenti.
3. **Le regole temporali** sono codificate modulo per modulo: epoca, reset, identità per pixel, età.
4. **`SceneStore`** unisce lo specchio della scena e la politica di attivazione delle pipeline.
5. **La prova vive nel prodotto**: opzioni di corruzione, ganci di test, rami di debug dentro shader e ABI.

## Soluzioni da preservare

- **Render graph dichiarativo**: versioni degli accessi, ordine deterministico, first-fit già ottimo sui grafi misurati.
- **ECS e `SceneStore`**: liste con posizioni, slot stabili, fuzz contro ricostruzione completa.
- **`HistoryRegistry`**: contratto breve, chiave per vista, storia non valida finché non è scritta.
- **`PipelineCache`**: handle, ripiego, visibilità solo a inizio frame.
- **`GpuMemory`, `TlsfAllocator`, `LinearRing`**: puri, provati su sequenze casuali ed enumerate.
- **Matematica condivisa C++/MSL**: culling, OIT, layer, impacchettamenti, trasformazioni con contrazione disattivata.
- **OIT su tile**: ordine, trasmittanza e fusione dimostrati per ogni numero di frammenti.
- **Culling a due fasi**: la storia Hi-Z è solo un suggerimento, sempre riprovato.
- **Stimatori di luce**: tabella alias, proposte nulle, budget stratificato oltre la capacità.
- **Controlli negativi**: la capacità di fallire è provata. Il piano li sposta, non li elimina.
- **`metalfx_lifetime`**: rilascia solo quando prova di essere l'ultimo proprietario.
